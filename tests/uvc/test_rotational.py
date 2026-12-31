import json
import logging

from mpi4py import MPI

import numpy as np
import pytest

from cardiac_coordinates.axes import heart_axes
from cardiac_coordinates.markers import detect_variant
from cardiac_coordinates.parallel import canonical_ids, dof_coordinates, gather
from cardiac_coordinates.transventricular import transventricular
from cardiac_coordinates.uvc import rotational
from cardiac_coordinates.uvc.rotational import (
    VALUES,
    _rotational_lv,
    _rv_interface_sets,
    phi_lv,
    phi_rv,
)

from .test_apicobasal import _z

# 1 vs 2 and 3 ranks, by canonical id: the boundary sets are computed on gathered, canonically
# ordered data and are identical; only the Laplace solves differ (Krylov tolerance). Measured max
# |dphi|: 8.2e-10 (biv_fine, 2 ranks), 7.9e-10 (3), 5.4e-10 (geo1, 2), 4.8e-10 (3). lap2 within
# LAP2_ZERO_RTOL of 0 counts as 0 in the set construction (CHD3568301 has a vertex at 1e-12).
PHI_TOL = 1e-7

# biv_flat (char_length 0.4) has no LV/RV junction: its septum is one cell thick, so no vertex of
# the cut interface lies inside the mesh (no class-0 triangle, see test_no_junction_raises)
FIXTURES = ["biv_fine", "geo1"]

_cache: dict = {}


def _phi(name, request):
    key = (name, MPI.COMM_WORLD.size)
    if key not in _cache:
        V, ffun, b, septum, s, apex, r, _ = _z(name, request)
        info: dict = {}
        out = _rotational_lv(s, ffun, b, septum, r.laplace, apex, None, info)
        _cache[key] = (V, ffun, b, septum, s, apex, out, info)
    return _cache[key]


def _lv_by_canon(s, out, values):
    """Owned LV values of all ranks ordered by the parent canonical id (every rank alike):
    (canonical ids, values)."""
    n = s.lv.V.dofmap.index_map.size_local
    comm = s.lv.V.mesh.comm
    c = gather(comm, out.canon_lv[:n])
    v = gather(comm, np.asarray(values)[:n])
    o = np.argsort(c)
    return c[o], v[o]


@pytest.mark.parametrize("name", FIXTURES)
def test_phi_takes_its_values_on_the_boundary_sets(name, request):
    """phi = 0, +-pi/2.5, +-pi/2, +-pi exactly on the seven disjoint, non-empty sets."""
    V, ffun, b, septum, s, apex, out, info = _phi(name, request)
    comm = V.mesh.comm
    names = list(VALUES)
    assert len(names) == 7
    for i, k in enumerate(names):
        ids = out.sets[k]
        assert ids.size > 0, k
        for other in names[i + 1 :]:
            assert np.intersect1d(ids, out.sets[other]).size == 0, (k, other)
        on = np.isin(out.canon_lv, ids)
        assert comm.allreduce(int(on.sum())) > 0
        assert np.all(out.phi[on] == VALUES[k]), k


@pytest.mark.parametrize("name", FIXTURES)
def test_intermediate_solutions_on_their_sets(name, request):
    """lap1 = +-1 on the junctions, lap2 = 0, +-pi on the zero-crossing parts, lap3/lap4 = +-1."""
    V, ffun, b, septum, s, apex, out, info = _phi(name, request)
    for lap, sets in (
        (out.lap1, out.lap1_sets),
        (out.lap2, out.lap2_sets),
        (out.lap3, out.lap3_sets),
        (out.lap4, out.lap4_sets),
    ):
        for value, ids in sets:
            on = np.isin(out.canon_lv, ids)
            assert np.all(lap.x.array[on] == value)


@pytest.mark.parametrize("name", FIXTURES)
def test_phi_range(name, request):
    V, ffun, b, septum, s, apex, out, info = _phi(name, request)
    comm = V.mesh.comm
    lo = comm.allreduce(float(out.phi.min()), op=MPI.MIN)
    hi = comm.allreduce(float(out.phi.max()), op=MPI.MAX)
    assert lo >= -np.pi and hi <= np.pi, (lo, hi)
    assert np.all(np.isfinite(out.phi))
    assert out.phi.shape == (
        s.lv.V.dofmap.index_map.size_local + s.lv.V.dofmap.index_map.num_ghosts,
    )


def _anterior_fraction(V, ffun, b, s, phi):
    """Among the clearly anterior LV vertices by Cobiveco's heart axes (the anterior third of the
    LV along ``ant_post``), the fraction with phi > 0; and among the clearly posterior ones, the
    fraction with phi < 0."""
    ax = heart_axes(V, ffun, b, transventricular(V, ffun, b), detect_variant(b))
    x = dof_coordinates(V)[s.lv.parent_dofs]
    n = s.lv.V.dofmap.index_map.size_local
    t = gather(V.mesh.comm, x[:n] @ ax.ant_post)
    p = gather(V.mesh.comm, np.asarray(phi)[:n])
    lo, hi = np.quantile(t, [1 / 3, 2 / 3])
    return float(np.mean(p[t < lo] > 0)), float(np.mean(p[t > hi] < 0))


@pytest.mark.parametrize("name", FIXTURES)
def test_anterior_is_positive(name, request):
    V, ffun, b, septum, s, apex, out, info = _phi(name, request)
    ant, post = _anterior_fraction(V, ffun, b, s, out.phi)
    # measured 2026-12-01: geo1 1.0 / 1.0; biv_fine 1.0 / 0.913 (the two pieces of its junction
    # curves are the anterior and posterior half cut at the apex vertex, not the PCA plane the
    # tests used before: the posterior third has 9 % of its vertices on the anterior side)
    bound = {"geo1": 0.95, "biv_fine": 0.88}[name]
    assert ant > bound and post > bound, (ant, post)


@pytest.mark.parametrize("name", FIXTURES)
def test_info_records_the_junction_splits(name, request):
    V, ffun, b, septum, s, apex, out, info = _phi(name, request)
    fb = info["junction_fallback"]
    assert set(fb) == {"epi", "endo"}
    assert all(isinstance(v, bool) for v in fb.values())
    assert set(info.get("junction_fallback_reason", {})) == {k for k, v in fb.items() if v}
    sp = info["junction_split"]
    assert set(sp) == {"epi", "endo"} and set(sp.values()) <= {"threshold", "pieces", "pca"}
    assert all((sp[k] == "pca") == fb[k] for k in sp)  # only the PCA plane is a fallback
    json.dumps(info)


def test_biv_fine_junction_curves_are_split_in_two_pieces(request, caplog):
    """biv_fine: the apex vertex cuts each junction curve into its anterior and posterior half
    (two large pieces): no PCA fallback, no warning (2 pieces each, measured 2026-12-01)."""
    *_, info = _phi("biv_fine", request)
    assert info["junction_split"] == {"epi": "pieces", "endo": "pieces"}
    assert info["junction_fallback"] == {"epi": False, "endo": False}
    assert "junction_fallback_reason" not in info


def test_two_pieces_needs_exactly_two_large_ones():
    """Large: more than a quarter of the points. Two large pieces (the two largest, in order)
    are the parts; one, three or none are not."""
    a, b, c, d = (np.arange(n) + 100 * i for i, n in enumerate((10, 9, 2, 1)))
    assert [p.tolist() for p in rotational._two_pieces([a, b, c, d])] == [a.tolist(), b.tolist()]
    assert rotational._two_pieces([a, c, d]) is None  # one large piece
    big = [np.arange(5) + 10 * i for i in range(3)]
    assert rotational._two_pieces(big) is None  # three large pieces
    assert rotational._two_pieces([a, np.arange(5)]) is not None
    assert rotational._two_pieces([np.arange(8), np.arange(4), np.arange(4)]) is None


def test_main_surface_keeps_both_halves_only_if_they_reach_the_apex():
    """The first zero surface is its largest piece (``@uvc``), or both large ones where the septal
    and free-wall part do not touch but reach the apex, as the junction curve does. The sizes are
    those of UKB mean-shape meshes at 3 mm."""

    def pieces(*sizes):
        return [np.arange(n) + 1000 * i for i, n in enumerate(sizes)]

    junction = np.arange(3000, 3100)
    ab = np.full(4000, 0.5)
    ab[[0, 1000, 3000]] = 0.0  # the lowest point of each half and of the junction

    one = pieces(466, 27)
    assert rotational._main_surface(one, ab, junction).tolist() == one[0].tolist()
    two = pieces(245, 214, 28)
    assert rotational._main_surface(two, ab, junction).tolist() == [*two[0], *two[1]]
    for lowest in (0, 1000, 3000):  # a mesh that is too coarse: one of them stops short
        short = ab.copy()
        short[lowest] = 0.24
        assert rotational._main_surface(two, short, junction).tolist() == two[0].tolist()


def test_geo1_junctions_split_by_the_threshold_loop(request):
    """As ``@uvc`` on the same inputs (point classes exported from our tags): both junction
    curves are one connected curve and the threshold loop splits them. (With geo1's shipped
    classes ``@uvc`` takes the fallback for the epicardial curve: there the class-5 apex vertex
    lies on it and cuts it in two.)"""
    *_, info = _phi("geo1", request)
    assert info["junction_fallback"] == {"epi": False, "endo": False}
    assert "junction_fallback_reason" not in info


def test_no_junction_raises(request):
    """biv_flat: no class-0 triangle on the LV surface, so no junction curve (``@uvc`` would
    fail on the empty curve as well): a ValueError on every rank."""
    V, ffun, b, septum, s, apex, r, _ = _z("biv_flat", request)
    with pytest.raises(ValueError, match="no interface"):
        phi_lv(s, ffun, b, septum, r.laplace, apex)


def test_phi_lv_returns_the_lv_values(request):
    V, ffun, b, septum, s, apex, out, info = _phi("biv_fine", request)
    *_, r, _ = _z("biv_fine", request)
    phi = phi_lv(s, ffun, b, septum, r.laplace, apex)
    assert phi.shape == out.phi.shape
    assert np.abs(phi - out.phi).max() < 1e-12


def _arc(cut):
    """A synthetic junction curve: an open arc of 201 points at angles -2.5 .. 2.5 on the unit
    circle (a U from the base over the apex), z Laplace |angle| / pi (0 at the apex, angle 0),
    with the point nearest ``cut`` (an angle) removed: the two pieces by size (largest first),
    ``ab`` and ``x`` by id."""
    ang = np.linspace(-2.5, 2.5, 201)
    x = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1)
    ab = np.abs(ang) / np.pi
    k = int(np.argmin(np.abs(ang - cut)))
    a, b = np.arange(0, k), np.arange(k + 1, ang.size)
    return sorted([a, b], key=lambda q: -q.size), ab, x


def test_gap_at_the_apex_is_used():
    """Two pieces of an arc cut where the z Laplace is lowest (the apex): the gap ends are at the
    curve's lowest values, so the pieces are the parts."""
    pieces, ab, x = _arc(0.0)
    assert len(rotational._two_pieces(pieces)) == 2
    ea, eb, pos = rotational._gap_ends(pieces, ab, x)
    assert pos < 0.05 and max(ea, eb) < 0.02
    assert rotational._gap_at_apex(pieces, ab, x)


def test_gap_away_from_the_apex_is_not_used():
    """The same arc cut at angle 1.2 (z Laplace 0.38, 0.48 of the range): two large pieces (1.3
    of 5 radians is the smaller) but the gap is not at the apex."""
    pieces, ab, x = _arc(1.2)
    assert rotational._two_pieces(pieces) is not None  # two large pieces
    assert rotational._gap_ends(pieces, ab, x)[2] > rotational.GAP_AT_APEX
    assert not rotational._gap_at_apex(pieces, ab, x)


def test_gap_away_from_the_apex_takes_the_pca_plane(request, caplog, monkeypatch):
    """A curve of two large pieces whose gap is not at the apex: no pieces, the PCA plane with its
    warning (rank 0, one per curve) and the reason in info (biv_fine, the gap test forced off)."""
    V, ffun, b, septum, s, apex, r, _ = _z("biv_fine", request)
    monkeypatch.setattr(rotational, "_gap_at_apex", lambda *a, **k: False)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        out = _rotational_lv(s, ffun, b, septum, r.laplace, apex, None, info)
    assert info["junction_split"] == {"epi": "pca", "endo": "pca"}
    assert info["junction_fallback"] == {"epi": True, "endo": True}
    assert info["junction_split_reason"] == {
        "epi": "pieces_gap_not_at_apex",
        "endo": "pieces_gap_not_at_apex",
    }
    assert all("not at the apex" in v for v in info["junction_fallback_reason"].values())
    msgs = [m for m in caplog.messages if "fallback" in m]
    assert len(msgs) == (2 if MPI.COMM_WORLD.rank == 0 else 0), msgs
    ant, post = _anterior_fraction(V, ffun, b, s, out.phi)
    assert ant > 0.95 and post > 0.95, (ant, post)
    json.dumps(info)


def test_biv_fine_gap_ends_are_at_the_apex(request):
    """biv_fine's gap ends sit at 0.28 and 0.25 of the curve's z Laplace range (a coarse mesh: the
    gap is one edge wide), below `GAP_AT_APEX`; the pieces are used and info has no reason."""
    *_, info = _phi("biv_fine", request)
    assert "junction_split_reason" not in info
    assert 0.3 < rotational.GAP_AT_APEX < 0.5


@pytest.mark.parametrize("name", FIXTURES)
def test_forced_fallback_warns_once_and_keeps_anterior_positive(name, request, caplog, monkeypatch):
    """[RF 5] With the threshold loop made to fail, every junction curve takes the PCA-plane
    fallback: one warning (rank 0) per curve, recorded in info, anterior still phi > 0."""
    V, ffun, b, septum, s, apex, r, _ = _z(name, request)
    # geo1: the threshold loop is switched off; biv_fine: its curves are two large pieces, so the
    # piece rule is switched off (the threshold loop is not tried for them)
    monkeypatch.setattr(rotational, "_threshold_split", lambda *a, **k: None)
    monkeypatch.setattr(rotational, "_two_pieces", lambda *a, **k: None)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        out = _rotational_lv(s, ffun, b, septum, r.laplace, apex, None, info)
    assert info["junction_fallback"] == {"epi": True, "endo": True}
    assert info["junction_split"] == {"epi": "pca", "endo": "pca"}
    msgs = [m for m in caplog.messages if "fallback" in m]
    assert len(msgs) == (2 if MPI.COMM_WORLD.rank == 0 else 0), msgs
    assert any("epicardial" in m for m in msgs) or MPI.COMM_WORLD.rank != 0
    ant, post = _anterior_fraction(V, ffun, b, s, out.phi)
    assert ant > 0.95 and post > 0.95, (ant, post)


@pytest.mark.mpi
@pytest.mark.parametrize("name", FIXTURES)
def test_phi_same_on_any_number_of_ranks(name, request):
    V, ffun, b, septum, s, apex, par, _ = _phi(name, request)
    _, _, _, _, ss, _, ser, _ = _phi(name + "_serial", request)
    for k in VALUES:
        assert np.array_equal(par.sets[k], ser.sets[k]), k
    assert set(par.junctions) == {"epi_ant", "epi_post", "endo_ant", "endo_post"}
    for k in par.junctions:
        assert np.array_equal(par.junctions[k], ser.junctions[k]), k
    cp, vp = _lv_by_canon(s, par, par.phi)
    cs, vs = _lv_by_canon(ss, ser, ser.phi)
    # the serial canonical ids are those of the serial mesh: the same coordinates sort the same
    assert np.array_equal(cp, cs)
    d = np.abs(vp - vs)
    assert d.max() < PHI_TOL, d.max()


def test_canonical_ids_used_for_the_lv(request):
    V, ffun, b, septum, s, apex, out, info = _phi("biv_fine", request)
    assert np.array_equal(out.canon_lv, canonical_ids(V)[s.lv.parent_dofs])


# --- phi in the RV -------------------------------------------------------------------------------

_rv_cache: dict = {}


def _rv(name, request):
    key = (name, MPI.COMM_WORLD.size)
    if key not in _rv_cache:
        V, ffun, b, septum, s, apex, out, _ = _phi(name, request)
        info: dict = {}
        _rv_cache[key] = (phi_rv(s, out, None, info), info)
    return _rv_cache[key]


def test_rv_interface_sets_are_whole_triangles_of_one_sign():
    """+pi/2: the points of the triangles all of whose points have lap2 >= 0; -pi/2 likewise with
    <= 0 (vtkThreshold on points keeps cells with all points passing); a point in both sets
    (lap2 == 0 all around it) is in neither."""
    tris = np.array([[0, 1, 2], [2, 3, 4], [3, 4, 5], [6, 7, 8], [6, 8, 9], [1, 2, 9]])
    lap2 = np.full(11, np.nan)
    lap2[:6] = [1.0, 2.0, 0.5, -1.0, -3.0, -0.1]
    lap2[6:10] = [0.0, 0.0, 0.0, 0.0]
    plus, minus = _rv_interface_sets(tris, lap2)
    # [0,1,2] and [1,2,9] are plus, [2,3,4] mixed, [3,4,5] minus, [6,7,8] and [6,8,9] both (all
    # zero): 6-9 are in both sets and dropped from both (9 is also in the plus triangle [1,2,9])
    assert plus.tolist() == [0, 1, 2] and minus.tolist() == [3, 4, 5]
    assert plus.dtype == np.int64 and minus.dtype == np.int64
    plus, minus = _rv_interface_sets(tris[:0], lap2)
    assert plus.size == 0 and minus.size == 0


@pytest.mark.parametrize("noise", [-2e-12, 2e-12, -1e-9, 1e-9])
def test_rv_interface_sets_take_solver_noise_at_zero_as_zero(noise):
    """lap2 within the solver's accuracy of 0 is 0: its sign is noise that depends on the
    partition (CHD3568301: an LV vertex with lap2 -1.0e-12 on 1 rank and +2.4e-12 on 4 moved three
    interface points between the sets, and the whole RV phi with them)."""
    tris = np.array([[0, 1, 2], [2, 3, 4], [1, 2, 5]])
    lap2 = np.array([1.0, 1.5, noise, -1.0, -1.5, 0.5])
    plus, minus = _rv_interface_sets(tris, lap2)
    exact = lap2.copy()
    exact[2] = 0.0
    assert [a.tolist() for a in (plus, minus)] == [
        b.tolist() for b in _rv_interface_sets(tris, exact)
    ]


@pytest.mark.parametrize("name", FIXTURES)
def test_phi_rv_has_plus_minus_half_pi_on_the_interface(name, request):
    """+-pi/2 exactly on the RV interface points, by the sign of lap2 at the nearest LV vertex
    (computed here on gathered coordinates); phi inside lies between them."""
    from scipy.spatial import cKDTree

    V, ffun, b, septum, s, apex, out, _ = _phi(name, request)
    vals, info = _rv(name, request)
    comm = V.mesh.comm
    assert vals.shape == (s.rv.V.dofmap.index_map.size_local + s.rv.V.dofmap.index_map.num_ghosts,)
    assert np.all(np.isfinite(vals))
    assert np.abs(vals).max() <= np.pi / 2 + 1e-9
    n = s.rv.V.dofmap.index_map.size_local
    on = np.abs(vals[:n]) == np.pi / 2
    # every interface point is exactly +-pi/2; an interior vertex whose neighbours all carry the
    # same value may be too (exactly with a direct solve, to round-off with CG + GAMG)
    assert comm.allreduce(int(on.sum())) >= info["rv_interface_plus"] + info["rv_interface_minus"]
    assert info["rv_interface_plus"] > 0 and info["rv_interface_minus"] > 0
    assert info["rv_interface_plus"] + info["rv_interface_minus"] <= info["rv_interface_points"]
    # the sign: the nearest LV vertex's lap2
    nl = s.lv.V.dofmap.index_map.size_local
    xl = gather(comm, dof_coordinates(s.lv.V)[:nl])
    l2 = gather(comm, out.lap2.x.array[:nl])
    xr = dof_coordinates(s.rv.V)[:n][on]
    _, idx = cKDTree(xl).query(xr)
    bad = np.sign(l2[idx]) * np.sign(vals[:n][on])
    assert comm.allreduce(int(np.sum(bad < 0))) == 0
    json.dumps(info)


def test_phi_rv_raises_without_an_interface(request):
    """(biv_flat raises in phi_lv before; here an RV interface-free case is a ValueError too.)"""
    V, ffun, b, septum, s, apex, out, _ = _phi("biv_fine", request)
    import dataclasses

    bare = dataclasses.replace(out, cls_g=np.where(out.cls_g == 0, 1, out.cls_g))
    with pytest.raises(ValueError, match="interface"):
        phi_rv(s, bare)


@pytest.mark.mpi
@pytest.mark.parametrize("name", FIXTURES)
def test_phi_rv_same_on_any_number_of_ranks(name, request):
    V, ffun, b, septum, s, apex, par, _ = _phi(name, request)
    _, _, _, _, ss, _, ser, _ = _phi(name + "_serial", request)
    vp, ip = _rv(name, request)
    vs, is_ = _rv(name + "_serial", request)
    assert ip == is_
    Vs = ss.nu.function_space
    n = s.rv.V.dofmap.index_map.size_local
    nser = ss.rv.V.dofmap.index_map.size_local
    cp = gather(V.mesh.comm, canonical_ids(V)[s.rv.parent_dofs][:n])
    cs = gather(Vs.mesh.comm, canonical_ids(Vs)[ss.rv.parent_dofs][:nser])
    op, os_ = np.argsort(cp), np.argsort(cs)
    assert np.array_equal(cp[op], cs[os_])
    d = np.abs(gather(V.mesh.comm, vp[:n])[op] - gather(Vs.mesh.comm, vs[:nser])[os_])
    assert d.max() < PHI_TOL, d.max()


# --- hexahedra: quads and hex cells (Rule 1: topology on the real cells and faces) ----------------


def _grid_hexes():
    """Two unit hexahedra side by side (x in [0, 2]), vertices i + 3 j + 6 k, in tensor order."""

    def hexa(i0):
        return [i0 + di + 3 * dj + 6 * dk for dk in (0, 1) for dj in (0, 1) for di in (0, 1)]

    return np.array([hexa(0), hexa(1)])


def test_canonical_quad_form():
    from cardiac_coordinates.uvc.rotational import _canonical_quads

    cyc = np.array([[5, 2, 9, 7]])
    rows = [np.roll(cyc, k, axis=1) for k in range(4)]
    rows += [r[:, ::-1] for r in rows]
    out = np.concatenate([_canonical_quads(r) for r in rows])
    assert (out == [[2, 5, 7, 9]]).all()


def test_single_faces_quads_no_diagonals():
    from cardiac_coordinates.uvc.rotational import _canonical_quads, _single_faces

    quads = _canonical_quads(np.array([[0, 1, 4, 3], [1, 2, 5, 4]]))
    edges = _single_faces(quads, 2)
    expect = [[0, 1], [0, 3], [1, 2], [2, 5], [3, 4], [4, 5]]
    assert edges.tolist() == expect


def test_single_faces_hex():
    from cardiac_coordinates.uvc.rotational import _canonical_quads, _single_faces

    faces = _single_faces(_grid_hexes(), 3)
    assert faces.shape == (10, 4)
    assert np.array_equal(faces, _canonical_quads(faces))
    shared = _canonical_quads(np.array([[1, 4, 10, 7]]))
    assert not (faces == shared).all(axis=1).any()
    # the boundary of the two cells: every edge of it is in exactly two faces
    edges = np.sort(np.concatenate([faces[:, [j, (j + 1) % 4]] for j in range(4)]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert set(counts.tolist()) == {2}
