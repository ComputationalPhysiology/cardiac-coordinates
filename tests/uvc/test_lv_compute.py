"""LV-only UVC: `compute` on LV-only meshes (the LV ellipsoid, the UKB mean shape LV-only at 3 mm,
slow) and the LV valve bridge in `compute._lv_bridges` (UKB, slow).

gmsh does not mesh the atlas identically on every run, and the CobivecoX start search finds no MV
start vertex on some LV-only meshes (the fallback start search then chooses the ends, recorded in
the bridge's ``fallbacks``); the tests tolerate both."""

import json
import logging
from importlib import import_module

from mpi4py import MPI

import dolfinx
import fenicsx_compat
import numpy as np
import pytest

from cardiac_coordinates import load, save
from cardiac_coordinates.bridges import BridgePathError
from cardiac_coordinates.parallel import dof_coordinates, gather
from cardiac_coordinates.uvc import UVC
from cardiac_coordinates.uvc import compute as uvc_compute
from cardiac_coordinates.uvc.apicobasal import lv_apex_point, z_lv
from cardiac_coordinates.uvc.bridges import lv_long_axis
from cardiac_coordinates.uvc.inputs import LVBoundaries
from cardiac_coordinates.uvc.lv_rotational import phi_anchor
from cardiac_coordinates.uvc.split import _facet_mask, _owned_facets

compute = import_module("cardiac_coordinates.uvc.compute")  # the module, not the function


def _setup(fixture, rv_facing=True):
    mesh, ffun, markers = fixture
    m = {k: v[0] for k, v in markers.items()}
    b = LVBoundaries(
        lv_endo=m["LV_ENDO"],
        epi=m["EPI"],
        mv=m["MV"],
        av=m["AV"],
        rv_septum=m["RV_SEPTUM"] if rv_facing else None,
        septal_bridge=m["SEPTAL_BRIDGE"] if rv_facing else None,
    )
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    axis = lv_long_axis(V, ffun, b.cobiveco())
    anchor = phi_anchor(V, ffun, b, axis)
    return V, ffun, b, axis, anchor


def _mean_distance(V, ffun, tag, mask):
    """Mean distance of the ``mask`` vertices (owned) to the vertices of facets ``tag``."""
    n = V.dofmap.index_map.size_local
    x = dof_coordinates(V)
    pts = np.unique(
        gather(V.mesh.comm, x[:n][_facet_mask(V, _owned_facets(V.mesh, ffun, [tag]))[:n]]), axis=0
    )
    mine = gather(V.mesh.comm, x[:n][mask[:n]])
    d = np.linalg.norm(mine[:, None, :] - pts[None], axis=2).min(axis=1)
    return float(d.mean())


def _two_parts(info):
    assert info["parts"] == 2 and info["ring_septal"] > 0 and info["ring_free_wall"] > 0


@pytest.mark.mpi
@pytest.mark.slow
def test_lv_bridge_ukb(ukb_lv_3mm):
    V, ffun, b, axis, anchor = _setup(ukb_lv_3mm)
    info: dict = {}
    out = compute._lv_bridges(V, ffun, b, axis, anchor, None, info)
    if "lv" not in out:  # the cut failed on this mesh: a recorded fallback, nothing else
        assert "lv" in info["bridge_fallback"]
        return
    br = out["lv"]
    assert info["bridges"]["lv"] is br.info
    _two_parts(br.info)
    assert br.info["septal_distance"] < br.info["free_wall_distance"]
    # the septal ring is nearer RV_SEPTUM than the free-wall ring
    d_sept = _mean_distance(V, ffun, b.rv_septum, br.ring_septal)
    d_free = _mean_distance(V, ffun, b.rv_septum, br.ring_free_wall)
    assert d_sept < d_free
    assert "bridge_fallback" not in info


@pytest.mark.mpi
@pytest.mark.slow
def test_lv_bridge_fallback(ukb_lv_3mm, monkeypatch, caplog):
    V, ffun, b, axis, anchor = _setup(ukb_lv_3mm)

    def fail(*args, **kwargs):
        raise BridgePathError("LV bridge: forced")

    monkeypatch.setattr(compute, "lv_bridge", fail)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        out = compute._lv_bridges(V, ffun, b, axis, anchor, None, info)
    assert out == {}
    assert "forced" in info["bridge_fallback"]["lv"]
    assert "bridges" not in info
    warnings = [r for r in caplog.records if "bridge" in r.getMessage()]
    assert len(warnings) == (1 if V.mesh.comm.rank == 0 else 0)
    # the valves are the base: z is still in [0, 1]
    base = compute._bridge_base(V, ffun, b.cobiveco(), [])
    apex = lv_apex_point(V, ffun, b, axis)
    z, _ = z_lv(V, ffun, b, apex, None, {}, base=base)
    n = V.dofmap.index_map.size_local
    lo = V.mesh.comm.allreduce(float(z.x.array[:n].min()), op=MPI.MIN)
    hi = V.mesh.comm.allreduce(float(z.x.array[:n].max()), op=MPI.MAX)
    assert -1e-9 <= lo and hi <= 1 + 1e-9


@pytest.mark.mpi
@pytest.mark.slow
def test_lv_bridge_no_rv_facing(ukb_lv_3mm):
    V, ffun, b, axis, anchor = _setup(ukb_lv_3mm, rv_facing=False)
    assert b.rv_facing == []
    info: dict = {}
    out = compute._lv_bridges(V, ffun, b, axis, anchor, None, info)
    if "lv" not in out:  # the cut itself fails without the RV-facing outer surfaces: a fallback
        assert "lv" in info["bridge_fallback"]
        return
    br = out["lv"]
    _two_parts(br.info)
    # the sign-side rule (spec §5.4 step 4) puts the septal ring on the septum's side: nearer the
    # RV_SEPTUM facets (still tagged in ffun, but not among b's surfaces) than the free-wall ring
    tag = ukb_lv_3mm[2]["RV_SEPTUM"][0]
    assert _mean_distance(V, ffun, tag, br.ring_septal) < _mean_distance(
        V, ffun, tag, br.ring_free_wall
    )


# --- uvc.compute on LV-only meshes ---------------------------------------------------------------

_ELLIPSOID = {"lv_endo": "ENDO"}
NAMES = ("z", "rho", "phi", "nu", "phi_sin", "phi_cos")
# 1 vs 2 and 3 ranks: the sets are built on gathered, canonically ordered data, only the Laplace
# solves differ (Krylov tolerance); φ follows z through the centreline (test_lv_rotational.py)
RANK_TOL = {"phi": 1e-6, "phi_sin": 1e-6, "phi_cos": 1e-6}
UNTAGGED = "carry none of the given markers"

_cache: dict = {}


@pytest.fixture
def shared_tmp(tmp_path):
    comm = MPI.COMM_WORLD
    return comm.bcast(tmp_path if comm.rank == 0 else None, root=0)


def _by_coords(f):
    """Owned values of all ranks ordered by coordinates (the same on every rank)."""
    V = f.function_space
    n = V.dofmap.index_map.size_local
    x = gather(V.mesh.comm, dof_coordinates(V)[:n])
    v = gather(V.mesh.comm, f.x.array[:n])
    o = np.lexsort(x.T)
    return x[o], v[o]


def _all(c):
    return {
        k: _by_coords(f)
        for k, f in {**c.fields(), **{"laplace/" + k: f for k, f in c.laplace.items()}}.items()
    }


def _ellipsoid(name, request, caplog):
    """`uvc.compute` on an ellipsoid fixture (cached) and the untagged-facet warnings logged."""
    key = (name, MPI.COMM_WORLD.size)
    if key not in _cache:
        mesh, ffun, markers = request.getfixturevalue(name)
        with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
            c = uvc_compute(mesh, ffun, markers, names=_ELLIPSOID)
        _cache[key] = (c, [r for r in caplog.records if UNTAGGED in r.getMessage()])
    return _cache[key]


def _range(f):
    n = f.function_space.dofmap.index_map.size_local
    comm = f.function_space.mesh.comm
    a = f.x.array[:n]
    return (
        comm.allreduce(float(a.min(initial=np.inf)), op=MPI.MIN),
        comm.allreduce(float(a.max(initial=-np.inf)), op=MPI.MAX),
    )


@pytest.mark.mpi
def test_compute_lv_ellipsoid(request, caplog):
    c, untagged = _ellipsoid("lv_ellipsoid", request, caplog)
    assert type(c) is UVC
    for k, f in c.fields().items():
        assert np.all(np.isfinite(f.x.array)), k
    for k in ("z", "rho"):
        lo, hi = _range(getattr(c, k))
        assert 0.0 <= lo and hi <= 1.0, (k, lo, hi)
    lo, hi = _range(c.phi)
    assert -np.pi < lo and hi <= np.pi
    assert np.all(c.nu.x.array == -1.0)
    np.testing.assert_allclose(c.phi_sin.x.array, np.sin(c.phi.x.array))
    np.testing.assert_allclose(c.phi_cos.x.array, np.cos(c.phi.x.array))
    assert c.bridge is None  # a flat base: no bridge
    assert set(c.laplace) == {"z"}
    assert c.mesh.comm.allreduce(len(c.septum_facets)) == 0
    info = c.info
    json.dumps(info)
    assert info["geometry"] == "lv"
    assert info["phi_anchor"]["clue"] == "fixed"
    assert "phi_sign_check" not in info["phi_anchor"]  # no RV-facing surface, no AV
    assert info["centreline_levels"] >= 3
    assert info["untagged_boundary_facets"] == 0
    assert info["base_from_valves"] is False
    assert info["rho_clipped"] >= 0.0  # as BiV: the largest change made by the clip to [0, 1]
    assert "bridge_rho_clipped" not in info  # no valve bridge
    assert c.options["septum_point"] is None and c.options["anterior_point"] is None
    for k in ("septum_method", "t_sept", "septum_seed"):  # the BiV-only options
        assert c.options[k] is None, k
    assert c.options["bridges"] == []
    assert untagged == []
    # the same on 1, 2 and 3 ranks
    ser, _ = _ellipsoid("lv_ellipsoid_serial", request, caplog)
    ga, gb = _all(c), _all(ser)
    assert set(ga) == set(gb)
    for k in ga:
        assert np.array_equal(ga[k][0], gb[k][0]), k
        d = np.abs(ga[k][1] - gb[k][1]).max()
        assert d < RANK_TOL.get(k, 1e-7), (k, d)
    assert np.array_equal(c.apex, ser.apex)
    pa, ps = c.info["phi_anchor"], ser.info["phi_anchor"]
    assert set(pa) == set(ps)
    for k in pa:  # the facet geometry is summed exactly, but per facet in its local vertex order
        if isinstance(pa[k], list):
            np.testing.assert_allclose(pa[k], ps[k], rtol=0, atol=1e-12, err_msg=k)
        else:
            assert pa[k] == ps[k], k
    assert c.info["centreline_levels"] == ser.info["centreline_levels"]
    assert c.info["centreline_held_from"] is None  # a flat base: nothing held


@pytest.mark.mpi
def test_compute_lv_untagged_warning(lv_ellipsoid, caplog):
    """A boundary facet without any of the given markers: one warning (rank 0) naming their
    global number; the run completes."""
    mesh, ffun, markers = lv_ellipsoid
    fdim = mesh.topology.dim - 1
    epi = ffun.indices[ffun.values == markers["EPI"][0]]
    mid = dolfinx.mesh.compute_midpoints(mesh, fdim, epi)
    values = np.asarray(ffun.values).copy()
    on = np.isin(ffun.indices, epi[mid[:, 1] > 5.0])
    values[on] = 99
    tags = dolfinx.mesh.meshtags(mesh, fdim, ffun.indices, values)
    n_owned = mesh.topology.index_map(fdim).size_local
    expected = mesh.comm.allreduce(int(np.count_nonzero(ffun.indices[on] < n_owned)))
    assert expected > 0
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        c = uvc_compute(mesh, tags, markers, names=_ELLIPSOID)
    found = [r.getMessage() for r in caplog.records if UNTAGGED in r.getMessage()]
    assert len(found) == (1 if mesh.comm.rank == 0 else 0)
    if found:
        assert f"{expected} boundary facets" in found[0] and "LV-only" in found[0]
    assert c.info["untagged_boundary_facets"] == expected
    for k, f in c.fields().items():
        assert np.all(np.isfinite(f.x.array)), k


_STEPS = (
    "lv_long_axis",
    "phi_anchor",
    "lv_apex_point",
    "z_lv",
    "rho_lv",
    "rv_septum",
    "split",
    "rho",
    "apex_point",
    "z",
)


def _no_steps(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a step ran before the inputs were validated")

    for step in _STEPS:
        monkeypatch.setattr(compute, step, boom)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"septum_method": "normals"}, "septum_method"),
        ({"septum_method": "laplace"}, "septum_method"),
        ({"t_sept": 0.01}, "t_sept"),
        ({"septum_seed": [0.0, 1.0, 2.0]}, "septum_seed"),
        ({"bridges": ("rv",)}, "RV bridge"),
        ({"bridges": ("lv",)}, "MV and AV"),
        ({"bridges": ("la",)}, "unknown bridges"),
        ({"septum_point": [0.0, np.nan, 0.0]}, "septum_point"),
        ({"anterior_point": [0.0, 1.0]}, "anterior_point"),
        ({"apex": [0.0, 1.0]}, "apex"),
        ({"z_fronts": "many"}, "z_fronts"),
    ],
)
def test_compute_lv_rejects_biv_args(lv_ellipsoid, monkeypatch, kwargs, match):
    """[RF 3] BiV-only arguments (and malformed ones) on an LV-only mesh: a ValueError before any
    step runs."""
    mesh, ffun, markers = lv_ellipsoid
    _no_steps(monkeypatch)
    with pytest.raises(ValueError, match=match):
        uvc_compute(mesh, ffun, markers, names=_ELLIPSOID, **kwargs)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"septum_point": [0.0, 1.0, 2.0]}, "septum_point"),
        ({"anterior_point": [0.0, 1.0, 2.0]}, "anterior_point"),
        ({"names": {"septal_bridge": "SB"}}, "septal_bridge"),
    ],
)
def test_compute_biv_rejects_lv_args(biv_fine_pinned, monkeypatch, kwargs, match):
    """[RF 3] LV-only arguments on a BiV mesh: a ValueError before any step runs."""
    mesh, ffun, markers = biv_fine_pinned
    _no_steps(monkeypatch)
    with pytest.raises(ValueError, match=match):
        uvc_compute(mesh, ffun, markers, **kwargs)


def _circular(a, b):
    """|a - b| on the circle: phi = -pi and +pi are the same angle."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def test_compute_lv_p2_equals_p1(lv_ellipsoid, lv_ellipsoid_p2):
    """[RF 4] The ellipsoid with geometry degree 1 and 2: the same vertices, and coordinates that
    differ by the discretisation difference of the geometry only.

    The planned bound of 1e-8 does not hold, for the reason the BiV test
    (tests/uvc/test_compute.py, ``test_degree_2_mesh_equals_degree_1_on_the_vertices``) gives:
    the P1 Laplace problems of z and ρ on the curved cells of the degree-2 mesh have other
    stiffness matrices than on the straight-edged cells. Measured max |delta| (median, p95) on
    this coarse ellipsoid (psize 3, about one cell across the wall): z 7.1e-3 (7e-5, 5e-4) at the
    apex band, rho 3.3e-2 (0, 2.0e-2), phi (circular) 4.9e-4 (8e-7, 1.6e-5), phi_sin 1.5e-4,
    phi_cos 4.7e-4, nu 0; the anchor and the centreline's levels are the same."""
    (m1, f1, markers), (m2, f2, _) = lv_ellipsoid, lv_ellipsoid_p2
    assert fenicsx_compat.cmap(m2).degree == 2
    c1 = uvc_compute(m1, f1, markers, names=_ELLIPSOID)
    c2 = uvc_compute(m2, f2, markers, names=_ELLIPSOID)
    assert c1.info["centreline_levels"] == c2.info["centreline_levels"]
    assert c1.info["phi_anchor"]["clue"] == c2.info["phi_anchor"]["clue"] == "fixed"
    a, b = _all(c1), _all(c2)
    bounds = {"z": 1e-2, "rho": 5e-2, "nu": 0.0, "phi": 2e-3, "phi_sin": 2e-3, "phi_cos": 2e-3}
    p95 = {"z": 1e-3, "rho": 3e-2, "nu": 0.0, "phi": 1e-4, "phi_sin": 1e-4, "phi_cos": 1e-4}
    for k in NAMES:
        assert c2.fields()[k].function_space.element.basix_element.degree == 1, k
        assert np.array_equal(a[k][0], b[k][0]), k  # the degree-2 mesh adds mid-edge nodes only
        d = _circular(a[k][1], b[k][1]) if k == "phi" else np.abs(a[k][1] - b[k][1])
        assert d.max() <= bounds[k], (k, d.max())
        assert np.percentile(d, 95) <= p95[k], (k, np.percentile(d, 95))


@pytest.mark.mpi
@pytest.mark.slow
def test_compute_lv_ukb_rank_independent(ukb_lv_3mm, ukb_lv_3mm_serial):
    """The UKB LV-only result is the same on any number of ranks (spec section 6)."""
    c = uvc_compute(*ukb_lv_3mm)
    ser = uvc_compute(*ukb_lv_3mm_serial)
    ga, gb = _all(c), _all(ser)
    assert set(ga) == set(gb)
    assert ("bridge" in ga) == (c.bridge is not None)
    for k in ga:
        assert np.array_equal(ga[k][0], gb[k][0]), k
        d = np.abs(ga[k][1] - gb[k][1]).max()
        assert d < RANK_TOL.get(k, 1e-7), (k, d)  # the bridge labels (k == "bridge") are equal
    if c.bridge is not None:
        assert np.array_equal(ga["bridge"][1], gb["bridge"][1])
    assert np.array_equal(c.apex, ser.apex)
    pa, ps = c.info["phi_anchor"], ser.info["phi_anchor"]
    assert set(pa) == set(ps)
    for k in pa:
        if k == "phi_sign_check":  # a dict of floats (summed per facet in local vertex order)
            assert set(pa[k]) == set(ps[k])
            for kk in pa[k]:
                if isinstance(pa[k][kk], float):
                    assert pa[k][kk] == pytest.approx(ps[k][kk], abs=1e-9), kk
                else:
                    assert pa[k][kk] == ps[k][kk], kk
        elif isinstance(pa[k], list):
            np.testing.assert_allclose(pa[k], ps[k], rtol=0, atol=1e-12, err_msg=k)
        else:
            assert pa[k] == ps[k], k
    assert c.info["centreline_levels"] == ser.info["centreline_levels"]
    assert c.info["centreline_held_from"] == ser.info["centreline_held_from"]


@pytest.mark.mpi
@pytest.mark.slow
def test_compute_lv_ukb(ukb_lv_3mm, shared_tmp):
    mesh, ffun, markers = ukb_lv_3mm
    c = uvc_compute(mesh, ffun, markers)
    info = c.info
    assert info["geometry"] == "lv"
    anchor = info["phi_anchor"]
    assert anchor["clue"] == "rv_septum" and anchor["sign_rule"] == "chirality"
    assert anchor["phi_sign_check"]["ok"] is True
    for k, f in c.fields().items():
        assert np.all(np.isfinite(f.x.array)), k
    assert np.all(c.nu.x.array == -1.0)
    V = c.z.function_space
    n = V.dofmap.index_map.size_local
    comm = mesh.comm
    bridge = c.bridge.x.array[:n] if c.bridge is not None else np.zeros(n)
    # the septal anchor: φ is about 0 on the RV septum
    sept = _facet_mask(V, _owned_facets(mesh, ffun, markers["RV_SEPTUM"]))[:n] & (bridge == 0)
    total = comm.allreduce(float(c.phi.x.array[:n][sept].sum()))
    count = comm.allreduce(int(sept.sum()))
    assert count > 0 and abs(total / count) < 0.2, total / count
    if "lv" in info.get("bridges", {}):
        on = bridge == 1.0
        assert comm.allreduce(int(on.sum())) > 0
        lo = comm.allreduce(float(c.z.x.array[:n][on].min(initial=np.inf)), op=MPI.MIN)
        hi = comm.allreduce(float(c.z.x.array[:n][on].max(initial=-np.inf)), op=MPI.MAX)
        assert 1.0 - 1e-12 <= lo and hi <= 1.25 + 1e-12, (lo, hi)
        assert c.options["bridges"] == ["lv"]
    else:  # gmsh did not mesh it so that the cut works: a recorded fallback
        assert "lv" in info["bridge_fallback"]
    lo, hi = _range(c.z)
    assert 0.0 <= lo and hi <= 1.25 + 1e-12
    lo, hi = _range(c.rho)
    assert 0.0 <= lo and hi <= 1.0
    fn = shared_tmp / "uvc_lv.vtkhdf"
    save(c, fn)
    d = load(fn)
    assert type(d) is UVC
    assert d.info == json.loads(json.dumps(c.info))
    assert d.options == json.loads(json.dumps(c.options))
    assert d.mesh.comm.allreduce(len(d.septum_facets)) == 0
    ga, gb = _all(c), _all(d)
    assert set(ga) == set(gb)
    for k in ga:
        assert np.array_equal(ga[k][1], gb[k][1]), k
