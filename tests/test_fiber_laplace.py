"""The Laplace solutions of the fiber methods of Bayer et al. (LDRB) and Doste et al., against
fenicsx-ldrb 0.5.0 (a test dependency only)."""

import os
import shutil

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates import compute
from cardiac_coordinates.fiber_laplace import (
    bayer_laplacians,
    closest_dofs,
    doste_laplacians,
    find_apex,
    laplace_space,
)
from cardiac_coordinates.parallel import dof_coordinates, gather

ldrb = pytest.importorskip("ldrb")

# On the coarse BiV ellipsoids the lambda search of the apicobasal extrapolation falls back to the
# initial lambda with this warning (MATLAB's catch; docs/differences.md): expected there.
LAMBDA = "ignore:Optimization of lambda failed"
BAYER_KEYS = {"lv", "rv", "epi", "apex", "lv_rv"}
DOSTE_KEYS = {"phi", "lv_rv", "psi_lv_basal", "psi_lv_ot", "w_lv", "psi_rv_basal", "psi_rv_ot"}
DOSTE_KEYS |= {"w_rv"}
# the same options on both sides (fenicsx-ldrb's defaults, which are also the package's)
OPTS = {"ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": 1e-10, "ksp_error_if_not_converged": True}


def _ldrb_markers(markers):
    """fenicsx-ldrb's Bayer markers from the package's names."""
    tag = {k: [int(v[0])] for k, v in markers.items()}
    return {"lv": tag["LV_ENDO"], "rv": tag["RV_ENDO"], "epi": tag["EPI"], "base": tag["BASE"]}


def _assert_equal(ours, ref, keys):
    assert set(ours) == keys
    assert set(ref) == keys
    for k in keys:
        V, Vr = ours[k].function_space, ref[k].function_space
        assert V.element.basix_element.degree == Vr.element.basix_element.degree
        d = np.abs(ours[k].x.array - ref[k].x.array).max(initial=0.0)
        assert d < 1e-12, (k, d)


def _sorted_owned(f):
    """Owned values of a P1 function and their exact coordinates, gathered and sorted."""
    V = f.function_space
    n = V.dofmap.index_map.size_local
    x = gather(V.mesh.comm, dof_coordinates(V)[:n])
    v = gather(V.mesh.comm, f.x.array[:n])
    o = np.lexsort(x.T)
    return x[o], v[o]


# --- Bayer --------------------------------------------------------------------------------------


@pytest.mark.mpi
def test_bayer_equals_ldrb(biv_flat):
    mesh, ffun, markers = biv_flat
    m = _ldrb_markers(markers)
    ours = bayer_laplacians(mesh, ffun, m, petsc_options=OPTS)
    ref = ldrb.ldrb.scalar_laplacians(mesh, m, ffun, petsc_options=OPTS)
    _assert_equal(ours, ref, BAYER_KEYS)
    for f in ours.values():
        assert f.function_space.element.basix_element.degree == 1


@pytest.mark.mpi
def test_bayer_equals_ldrb_p2(biv_fine_p2):
    """On a mesh of geometry degree 2 the problems are solved with P2 (fenicsx-ldrb's
    ``laplace_space``)."""
    mesh, ffun, markers = biv_fine_p2
    m = _ldrb_markers(markers)
    ours = bayer_laplacians(mesh, ffun, m, petsc_options=OPTS)
    ref = ldrb.ldrb.scalar_laplacians(mesh, m, ffun, petsc_options=OPTS)
    _assert_equal(ours, ref, BAYER_KEYS)
    assert laplace_space(mesh).element.basix_element.degree == 2
    for f in ours.values():
        assert f.function_space.element.basix_element.degree == 2


def test_bayer_apex_marker_and_no_rv(biv_flat):
    """fenicsx-ldrb's conventions: an ``apex`` marker replaces the apex point, and without
    ``rv`` there is no ``rv`` or ``lv_rv`` solution."""
    mesh, ffun, markers = biv_flat
    m = _ldrb_markers(markers)
    m_apex = {**m, "apex": m["epi"]}
    _assert_equal(
        bayer_laplacians(mesh, ffun, m_apex, petsc_options=OPTS),
        ldrb.ldrb.scalar_laplacians(mesh, m_apex, ffun, petsc_options=OPTS),
        BAYER_KEYS,
    )
    no_rv = {k: v for k, v in m.items() if k != "rv"}
    _assert_equal(
        bayer_laplacians(mesh, ffun, no_rv, petsc_options=OPTS),
        ldrb.ldrb.scalar_laplacians(mesh, no_rv, ffun, petsc_options=OPTS),
        {"lv", "epi", "apex"},
    )


def test_bayer_bad_markers(biv_flat):
    mesh, ffun, markers = biv_flat
    m = _ldrb_markers(markers)
    with pytest.raises(ValueError, match="base"):
        bayer_laplacians(mesh, ffun, {k: v for k, v in m.items() if k != "base"})


@pytest.mark.mpi
def test_bayer_mpi_equal(biv_flat, biv_flat_serial):
    """The apex point (the maximum of the apex Poisson problem) and every solution are the same
    on any number of ranks."""
    a = bayer_laplacians(biv_flat[0], biv_flat[1], _ldrb_markers(biv_flat[2]))
    b = bayer_laplacians(*biv_flat_serial[:2], _ldrb_markers(biv_flat_serial[2]))
    for k in sorted(BAYER_KEYS):  # the same order on every rank (gather is collective)
        x, v = _sorted_owned(a[k])
        x1, v1 = _sorted_owned(b[k])
        assert np.array_equal(x, x1)
        assert np.abs(v - v1).max() < 1e-6, k
    # the apex point: the one dof where "apex" is zero
    x, v = _sorted_owned(a["apex"])
    x1, v1 = _sorted_owned(b["apex"])
    assert np.array_equal(x[v == 0.0], x1[v1 == 0.0])
    assert np.sum(v == 0.0) == 1


@pytest.mark.mpi
def test_closest_dofs_partition_independent(biv_flat, biv_flat_serial):
    """The closest dof is chosen by exact coordinates, ties (equidistant dofs) to the
    lexicographically smallest coordinates, so the same point on any number of ranks."""
    out = []
    for mesh, _, _ in (biv_flat, biv_flat_serial):
        V = laplace_space(mesh)
        x = dof_coordinates(V)
        # the centre of the mesh's bounding box (many equidistant vertices on the axis of the
        # ellipsoid) and an off-axis point
        xa = gather(mesh.comm, x[: V.dofmap.index_map.size_local])
        lo, hi = xa.min(axis=0), xa.max(axis=0)
        found = []
        for p in (0.5 * (lo + hi), np.array([0.3, -2.0, 0.7])):
            dofs = closest_dofs(V, p)
            n = V.dofmap.index_map.size_local
            owned = x[dofs[dofs < n]]
            pts = gather(mesh.comm, owned)
            assert len(pts) == 1
            if len(dofs):
                assert np.all(x[dofs] == pts[0])
            found.append(pts[0])
        out.append(found)
    assert np.array_equal(out[0], out[1])


# --- Doste --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ukb_mean(request, tmp_path_factory):
    """The UKB mean shape (ED) with outflow tracts and valves, generated once with
    cardiac-geometriesx and ukb-atlas and cached in the pytest cache."""
    cg_mesh = pytest.importorskip("cardiac_geometries.mesh")
    try:
        import ukb.cli  # noqa: F401
    except ImportError as e:
        pytest.skip(f"ukb-atlas is not installed: {e}")
    if shutil.which("gmsh") is None:
        try:
            import gmsh  # noqa: F401
        except ImportError:
            pytest.skip("gmsh is not available to mesh the UKB atlas")
    comm = MPI.COMM_WORLD
    outdir = None
    if comm.rank == 0:
        try:
            outdir = str(request.config.cache.mkdir("ukb_mean_ed_10"))
        except Exception:
            outdir = str(tmp_path_factory.mktemp("ukb_mean"))
    outdir = comm.bcast(outdir, root=0)
    reuse = os.path.isfile(os.path.join(outdir, "info.json"))
    kwargs = dict(char_length_max=10.0, char_length_min=10.0, create_fibers=False, comm=comm)
    try:
        geo = cg_mesh.ukb(outdir, reuse_mesh=reuse, **kwargs)
    except (ValueError, FileNotFoundError):  # an incompatible or incomplete earlier mesh
        geo = cg_mesh.ukb(outdir, reuse_mesh=False, **kwargs)
    markers = {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}
    return geo.mesh, geo.ffun, markers


def _doste_markers(markers):
    t = {k: v for k, v in markers.items()}
    return {
        "lv": t["LV_ENDO"],
        "rv": t["RV_ENDO"],
        "epi": t["EPI"],
        "mv": t["MV"],
        "av": t["AV"],
        "tv": t["TV"],
        "pv": t["PV"],
    }


@pytest.mark.slow
@pytest.mark.mpi
def test_doste_equals_ldrb(ukb_mean):
    mesh, ffun, markers = ukb_mean
    m = _doste_markers(markers)
    apex_lv = find_apex(mesh, ffun, m["lv"], m["mv"])
    apex_rv = find_apex(mesh, ffun, m["rv"], m["tv"])
    assert np.array_equal(apex_lv, ldrb.doste.find_apex(mesh, ffun, m["lv"], m["mv"]))
    assert np.array_equal(apex_rv, ldrb.doste.find_apex(mesh, ffun, m["rv"], m["tv"]))
    ours = doste_laplacians(mesh, ffun, m, apex_lv, apex_rv, petsc_options=OPTS)
    ref = ldrb.doste.scalar_laplacians(mesh, ffun, m, apex_lv, apex_rv, petsc_options=OPTS)
    _assert_equal(ours, ref, DOSTE_KEYS)
    for k, f in ours.items():
        assert f.name == k


def test_doste_requires_valves(biv_flat):
    mesh, ffun, markers = biv_flat
    m = _ldrb_markers(markers)
    no_valves = {k: v for k, v in m.items() if k != "base"}
    with pytest.raises(ValueError, match="mv"):
        doste_laplacians(mesh, ffun, no_valves, np.zeros(3), np.zeros(3))
    fake = {**no_valves, "mv": [101], "av": [102], "tv": [103], "pv": [104]}
    with pytest.raises(ValueError, match="apex_rv"):
        doste_laplacians(mesh, ffun, fake, np.zeros(3))
    # the suffix about the valves only when valves are missing
    with pytest.raises(ValueError, match="missing markers \\['epi'\\]") as e:
        doste_laplacians(mesh, ffun, {k: v for k, v in fake.items() if k != "epi"}, np.zeros(3))
    assert "valve" not in str(e.value)
    with pytest.raises(ValueError, match="CobivecoX valve markers"):
        doste_laplacians(mesh, ffun, no_valves, np.zeros(3), np.zeros(3))


@pytest.mark.mpi
def test_unknown_markers_ignored(biv_flat, caplog):
    """As fenicsx-ldrb: unknown names are ignored with a logged warning (once, on rank 0)."""
    import logging

    mesh, ffun, markers = biv_flat
    m = _ldrb_markers(markers)
    ref = bayer_laplacians(mesh, ffun, m, petsc_options=OPTS)
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        ours = bayer_laplacians(mesh, ffun, {**m, "LV": [1]}, petsc_options=OPTS)
    _assert_equal(ours, ref, BAYER_KEYS)
    warned = [r for r in caplog.records if "ignoring unknown markers ['LV']" in r.getMessage()]
    assert len(warned) == (1 if mesh.comm.rank == 0 else 0)
    caplog.clear()
    # Doste: the warning comes before any solve, then the missing valves raise
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        with pytest.raises(ValueError, match="mv"):
            doste_laplacians(mesh, ffun, m, np.zeros(3), np.zeros(3))
    warned = [r for r in caplog.records if "ignoring unknown markers ['base']" in r.getMessage()]
    assert len(warned) == (1 if mesh.comm.rank == 0 else 0)


# --- compute ------------------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.filterwarnings(LAMBDA)
def test_fiber_methods_in_compute(biv_flat):
    mesh, ffun, markers = biv_flat
    c = compute(mesh, ffun, markers, fiber_methods=("bayer",))
    assert c.options["fiber_methods"] == ["bayer"]
    assert c.options["doste_apex"] is None
    bayer = {k.removeprefix("bayer/"): f for k, f in c.laplace.items() if k.startswith("bayer/")}
    assert set(bayer) == BAYER_KEYS
    assert not any(k.startswith("doste/") for k in c.laplace)
    ref = bayer_laplacians(mesh, ffun, _ldrb_markers(markers))
    for k, f in bayer.items():
        assert f.name == f"bayer/{k}"
        assert np.abs(f.x.array - ref[k].x.array).max() < 1e-12, k
    # the coordinates' own Laplace solutions are still there
    assert {"tv", "tm", "ridge", "ab"} <= set(c.laplace)


def test_fiber_methods_rejected_before_solving(biv_flat):
    mesh, ffun, markers = biv_flat
    with pytest.raises(ValueError, match="CobivecoX"):
        compute(mesh, ffun, markers, fiber_methods=["doste"])
    with pytest.raises(ValueError, match="unknown fiber method"):
        compute(mesh, ffun, markers, fiber_methods=["ldrb"])


def test_markers_from_boundaries(biv_flat):
    """The fiber markers follow `names` (as compute() resolves them); without solving."""
    from cardiac_coordinates.fiber_laplace import bayer_markers, doste_markers
    from cardiac_coordinates.markers import boundaries_from_markers

    _, _, markers = biv_flat
    renamed = {{"LV_ENDO": "L", "RV_ENDO": "R"}.get(k, k): v for k, v in markers.items()}
    b = boundaries_from_markers(renamed, {"lv_endo": "L", "rv_endo": "R"})
    assert bayer_markers(b) == _ldrb_markers(markers)
    with pytest.raises(ValueError, match="CobivecoX"):
        doste_markers(b)
    valves = {"MV": (11, 2), "AV": (12, 2), "TV": (13, 2), "PV": (14, 2)}
    bx = boundaries_from_markers({**markers, **valves})
    tag = {k: [int(v[0])] for k, v in markers.items()}
    assert bayer_markers(bx) == {**_ldrb_markers(markers), "base": tag["BASE"] + [11, 12, 13, 14]}
    assert doste_markers(bx) == {
        "lv": tag["LV_ENDO"],
        "rv": tag["RV_ENDO"],
        "epi": tag["EPI"],
        "mv": [11],
        "av": [12],
        "tv": [13],
        "pv": [14],
    }


@pytest.mark.slow
@pytest.mark.filterwarnings(LAMBDA)
def test_fiber_methods_in_compute_cobivecox(reference_zip, tmp_path_factory):
    """Both methods on a CobivecoX case: Doste with fenicsx-ldrb's apices (``find_apex``)."""
    from cardiac_coordinates import datasets, from_cobiveco_folder

    comm = MPI.COMM_WORLD
    case = "CHD0017001"
    root = comm.bcast(str(tmp_path_factory.mktemp("fib")) if comm.rank == 0 else None, root=0)
    if comm.rank == 0:
        datasets.extract_case(reference_zip, case, root)
    comm.barrier()
    mesh, ffun, markers = from_cobiveco_folder(os.path.join(root, case), comm, case=case)
    c = compute(mesh, ffun, markers, fiber_methods=["bayer", "doste"])
    assert {f"doste/{k}" for k in DOSTE_KEYS} <= set(c.laplace)
    assert {f"bayer/{k}" for k in BAYER_KEYS} <= set(c.laplace)
    apex = c.options["doste_apex"]
    assert set(apex) == {"lv", "rv"}
    for v in apex.values():
        assert isinstance(v, list) and len(v) == 3 and all(type(a) is float for a in v)
    t = {k: [int(v[0])] for k, v in markers.items()}
    m = {
        "lv": t["LV_ENDO"],
        "rv": t["RV_ENDO"],
        "epi": t["EPI"],
        **{v.lower(): t[v] for v in ("MV", "AV", "TV", "PV")},
    }
    apex_lv = ldrb.doste.find_apex(mesh, ffun, m["lv"], m["mv"])
    apex_rv = ldrb.doste.find_apex(mesh, ffun, m["rv"], m["tv"])
    assert apex["lv"] == apex_lv.tolist() and apex["rv"] == apex_rv.tolist()
    ref = ldrb.doste.scalar_laplacians(mesh, ffun, m, apex_lv, apex_rv, petsc_options=OPTS)
    for k in DOSTE_KEYS:
        f = c.laplace[f"doste/{k}"]
        assert np.all(np.isfinite(f.x.array))
        assert np.abs(f.x.array - ref[k].x.array).max() < 1e-6, k
    assert isinstance(c.laplace["doste/phi"], dolfinx.fem.Function)
