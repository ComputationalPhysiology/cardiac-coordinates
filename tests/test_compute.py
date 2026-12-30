import os

from mpi4py import MPI

import dolfinx
import fenicsx_compat
import numpy as np
import pytest

import cardiac_coordinates
from cardiac_coordinates import Coordinates, compute
from cardiac_coordinates.parallel import dof_coordinates, gather
from cardiac_coordinates.transventricular import boundary_dofs

# On the coarse BiV ellipsoids the lambda search of the apicobasal extrapolation falls back to the
# initial lambda with this warning (MATLAB's catch; docs/differences.md): expected there.
LAMBDA = "ignore:Optimization of lambda failed"
NAMES = ("tv", "tm", "ab", "rt", "rtSin", "rtCos")


def _gathered(coords: Coordinates):
    """Exact vertex coordinates and every field and Laplace solution over the owned vertices,
    gathered on every rank and sorted by coordinates."""
    V = coords.tv.function_space
    n = V.dofmap.index_map.size_local
    x = gather(V.mesh.comm, dof_coordinates(V)[:n])
    funcs = {**coords.fields(), **{f"laplace/{k}": f for k, f in coords.laplace.items()}}
    vals = {k: gather(V.mesh.comm, f.x.array[:n]) for k, f in funcs.items()}
    o = np.lexsort(x.T)
    return x[o], {k: v[o] for k, v in vals.items()}


def _circ(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b)) % 1.0
    return np.minimum(d, 1.0 - d)


@pytest.fixture(scope="module")
def flat(biv_flat):
    mesh, ffun, markers = biv_flat
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Optimization of lambda failed")
        return compute(mesh, ffun, markers)


def test_compute_flat(flat, biv_flat):
    mesh, ffun, markers = biv_flat
    c = flat
    assert isinstance(c, Coordinates)
    assert c.variant == "cobiveco"
    assert c.bridge is None
    assert c.mesh is mesh and c.ffun is ffun
    assert c.markers == {k: tuple(v) for k, v in markers.items()}
    assert c.version == cardiac_coordinates.__version__
    assert c.valve_centres == {}
    assert set(c.fields()) == set(NAMES)
    for name, f in c.fields().items():
        assert f.name == name
        assert f.function_space.element.basix_element.degree == 1
        assert np.all(np.isfinite(f.x.array)), name
    assert set(np.unique(c.tv.x.array)) <= {0.0, 1.0}
    for f in (c.tm, c.ab, c.rt):
        assert f.x.array.min() >= 0.0 and f.x.array.max() <= 1.0
    for f in (c.rt_sin, c.rt_cos):
        assert np.abs(f.x.array).max() <= 1.0
    assert np.allclose(c.rt_sin.x.array, np.sin(2 * np.pi * c.rt.x.array), atol=1e-12)
    assert {"tv", "tm", "ridge", "ab"} <= set(c.laplace)
    for k, f in c.laplace.items():
        assert np.all(np.isfinite(f.x.array)), k
    assert np.isclose(np.linalg.norm(c.axes.long_axis), 1.0)
    for key in ("variant", "names", "petsc_options", "trajectory_petsc_options", "fiber_methods"):
        assert key in c.options
    assert c.options["variant"] == "cobiveco"


@pytest.mark.filterwarnings(LAMBDA)
def test_compute_options_recorded(biv_flat):
    mesh, ffun, markers = biv_flat
    # the apicobasal extrapolation is warm-started, so not "preonly"
    popts = {"ksp_type": "gmres", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
    topts = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
    renamed = {{"LV_ENDO": "L", "RV_ENDO": "R"}.get(k, k): v for k, v in markers.items()}
    names = {"lv_endo": "L", "rv_endo": "R"}
    c = compute(
        mesh,
        ffun,
        renamed,
        names=names,
        variant="cobiveco",
        petsc_options=popts,
        trajectory_petsc_options=topts,
    )
    assert c.options["petsc_options"] == popts
    assert c.options["trajectory_petsc_options"] == topts
    assert c.options["names"] == names
    assert c.options["fiber_methods"] == []
    assert c.options["doste_apex"] is None
    assert np.all(np.isfinite(c.ab.x.array))


def test_compute_rejects_bad_markers(biv_flat):
    mesh, ffun, markers = biv_flat
    no_epi = {k: v for k, v in markers.items() if k != "EPI"}
    with pytest.raises(ValueError, match="EPI"):
        compute(mesh, ffun, no_epi)
    with pytest.raises(ValueError, match="Partial valve set"):
        compute(mesh, ffun, {**markers, "MV": (11, 2), "AV": (12, 2)})
    with pytest.raises(ValueError, match="four valves"):
        compute(mesh, ffun, markers, variant="cobivecox")
    no_base = {k: v for k, v in markers.items() if k != "BASE"}
    with pytest.raises(ValueError, match="BASE"):
        compute(mesh, ffun, no_base)


@pytest.mark.mpi
@pytest.mark.filterwarnings(LAMBDA)
def test_compute_mpi_equal(biv_fine, biv_fine_serial):
    # biv_fine, as test_rt_mpi: on biv_flat (one cell across the wall) tm differs by ~1e-4
    # between two dof orderings of the same mesh
    x, v = _gathered(compute(*biv_fine))
    x1, v1 = _gathered(compute(*biv_fine_serial))
    assert np.array_equal(x, x1)
    assert set(v) == set(v1)
    for k in v:
        d = _circ(v[k], v1[k]) if k == "rt" else np.abs(v[k] - v1[k])
        assert d.max() < 1e-6, (k, d.max())


def _sorted_owned(V, *arrays):
    """Arrays given per local dof, over the owned dofs, gathered and sorted by exact vertex
    coordinates (the order of `_gathered`)."""
    n = V.dofmap.index_map.size_local
    o = np.lexsort(gather(V.mesh.comm, dof_coordinates(V)[:n]).T)
    return [gather(V.mesh.comm, np.asarray(a)[:n])[o] for a in arrays]


def _flags(V, ffun, tag):
    f = np.zeros(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts)
    f[boundary_dofs(V, ffun, [tag])] = 1.0
    return f


#: |delta| bound between the P1 and the P2 mesh, outside the masks of `test_compute_p2_mesh`
P2_TOL = 0.05


@pytest.mark.filterwarnings(LAMBDA)
def test_compute_p2_mesh(biv_fine_pinned_pair):
    """The same BiV (biv_fine) with geometry degree 1 and 2: P1 fields, equal within 0.05 at every
    vertex outside documented masks (measured on 4553 vertices, max outside the masks in
    brackets):

    The meshes are pinned (``biv_fine_pinned_pair``, a release asset meshed with gmsh 4.15.2):
    the masks below are measured on them. On the same BiV meshed by other gmsh versions, or at
    char_length 0.24-0.265, the max outside the masks reaches 0.09 at the rt apex singularity
    and in the ab extrapolation towards the base, the two mechanisms named below.

    - tv [0]: vertices whose tv Laplace value is within 0.01 of 0.5 (46). tv = round(Laplace),
      and the Laplace solution of the curved domain differs by up to 0.0098, so values of
      0.501-0.505 become 0.493-0.500 (12 vertices flip; 5 cells change side, cell means within
      0.003 of 0.5).
    - tm [0.023]: the rim, vertices on BASE and an endocardium (88; trajectory distances of either
      sign there on both meshes, up to 1.0), and the vertices that are septal on one mesh only
      (1; the septum follows those cells, so the vertex is a Dirichlet 0 or an endocardial 1).
    - rt [0.022]: the rim (88; up to 0.13). No apex mask is needed.
    - rtSin, rtCos [0.035, 0.025]: BASE (273; rtSin up to 0.33, rtCos up to 0.79). They are
      sin and cos of 2 pi rt, so the rt difference on BASE (0.022 off the rim, checked above) is
      amplified up to 2 pi.
    - ab [0.044]: RV-endocardium vertices with ab > 0.6 on either mesh (529, 11.6%; up to 0.073 at
      26 vertices, all on the RV endocardium with tm = 1 and P1 ab 0.62-0.93). Not a P2 defect:
      given the P1 mesh's tm, rtSin, rtCos and abLaplace, the apicobasal step on the P2 mesh gives
      the P1 ab within 0.001 everywhere (checked below), and abLaplace itself differs by 0.0027
      at most (checked unmasked), so the difference comes from the geometry's change of tm and rt,
      extrapolated beyond the last tm isosurface (0.95) towards the base.

    Unmasked: the tv and ab Laplace solutions (max 0.0098 and 0.0027). Each mask is below 12% of
    the vertices.
    """
    from cardiac_coordinates.apicobasal import apicobasal_on
    from cardiac_coordinates.result import _compute

    (mesh1, ffun1_in, markers), (mesh2, ffun2, _) = biv_fine_pinned_pair
    assert fenicsx_compat.cmap(mesh2).degree == 2
    i1: dict = {}
    i2: dict = {}
    c1 = _compute(mesh1, ffun1_in, markers, info=i1)
    c2 = _compute(mesh2, ffun2, markers, info=i2)
    for name, f in c2.fields().items():
        assert f.function_space.element.basix_element.degree == 1, name
        assert np.all(np.isfinite(f.x.array)), name
    x1, v1 = _gathered(c1)
    x2, v2 = _gathered(c2)
    assert np.array_equal(x1, x2)  # the P2 mesh adds mid-edge nodes only

    V1, V2 = c1.tv.function_space, c2.tv.function_space
    ffun1 = c1.ffun
    tags = {k: markers[n][0] for k, n in (("base", "BASE"), ("lv", "LV_ENDO"), ("rv", "RV_ENDO"))}
    base, lv, rv = (
        f > 0.5 for f in _sorted_owned(V1, *(_flags(V1, ffun1, t) for t in tags.values()))
    )
    sept = []
    for V, info in ((V1, i1), (V2, i2)):
        f = np.zeros(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts)
        f[info["septum"].septal_dofs] = 1.0
        sept.append(_sorted_owned(V, f)[0] > 0.5)
    rim = base & (lv | rv)
    masks = {
        "tv": np.abs(v1["laplace/tv"] - 0.5) < 0.01,
        "tm": rim | (sept[0] != sept[1]),
        "rt": rim,
        "rtSin": base,
        "rtCos": base,
        "ab": rv & (np.maximum(v1["ab"], v2["ab"]) > 0.6),
    }
    for k in NAMES:
        d = _circ(v2[k], v1[k]) if k == "rt" else np.abs(v2[k] - v1[k])
        m = masks[k]
        assert m.sum() < 0.12 * len(d), (k, m.sum())
        assert d[~m].max() < P2_TOL, (k, d[~m].max(), m.sum())
        assert np.median(d) < 0.01 and np.percentile(d, 95) < P2_TOL, k
    # the continuous Laplace solutions behind tv and ab, unmasked
    for k in ("laplace/tv", "laplace/ab"):
        assert np.abs(v2[k] - v1[k]).max() < P2_TOL, (k, np.abs(v2[k] - v1[k]).max())

    # the apicobasal step itself on the curved mesh: the P1 mesh's inputs give the P1 ab
    order1 = np.lexsort(dof_coordinates(V1).T)
    order2 = np.lexsort(dof_coordinates(V2).T)

    def onto_p2(f1):
        f2 = dolfinx.fem.Function(V2)
        f2.x.array[order2] = f1.x.array[order1]
        return f2

    ab = apicobasal_on(
        V2,
        onto_p2(c1.tm),
        onto_p2(c1.laplace["ab"]),
        onto_p2(c1.rt_sin),
        onto_p2(c1.rt_cos),
        boundary_dofs(V2, ffun2, [tags["base"]]),
        c1.axes.apex,
    )
    assert np.abs(ab.x.array[order2] - c1.ab.x.array[order1]).max() < 0.005


# --- reference case (slow) ------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.filterwarnings(LAMBDA)  # falls back on the reference meshes (docs/differences.md)
def test_compute_cobivecox_case(reference_zip, tmp_path_factory):
    from cardiac_coordinates import datasets, from_cobiveco_folder

    comm = MPI.COMM_WORLD
    if comm.size == 1:  # on one rank both runs are the same serial run (about 12 minutes)
        pytest.skip("compares a run on several ranks with a serial one: run under mpirun")
    case = "CHD0017001"
    root = comm.bcast(str(tmp_path_factory.mktemp("compute")) if comm.rank == 0 else None, root=0)
    if comm.rank == 0:
        datasets.extract_case(reference_zip, case, root)
    comm.barrier()
    mesh, ffun, markers = from_cobiveco_folder(os.path.join(root, case), comm, case=case)
    c = compute(mesh, ffun, markers)
    assert c.variant == "cobivecox"
    assert c.bridge is not None
    assert set(c.fields()) == {*NAMES, "bridge"}
    assert set(c.valve_centres) == {"mv", "av", "tv", "pv"}
    for f in c.fields().values():
        assert np.all(np.isfinite(f.x.array))
    assert {"tv", "tm", "ridge", "ab", "tv_ventricles", "ab_lv_bridge", "rt_rv_bridge"} <= set(
        c.laplace
    )
    vent = c.bridge.x.array == 0
    for f in (c.rt, c.ab):
        assert f.x.array[vent].min() >= 0.0 and f.x.array[vent].max() <= 1.0
    # against the authors' result: ventricles within the go/no-go thresholds (Task 12)
    from cardiac_coordinates.compare import reference_values

    V = c.tv.function_space
    n = V.dofmap.index_map.size_local
    x = gather(comm, V.tabulate_dof_coordinates()[:n])
    ours = {k: gather(comm, f.x.array[:n]) for k, f in c.fields().items()}
    assert set(np.unique(ours["bridge"])) == {0.0, 1.0, 2.0}
    if comm.rank != 0:
        return
    ref = reference_values(x, os.path.join(root, case, "result.vtu"), ["tv", "rt", "ab"])
    assert np.mean(ours["tv"] != ref["tv"]) < 0.01
    vent_all = ours["bridge"] == 0
    sel = vent_all & (ref["ab"] <= 1.0) & (ref["rt"] <= 1.0)
    assert np.median(_circ(ours["rt"][sel], ref["rt"][sel])) < 0.005
    assert np.median(np.abs(ours["ab"][sel] - ref["ab"][sel])) < 0.01


#: direct solves everywhere: iterative (CG + GAMG) noise alone differs by up to 1.5e-6 between
#: partitions on a reference case (rtCos, measured), which would hide the partition dependence
DIRECT = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
#: ab differs by up to 2e-6 on CHD0017001 (1 vs 2 or 3 ranks, direct solves; two runs on the same
#: 2 ranks differ by 1.7e-6). The apicobasal step itself no longer depends on the partition
#: (test_apicobasal_on_partition_independent: 3e-15 with identical inputs). What remains is its
#: input: MUMPS leaves about 1e-14 in the Laplace solutions (not reproducible even run to run), and
#: the smoothing spline amplifies round-off in the contour points by up to 1e7 where two points lie
#: just above DUPLICATE_TOL (1e-4 h, MATLAB's value) apart. Neither is changed (author's decision).
AB_TOL = 1e-5


@pytest.mark.slow
@pytest.mark.mpi
@pytest.mark.filterwarnings(LAMBDA)  # falls back on the reference meshes (docs/differences.md)
def test_compute_cobivecox_mpi_equal(reference_zip, tmp_path_factory):
    """CobivecoX on a reference case (with bridges) is the same on any number of ranks as on one:
    every field and Laplace solution within 1e-6 (``ab`` within `AB_TOL`), matched by exact vertex
    coordinates, with direct solves."""
    from cardiac_coordinates import datasets, from_cobiveco_folder

    comm = MPI.COMM_WORLD
    if comm.size == 1:  # on one rank both runs are the same serial run (about 12 minutes)
        pytest.skip("compares a run on several ranks with a serial one: run under mpirun")
    case = "CHD0017001"
    root = comm.bcast(str(tmp_path_factory.mktemp("mpi_eq")) if comm.rank == 0 else None, root=0)
    if comm.rank == 0:
        datasets.extract_case(reference_zip, case, root)
    comm.barrier()
    folder = os.path.join(root, case)
    opts = dict(petsc_options=DIRECT)
    x, v = _gathered(compute(*from_cobiveco_folder(folder, comm, case=case), **opts))
    x1, v1 = _gathered(compute(*from_cobiveco_folder(folder, MPI.COMM_SELF, case=case), **opts))
    assert np.array_equal(x, x1)
    assert set(v) == set(v1)
    for k in v:
        d = _circ(v[k], v1[k]) if k == "rt" else np.abs(v[k] - v1[k])
        assert d.max() < (AB_TOL if k == "ab" else 1e-6), (k, d.max())
