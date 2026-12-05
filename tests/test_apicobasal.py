import os
import time
import warnings

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates import linalg
from cardiac_coordinates.apicobasal import apicobasal
from cardiac_coordinates.axes import heart_axes
from cardiac_coordinates.datasets import COBIVECOX_CASES
from cardiac_coordinates.markers import boundaries_from_markers
from cardiac_coordinates.parallel import gather
from cardiac_coordinates.rotational import rotational
from cardiac_coordinates.transmural import transmural
from cardiac_coordinates.transventricular import boundary_dofs, transventricular

#: the retry of a failed default solve and the PETSc options are PETSc's
requires_petsc = pytest.mark.skipif(not linalg.HAS_PETSC, reason="tests the PETSc solver")


def _run(mesh, ffun, markers, variant="cobiveco", petsc_options=None):
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = boundaries_from_markers(markers)
    s = transventricular(V, ffun, b, petsc_options)
    t = transmural(V, ffun, b, s, variant, petsc_options)
    ax = heart_axes(V, ffun, b, s, variant)
    r = rotational(V, ffun, b, s, t, ax, petsc_options)
    # On the coarse BiV ellipsoids the lambda search cannot reach the misfit target and falls back
    # to the initial lambda with a warning (MATLAB's catch; docs/differences.md): expected here.
    # Any other warning is passed on.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ab = apicobasal(V, ffun, b, t, r, ax, petsc_options=petsc_options)
    for w in caught:
        if not str(w.message).startswith("Optimization of lambda failed"):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return V, b, s, t, ax, r, ab


@pytest.fixture(scope="module")
def flat(biv_flat):
    mesh, ffun, markers = biv_flat
    return (mesh, ffun, *_run(mesh, ffun, markers))


def _gathered(V, *fields):
    n = V.dofmap.index_map.size_local
    x = gather(V.mesh.comm, V.tabulate_dof_coordinates()[:n])
    vals = [gather(V.mesh.comm, f.x.array[:n]) for f in fields]
    o = np.lexsort(np.round(x, 8).T)
    return x[o], [v[o] for v in vals]


def test_ab_finite(flat):
    mesh, ffun, V, b, s, t, ax, r, ab = flat
    assert ab.function_space is V
    assert ab.name == "ab"
    assert np.all(np.isfinite(ab.x.array))
    assert ab.x.array.min() >= 0.0 and ab.x.array.max() <= 1.0


def test_ab_apex_base(flat):
    mesh, ffun, V, b, s, t, ax, r, ab = flat
    x, (v,) = _gathered(V, ab)
    apex = np.argmin(np.linalg.norm(x - ax.apex, axis=1))
    assert v[apex] <= 0.02
    base = boundary_dofs(V, ffun, [b.base])
    lo = mesh.comm.allreduce(float(ab.x.array[base].min(initial=1.0)), op=MPI.MIN)
    assert lo >= 0.98


def test_ab_monotone_along_long_axis(flat):
    from scipy.stats import spearmanr

    mesh, ffun, V, b, s, t, ax, r, ab = flat
    x, (v,) = _gathered(V, ab)
    rho = spearmanr(v, -(x @ ax.long_axis)).statistic
    assert rho > 0.95


@pytest.mark.mpi
def test_ab_mpi(biv_fine, biv_fine_serial):
    *_, ab = _run(*biv_fine)
    *_, ab1 = _run(*biv_fine_serial)
    x, (v,) = _gathered(ab.function_space, ab)
    x1, (v1,) = _gathered(ab1.function_space, ab1)
    assert x.shape == x1.shape and np.allclose(x, x1, atol=1e-8)
    assert np.abs(v - v1).max() < 1e-6


#: direct solves for the inputs of `test_apicobasal_on_partition_independent` (no Krylov noise)
DIRECT = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


@pytest.mark.mpi
@pytest.mark.filterwarnings("ignore:Optimization of lambda failed")  # expected on this mesh
def test_apicobasal_on_partition_independent(biv_fine, biv_fine_serial):
    """Given bit-identical inputs, the apicobasal step on N ranks gives the 1-rank ``ab`` within
    1e-13 and the same initial lambda bit for bit: its contours, point location and sums do not
    depend on the partition. The inputs are the fields of a serial run (direct solves), copied to
    the distributed mesh by exact vertex coordinates; what remains is the floor of the parallel
    PETSc products and MUMPS."""
    from scipy.spatial import cKDTree

    from cardiac_coordinates.apicobasal import apicobasal_on
    from cardiac_coordinates.parallel import dof_coordinates

    comm = MPI.COMM_WORLD
    mesh1, ffun1, markers = biv_fine_serial
    b = boundaries_from_markers(markers)
    V1 = dolfinx.fem.functionspace(mesh1, ("Lagrange", 1))
    s = transventricular(V1, ffun1, b, DIRECT)
    t = transmural(V1, ffun1, b, s, "cobiveco", DIRECT)
    ax = heart_axes(V1, ffun1, b, s, "cobiveco")
    r = rotational(V1, ffun1, b, s, t, ax, DIRECT)
    fields1 = np.column_stack([f.x.array for f in (t.tm, r.ab_laplace, r.rt_sin, r.rt_cos)])
    # every rank ran the same serial solves; take rank 0's bits so the inputs are the same
    fields1, apex = comm.bcast((fields1, ax.apex) if comm.rank == 0 else None, root=0)

    def run(V, ffun, idx):
        fs = []
        for j in range(fields1.shape[1]):
            f = dolfinx.fem.Function(V)
            f.x.array[:] = fields1[idx, j]
            fs.append(f)
        info: dict = {}
        base = boundary_dofs(V, ffun, [b.base])
        ab = apicobasal_on(V, *fs, base, apex, petsc_options=DIRECT, info=info)
        return ab, info

    x1 = dof_coordinates(V1)
    ab1, info1 = run(V1, ffun1, np.arange(len(x1)))

    mesh, ffun, _ = biv_fine
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    d, idx = cKDTree(x1).query(dof_coordinates(V))
    assert comm.allreduce(float(d.max(initial=0.0)), op=MPI.MAX) == 0.0
    ab, info = run(V, ffun, idx)

    n = V.dofmap.index_map.size_local
    diff = comm.allreduce(float(np.abs(ab.x.array[:n] - ab1.x.array[idx[:n]]).max(initial=0.0)),
                          op=MPI.MAX)  # fmt: skip
    assert info["num_curves"] == info1["num_curves"]
    assert info["lambda0"] == info1["lambda0"], (info["lambda0"], info1["lambda0"])
    assert diff < 1e-13, diff


def _check_sanity(V, ffun, b, ax, ab, spearman, base_min=0.98):
    """Finite, in [0, 1], about 0 at the apex (and >= ``base_min`` on BASE unless None), monotone
    along the long axis."""
    from scipy.stats import spearmanr

    mesh = V.mesh
    assert np.all(np.isfinite(ab.x.array))
    assert ab.x.array.min() >= 0.0 and ab.x.array.max() <= 1.0
    x, (v,) = _gathered(V, ab)
    assert v[np.argmin(np.linalg.norm(x - ax.apex, axis=1))] <= 0.02
    if base_min is not None:
        base = boundary_dofs(V, ffun, [b.base])
        lo = mesh.comm.allreduce(float(ab.x.array[base].min(initial=1.0)), op=MPI.MIN)
        assert lo >= base_min
    rho = spearmanr(v, -(x @ ax.long_axis)).statistic
    assert rho > spearman, rho


# --- the authors' flat-base examples (cobiveco-matlab/examples) ---------------------------------


def _cobiveco_matlab_dir():
    d = os.environ.get("COBIVECO_MATLAB_DIR")
    if not d:
        pytest.skip("set COBIVECO_MATLAB_DIR to a Cobiveco v1.1.1 checkout to run this test")
    if not os.path.isdir(os.path.join(d, "examples")):
        pytest.skip(f"Cobiveco MATLAB examples not found ({d}); set COBIVECO_MATLAB_DIR")
    return os.path.join(d, "examples")


def _geo1_folder(src, out):
    """geo1 labels the boundary vertices by a point class in heart.vtp (1 base, 2 epi, 3 LV, 4 RV;
    ``prepareMesh0`` maps them to the volume by nearest point): write one surface file per class
    with the matching boundary points of heart.vtu, next to a copy of heart.vtu."""
    import shutil

    import pyvista as pv
    from scipy.spatial import cKDTree

    vol = pv.read(os.path.join(src, "heart.vtu"))
    bnd = np.asarray(vol.extract_surface(algorithm=None).points)
    sur = pv.read(os.path.join(src, "heart.vtp"))
    pts = bnd[cKDTree(bnd).query(np.asarray(sur.points))[1]]
    tris = np.asarray(sur.regular_faces)
    cls = np.asarray(sur.point_data["class"])
    for k, name in {1: "base", 2: "epi", 3: "endo_lv", 4: "endo_rv"}.items():
        keep = np.all(cls[tris] == k, axis=1)
        used = np.unique(tris[keep])
        extra = np.setdiff1d(np.flatnonzero(cls == k), used)
        remap = -np.ones(len(pts), dtype=int)
        remap[used] = np.arange(len(used))
        faces = np.hstack([np.full((keep.sum(), 1), 3), remap[tris[keep]]]).ravel()
        pv.PolyData(np.vstack([pts[used], pts[extra]]), faces).save(
            os.path.join(out, f"heart_{name}.ply")
        )
    shutil.copy(os.path.join(src, "heart.vtu"), os.path.join(out, "heart.vtu"))


@pytest.mark.slow
@pytest.mark.parametrize("geo", ["geo1", "geo2"])
def test_ab_cobiveco_examples(geo, tmp_path_factory):
    from cardiac_coordinates import inputs

    comm = MPI.COMM_WORLD
    folder = os.path.join(_cobiveco_matlab_dir(), geo)
    if geo == "geo1":
        out = comm.bcast(str(tmp_path_factory.mktemp("geo1")) if comm.rank == 0 else None, root=0)
        if comm.rank == 0:
            _geo1_folder(folder, out)
        comm.barrier()
        folder = out
    mesh, ffun, markers = inputs.from_cobiveco_folder(folder, comm, case="heart")
    assert set(markers) == {"LV_ENDO", "RV_ENDO", "EPI", "BASE"}
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = boundaries_from_markers(markers)
    s = transventricular(V, ffun, b)
    t = transmural(V, ffun, b, s, "cobiveco")
    ax = heart_axes(V, ffun, b, s, "cobiveco")
    r = rotational(V, ffun, b, s, t, ax)
    for f in (s.tv, t.tm, r.rt, r.rt_sin, r.rt_cos, r.ab_laplace):
        assert np.all(np.isfinite(f.x.array))
    info: dict = {}
    tic = time.perf_counter()
    ab = apicobasal(V, ffun, b, t, r, ax, info=info)
    elapsed = time.perf_counter() - tic
    _check_sanity(V, ffun, b, ax, ab, spearman=0.95)
    lams = " ".join(f"{lam:.4g}:{m:.5f}" for lam, m in info["history"])
    if comm.rank == 0:
        print(
            f"\nAB {geo} nv={V.dofmap.index_map.size_global} t={elapsed:.1f}s "
            f"curves={info['num_curves']} lambda0={info['lambda0']:.4g} "
            f"misfit={info['misfit']:.6f} target={info['target']} | lambda:misfit {lams}"
        )
    # the secant search on lambda converges to the code's misfit target
    assert info["converged"]
    assert abs(info["misfit"] - info["target"]) < info["tol"]


# --- reference cases (CobivecoX data, run as Cobiveco: they have BASE) --------------------------


@pytest.fixture(scope="module")
def _reference_root(reference_zip, tmp_path_factory):
    comm = MPI.COMM_WORLD
    root = comm.bcast(str(tmp_path_factory.mktemp("ab")) if comm.rank == 0 else None, root=0)
    return reference_zip, root


@pytest.mark.slow
@pytest.mark.parametrize("case", COBIVECOX_CASES)
def test_ab_reference_cases(_reference_root, case):
    from scipy.spatial import cKDTree

    from cardiac_coordinates import datasets, inputs
    from cardiac_coordinates.compare import error_stats, reference_values
    from cardiac_coordinates.parallel import mean_edge_length

    comm = MPI.COMM_WORLD
    zip_path, root = _reference_root
    if comm.rank == 0:
        datasets.extract_case(zip_path, case, root)
    comm.barrier()
    case_dir = os.path.join(root, case)
    mesh, ffun, markers = inputs.from_cobiveco_folder(case_dir, comm, case=case)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = boundaries_from_markers(markers)
    s = transventricular(V, ffun, b)
    t = transmural(V, ffun, b, s, "cobiveco")
    ax = heart_axes(V, ffun, b, s, "cobiveco")
    r = rotational(V, ffun, b, s, t, ax)
    comm.barrier()
    tic = time.perf_counter()
    info: dict = {}
    ab = apicobasal(V, ffun, b, t, r, ax, info=info)
    elapsed = comm.allreduce(time.perf_counter() - tic, op=MPI.MAX)
    h = mean_edge_length(mesh)
    # sanity only (controller ruling): these are curved ToF meshes with a valved base, so ab is
    # only loosely monotone along a straight long axis (Spearman > 0.8, not 0.95 as on geo1/geo2),
    # and the BASE value is not checked, as lambda falls back to its initial value on these meshes
    # (see docs/differences.md). The real ab gate is the CobivecoX comparison (Task 12).
    _check_sanity(V, ffun, b, ax, ab, spearman=0.8, base_min=None)

    # information only: the reference is CobivecoX (ab measured to the valves and bridges), so
    # it is not comparable with the flat-base Cobiveco ab; the real comparison is in Task 12
    n = V.dofmap.index_map.size_local
    xl = V.tabulate_dof_coordinates()[:n]
    x = gather(comm, xl)
    v = gather(comm, ab.x.array[:n])
    internal = np.union1d(np.union1d(r.ridge_ant_dofs, r.ridge_post_dofs), s.septal_dofs)
    internal_x = gather(comm, xl[internal[internal < n]])
    if comm.rank != 0:
        return
    ref = reference_values(x, os.path.join(case_dir, "result.vtu"), ["ab"])
    vent = ref["ab"] <= 1.0
    distance = cKDTree(internal_x).query(x)[0]
    st = error_stats(v[vent], ref["ab"][vent], distance=distance[vent], h=h)
    line = " ".join(
        f"{k}:{w['median']:.4f}/{w['p95']:.4f}" if w["n"] else f"{k}:-"
        for k, w in st["bands"].items()
    )
    a = st["all"]
    print(
        f"\nAB {case} nv={len(x)} t={elapsed:.1f}s curves={info['num_curves']} "
        f"misfit={info['misfit']:.4f} converged={info['converged']} n={a['n']} "
        f"median={a['median']:.4f} p95={a['p95']:.4f} p99={a['p99']:.4f} max={a['max']:.4f} "
        f"| bands median/p95 {line}"
    )


# --- pure helpers ---------------------------------------------------------------------------------


def test_contour_values():
    from cardiac_coordinates.apicobasal import rt_cos_values, rt_sin_values, tm_values

    assert np.allclose(tm_values(), np.arange(1, 20, 2) / 20)
    s = rt_sin_values()
    assert len(s) == 25 and np.isclose(s[0], -np.sqrt(0.5)) and np.isclose(s[-1], np.sqrt(0.5))
    assert np.array_equal(rt_cos_values(), s[1:-1])


def test_secant():
    from cardiac_coordinates.apicobasal import secant

    calls = []

    def f(x):
        calls.append(x)
        return x * x - 2.0

    x, flag, it = secant(f, 1.0, 2.0, 1e-12)
    assert flag == 0 and abs(x - np.sqrt(2.0)) < 1e-12 and it == len(calls) - 2
    # a starting value that already meets the tolerance is returned without iterating
    assert secant(f, np.sqrt(2.0), 3.0, 1e-6)[:2] == (np.sqrt(2.0), 0)
    # maxit reached
    assert secant(lambda x: np.exp(x) + 1.0, 0.0, 1.0, 1e-12, maxit=3)[1] == 1


def test_spline_error_matches_scipy():
    from scipy.interpolate import make_smoothing_spline

    from cardiac_coordinates.apicobasal import spline_error

    rng = np.random.default_rng(1)
    x = np.sort(rng.random(60))
    x = (x - x[0]) / (x[-1] - x[0])
    y = rng.random((60, 3))
    w = np.ones(60)
    w[0] = 100.0
    for lam in (1e-9, 1e-5, 1e-2):
        s = make_smoothing_spline(x, y, w=w, lam=lam)
        e = float(np.sum(w[:, None] * (y - s(x)) ** 2))
        assert np.isclose(spline_error(x, y, w, lam), e, rtol=1e-8)


def test_smooth_curve():
    from cardiac_coordinates.apicobasal import NUM_CL_POINTS, smooth_curve

    # a noisy quarter circle of radius 10 from the apex (0, 0, 0)
    rng = np.random.default_rng(2)
    t = np.linspace(0.01, np.pi / 2, 200)
    pts = np.column_stack([10 * np.sin(t), 10 - 10 * np.cos(t), np.zeros_like(t)])
    pts += 0.01 * rng.standard_normal(pts.shape)
    for scale in (1.0, 1e-3):
        P, ab, length = smooth_curve(np.zeros(3), scale * pts, 0.1 * scale, 0.01 * scale)
        assert P.shape == (NUM_CL_POINTS, 3)
        assert ab[0] == 0.0 and ab[-1] == 1.0 and np.all(np.diff(ab) > 0)
        assert abs(length / scale - 5 * np.pi) < 0.05
        assert np.linalg.norm(P[0]) < 0.05 * scale
        if scale == 1.0:
            ref = (P, ab)
        else:
            assert np.allclose(P / scale, ref[0], atol=1e-8) and np.allclose(ab, ref[1], atol=1e-10)


def test_runs():
    from cardiac_coordinates.apicobasal import _runs

    keep = np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=bool)
    assert [r.tolist() for r in _runs(keep, False)] == [[0, 1], [3, 4, 5]]
    assert [r.tolist() for r in _runs(keep, True)] == [[3, 4, 5], [7, 0, 1]]
    assert [r.tolist() for r in _runs(np.ones(3, dtype=bool), True)] == [[0, 1, 2]]


@requires_petsc
@pytest.mark.mpi
def test_extrapolation_retry(flat, monkeypatch, caplog):
    """With a failing default solver (one CG iteration) every default solve is retried directly,
    the ab extrapolation too (warm-started, GMRES + LU), and ab is unchanged. The retry is
    collective and logged once, on rank 0."""
    import logging

    import cardiac_coordinates.solvers as solvers

    mesh, ffun, V, b, s, t, ax, r, ab = flat
    failing = {"ksp_type": "cg", "pc_type": "jacobi", "ksp_max_it": 1,
               "ksp_error_if_not_converged": True}  # fmt: skip
    monkeypatch.setattr(solvers, "default_petsc_options", lambda: dict(failing))
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the documented lambda fallback on this mesh
            ab2 = apicobasal(V, ffun, b, t, r, ax)
    comm = mesh.comm
    logged = any("solve ab_extrapolation" in rec.getMessage() for rec in caplog.records)
    assert comm.bcast(logged, root=0)
    assert np.abs(ab2.x.array - ab.x.array).max() < 1e-6


@pytest.mark.mpi
def test_smooth_all_error_on_every_rank(monkeypatch):
    """A curve that cannot be smoothed raises the same ValueError on every rank, also on the ranks
    whose own curves were fine (they must not wait in the allgather)."""
    from cardiac_coordinates import apicobasal
    from cardiac_coordinates.apicobasal import Curves, _smooth_all, smooth_curve

    comm = MPI.COMM_WORLD
    t = np.linspace(0.0, 1.0, 20)
    line = np.column_stack([t, t**2, np.zeros_like(t)])
    n = 2 * comm.size + 1
    bad = n - 1  # smoothed by the last rank (round-robin), so rank 0 is fine on its own

    def fake(apex, points, h, misfit):
        if points[0, 2] == bad:
            raise ValueError("degenerate contour line (zero length)")
        return smooth_curve(apex, points, h, misfit)

    monkeypatch.setattr(apicobasal, "smooth_curve", fake)
    lines = [line + [0.0, 0.0, float(i)] for i in range(n)]
    curves = Curves(
        lines=lines,
        ab_laplace=[t] * n,
        apex=[ln[0] - [0.0, 0.1, 0.0] for ln in lines],
        apex_points=np.zeros((n, 3)),
    )
    with pytest.raises(ValueError, match=f"contour line {bad}: degenerate contour line"):
        _smooth_all(comm, curves, 0.01, 1e-3)


def test_extrapolation_preonly(flat):
    """User options with ``ksp_type: preonly`` (a direct solve) work in the warm-started ab
    extrapolation too: a preonly KSP gets no nonzero initial guess."""
    mesh, ffun, V, b, s, t, ax, r, ab = flat
    direct = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the documented lambda fallback on this mesh
        ab2 = apicobasal(V, ffun, b, t, r, ax, petsc_options=direct)
    assert np.all(np.isfinite(ab2.x.array))
    assert np.abs(ab2.x.array - ab.x.array).max() < 1e-6


def test_solve_3x3_regular_unchanged_and_degenerate_finite():
    """Regular systems: the same bits as np.linalg.solve; a zero-volume tetrahedron gives finite
    values instead of a LinAlgError (which on one rank would hang the others)."""
    from cardiac_coordinates.apicobasal import solve_3x3

    rng = np.random.default_rng(0)
    T = rng.normal(size=(5, 3, 3))
    b = rng.normal(size=(5, 3, 1))
    assert np.array_equal(solve_3x3(T, b), np.linalg.solve(T, b))
    T[2] = [[1.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.0]]  # flat
    out = solve_3x3(T, b)
    assert np.all(np.isfinite(out))
    keep = [0, 1, 3, 4]
    assert np.array_equal(out[keep], np.linalg.solve(T[keep], b[keep]))


@requires_petsc
def test_extrapolation_failure_releases_options(flat):
    """When the fallback solve fails too (caller's options that cannot converge), the error is a
    SolveError and the extrapolation's PETSc options are removed (they stayed before)."""
    from petsc4py import PETSc

    from cardiac_coordinates.solvers import SolveError

    mesh, ffun, V, b, s, t, ax, r, ab = flat
    failing = {"ksp_type": "cg", "pc_type": "none", "ksp_max_it": 1, "ksp_rtol": 1e-300,
               "ksp_atol": 0.0}  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(SolveError):
            apicobasal(V, ffun, b, t, r, ax, petsc_options=failing)
    left = [k for k in PETSc.Options().getAll() if k.startswith("cc_ab_extrap")]
    assert left == []
