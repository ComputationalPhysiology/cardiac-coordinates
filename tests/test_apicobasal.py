import os
import time

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.apicobasal import apicobasal
from cardiac_coordinates.axes import heart_axes
from cardiac_coordinates.datasets import COBIVECOX_CASES
from cardiac_coordinates.markers import boundaries_from_markers
from cardiac_coordinates.parallel import gather
from cardiac_coordinates.rotational import rotational
from cardiac_coordinates.transmural import transmural
from cardiac_coordinates.transventricular import boundary_dofs, transventricular


def _run(mesh, ffun, markers, variant="cobiveco", petsc_options=None):
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = boundaries_from_markers(markers)
    s = transventricular(V, ffun, b, petsc_options)
    t = transmural(V, ffun, b, s, variant, petsc_options)
    ax = heart_axes(V, ffun, b, s, variant)
    r = rotational(V, ffun, b, s, t, ax, petsc_options)
    ab = apicobasal(V, ffun, b, t, r, ax, petsc_options=petsc_options)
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
    ab = apicobasal(V, ffun, b, t, r, ax)
    elapsed = comm.allreduce(time.perf_counter() - tic, op=MPI.MAX)
    h = mean_edge_length(mesh)

    assert np.all(np.isfinite(ab.x.array))
    assert ab.x.array.min() >= 0.0 and ab.x.array.max() <= 1.0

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
        f"\nAB {case} nv={len(x)} t={elapsed:.1f}s n={a['n']} median={a['median']:.4f} "
        f"p95={a['p95']:.4f} p99={a['p99']:.4f} max={a['max']:.4f} | bands median/p95 {line}"
    )
    assert a["median"] < 0.05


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
