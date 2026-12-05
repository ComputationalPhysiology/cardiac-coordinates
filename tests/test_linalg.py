"""The linear-algebra backends: PETSc, SuperLU_DIST and scipy give the same solutions."""

import os
import subprocess
import sys
import warnings

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl

from cardiac_coordinates import linalg
from cardiac_coordinates.apicobasal import _extrapolate_scipy, extrapolate
from cardiac_coordinates.parallel import dof_coordinates, gather, global_dofs
from cardiac_coordinates.solvers import SolveError, laplace

DIRECT_BACKENDS = ["scipy"] + (["superlu_dist"] if linalg._has_superlu_dist() else [])


def _box(n=6):
    mesh = dolfinx.mesh.create_box(
        MPI.COMM_WORLD, [[0, 0, 0], [2, 1, 1]], [2 * n, n, n], dolfinx.mesh.CellType.tetrahedron
    )
    return mesh, dolfinx.fem.functionspace(mesh, ("Lagrange", 1))


def _ends(V):
    x = dof_coordinates(V)
    return np.flatnonzero(np.isclose(x[:, 0], 0.0)), np.flatnonzero(np.isclose(x[:, 0], 2.0))


def _laplace_forms(V, left, right):
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    bcs = [
        dolfinx.fem.dirichletbc(0.0, left.astype(np.int32), V),
        dolfinx.fem.dirichletbc(1.0, right.astype(np.int32), V),
    ]
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    return a, dolfinx.fem.Constant(V.mesh, 0.0) * v * ufl.dx, bcs


def test_backend_is_known():
    assert linalg.BACKEND in linalg.BACKENDS
    assert linalg.HAS_PETSC == (linalg.BACKEND == "petsc")


@pytest.mark.mpi
@pytest.mark.parametrize("backend", DIRECT_BACKENDS)
def test_direct_solve_linear_solution(backend):
    """A Laplace problem whose solution, x/2, is in the P1 space: exact to round-off."""
    mesh, V = _box()
    left, right = _ends(V)
    a, L, bcs = _laplace_forms(V, left, right)
    u = linalg.direct_solve(a, L, V, bcs, backend=backend)
    x = dof_coordinates(V)
    assert np.abs(u.x.array - x[:, 0] / 2).max() < 1e-12


@pytest.mark.mpi
@pytest.mark.parametrize("backend", DIRECT_BACKENDS)
def test_direct_solve_matches_laplace(backend):
    """A non-trivial Laplace problem: a direct solve equals `solvers.laplace` (the backend in
    use, e.g. PETSc's CG + GAMG to 1e-10) to the iterative tolerance."""
    mesh, V = _box()
    x = dof_coordinates(V)
    left, right = _ends(V)
    corner = np.flatnonzero((x[:, 0] > 1.5) & (x[:, 1] < 0.3) & np.isclose(x[:, 2], 1.0))
    right = np.setdiff1d(right, corner)
    ref = laplace(V, [(left, 0.0), (right, 1.0), (corner, 0.25)])
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    bcs = [
        dolfinx.fem.dirichletbc(val, dofs.astype(np.int32), V)
        for dofs, val in [(left, 0.0), (right, 1.0), (corner, 0.25)]
    ]
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    got = linalg.direct_solve(
        a, dolfinx.fem.Constant(mesh, 0.0) * v * ufl.dx, V, bcs, backend=backend
    )
    assert np.abs(got.x.array - ref.x.array).max() < 1e-7


@pytest.mark.mpi
def test_direct_solve_singular_raises():
    """An exactly singular (zero) matrix: SolveError on every rank (not a crash or NaNs)."""
    mesh, V = _box(3)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = dolfinx.fem.Constant(mesh, 0.0) * u * v * ufl.dx
    with pytest.raises(SolveError):
        linalg.direct_solve(a, dolfinx.fem.Constant(mesh, 1.0) * v * ufl.dx, V, [], backend="scipy")


def test_direct_solve_rejects_unknown_backend():
    mesh, V = _box(2)
    left, right = _ends(V)
    with pytest.raises(ValueError, match="backend"):
        a, L, bcs = _laplace_forms(V, left, right)
        linalg.direct_solve(a, L, V, bcs, backend="mumps")


@pytest.mark.mpi
def test_gather_csr_is_the_global_matrix():
    """Gathered on rank 0, the matrix in global numbering: x' A x equals the assembled energy."""
    mesh, V = _box(3)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    A = dolfinx.fem.assemble_matrix(dolfinx.fem.form(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx))
    A.scatter_reverse()
    Ag = linalg.gather_csr(A)
    n = V.dofmap.index_map.size_local
    xg = gather(mesh.comm, dof_coordinates(V)[:n, 0])
    order = gather(mesh.comm, global_dofs(V)[:n])
    if mesh.comm.rank == 0:
        x = np.empty_like(xg)
        x[order] = xg
        # grad(x) = (1, 0, 0) on a 2 x 1 x 1 box: energy = volume = 2
        assert Ag.shape == (V.dofmap.index_map.size_global,) * 2
        assert abs(x @ (Ag @ x) - 2.0) < 1e-10
    else:
        assert Ag is None


@pytest.mark.mpi
def test_scatter_owned_inverts_gather_owned():
    comm = MPI.COMM_WORLD
    owned = np.arange(comm.rank + 2, dtype=float) + 10 * comm.rank
    back = linalg.scatter_owned(comm, linalg.gather_owned(comm, owned), owned.size)
    assert np.array_equal(back, owned)


@pytest.mark.mpi
def test_scipy_extrapolation_matches_extrapolate():
    """The scipy extrapolation (no PETSc) equals `extrapolate` with the backend in use: the same
    system and lambda search, to the iterative tolerance."""
    mesh, V = _box(5)
    rng = np.random.default_rng(1)
    points = rng.uniform([0.05, 0.05, 0.05], [1.95, 0.95, 0.95], size=(200, 3))
    values = points[:, 0] / 2
    lengths = np.full(8, 2.0)
    _, base = _ends(V)
    info_ref: dict = {}
    info: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the lambda search may fall back on this small case
        ref = extrapolate(V, points, values, lengths, base, info=info_ref)
        got = _extrapolate_scipy(V, points, values, lengths, base, 0.25, info)
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 1e-6
    assert info["lambda0"] == info_ref["lambda0"]
    assert len(info["history"]) == len(info_ref["history"])
    assert abs(info["lambda"] - info_ref["lambda"]) <= 1e-6 * abs(info_ref["lambda"])


def _import_with(env):
    return subprocess.run(
        [sys.executable, "-c", "from cardiac_coordinates import linalg; print(linalg.BACKEND)"],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )


def test_backend_environment_variable():
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("starts a serial subprocess")
    out = _import_with({"CARDIAC_COORDINATES_SOLVER": "scipy"})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "scipy"
    bad = _import_with({"CARDIAC_COORDINATES_SOLVER": "mumps"})
    assert bad.returncode != 0 and "CARDIAC_COORDINATES_SOLVER" in bad.stderr


def test_petsc_options_ignored_warns(monkeypatch):
    """Without PETSc, caller options are ignored with one warning per process."""
    monkeypatch.setattr(linalg, "HAS_PETSC", False)
    monkeypatch.setattr(linalg, "_warned", False)
    with pytest.warns(UserWarning, match="PETSc options are ignored"):
        linalg.ignore_petsc_options({"ksp_type": "cg"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        linalg.ignore_petsc_options({"ksp_type": "cg"})  # once only
        linalg.ignore_petsc_options(None)
