# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), solveTrajectDist.m,
# normalizedGradField.m, solveLaplace.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
# The PETSc defaults and the exact-Dirichlet step follow fenicsx-ldrb (MIT, same author).
"""Laplace, normalised-gradient and trajectory-distance solvers.

Two sets of PETSc defaults: `default_petsc_options` (CG + GAMG, as fenicsx-ldrb) for the Laplace
problems and the apicobasal extrapolation, and `default_trajectory_petsc_options` (a direct solve,
MUMPS LU) for the trajectory distances. The trajectory least-squares systems are nearly singular
at outflow vertices on staircase boundaries (the cut faces of the CobivecoX ventricles): with
CG + GAMG the solve broke down on the CobivecoX reference case CHD0033401 (indefinite
preconditioner, also with regularisation up to 1e-4), and where it converged the result depended
on the partition by up to 1e-2 in ``rt`` (CHD0017001, 1 vs 2 and 4 ranks); with MUMPS the same
comparison agrees to round-off (1e-9).

Retry: when the caller passes no options and a default CG + GAMG solve fails (a PETSc error or a
diverged solve), the same system is solved once more with a direct solve (`retry_petsc_options`)
and the retry is logged once, on rank 0 (logger ``cardiac_coordinates``, WARNING). On the
CobivecoX reference case CHD0033401 run serially, CG + GAMG stopped on the ventricles' ridge
Laplace problem (an SPD system) after 8 iterations at a relative residual of 3e-4 ("indefinite
preconditioner"). The decision to retry is taken on all ranks together. Options passed by the
caller are never retried.

Without petsc4py (DOLFINx on Windows) every solve is a direct solve with SuperLU_DIST (or scipy),
see `cardiac_coordinates.linalg`; PETSc options are then ignored and nothing is retried.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from mpi4py import MPI

import dolfinx
import fenicsx_compat
import numpy as np
import ufl
from scipy.spatial import cKDTree

from . import linalg
from .linalg import SolveError

if linalg.HAS_PETSC:
    from petsc4py import PETSc

    import dolfinx.fem.petsc

    #: the errors a failed PETSc solve raises
    _SOLVE_ERRORS: tuple[type[Exception], ...] = (PETSc.Error, RuntimeError)
else:
    _SOLVE_ERRORS = (RuntimeError,)

__all__ = [
    "SolveError",
    "default_petsc_options",
    "default_trajectory_petsc_options",
    "laplace",
    "normalized_gradient",
    "retry_petsc_options",
    "solve_with_retry",
    "trajectory_distance",
]

logger = logging.getLogger("cardiac_coordinates")
_T = TypeVar("_T")
#: `normalized_gradient`: valid cells searched per query for equally near ones
_TIE_CANDIDATES = 8

_counter = itertools.count()


def default_petsc_options() -> dict[str, Any]:
    """PETSc options used for all solves (as fenicsx-ldrb 0.5.0)."""
    return {
        "ksp_type": "cg",
        "pc_type": "gamg",
        "ksp_rtol": 1e-10,
        "ksp_error_if_not_converged": True,
    }


def retry_petsc_options(nonzero_initial_guess: bool = False) -> dict[str, Any]:
    """A direct solve (MUMPS LU). With a nonzero initial guess (a warm-started solve) as GMRES
    preconditioned by LU, which converges in one iteration (``preonly`` refuses a guess)."""
    opts: dict[str, Any] = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_error_if_not_converged": True,
    }
    if nonzero_initial_guess:
        opts.update(ksp_type="gmres", ksp_rtol=1e-12)
    return opts


def default_trajectory_petsc_options() -> dict[str, Any]:
    """PETSc options for the trajectory-distance solves: a direct solve (MUMPS LU), see the
    module docstring."""
    return retry_petsc_options()


def solve_with_retry(
    comm: MPI.Comm,
    run: Callable[[dict[str, Any]], _T],
    petsc_options: dict | None,
    name: str,
    nonzero_initial_guess: bool = False,
) -> _T:
    """``run(options)`` with the caller's ``petsc_options``, or, when they are None, with
    `default_petsc_options` and on failure (any rank) once more with `retry_petsc_options`.

    ``run`` must be collective and restartable (set up its own solver from the options). A failure
    is a `petsc4py.PETSc.Error` or a `RuntimeError` from ``run``; the decision to retry is reduced
    over ``comm`` so every rank retries together. Caller options are never retried.

    Without PETSc, ``run`` gets the caller's options (which it should ignore) or the defaults,
    and is not retried (its solve is direct).
    """
    if not linalg.HAS_PETSC:
        linalg.ignore_petsc_options(petsc_options)
        return run(default_petsc_options() if petsc_options is None else dict(petsc_options))
    if petsc_options is not None:
        return run(dict(petsc_options))
    error: Exception | None = None
    out: Any = None
    try:
        out = run(default_petsc_options())
    except _SOLVE_ERRORS as err:
        error = err
    if not comm.allreduce(error is not None, op=MPI.LOR):
        return out
    # the reason from the lowest failing rank, logged once (rank 0); never raises here, so no
    # rank can be left behind in the collective retry
    reason = None if error is None else (str(error).strip().splitlines() or [repr(error)])[-1]
    reasons = comm.gather(reason, root=0)
    if comm.rank == 0:
        failed = [r for r in (reasons or []) if r is not None]
        logger.warning(
            "solve %s: the default solver (CG + GAMG) failed (%s); retrying with a direct solve "
            "(MUMPS LU)",
            name,
            failed[0] if failed else "unknown",
        )
    return run(retry_petsc_options(nonzero_initial_guess))


def _solve(a, L, V, bcs, petsc_options, name) -> dolfinx.fem.Function:
    """Linear solve; with ``petsc_options`` None the defaults with one direct retry
    (`solve_with_retry`). Without PETSc a direct solve (`linalg.direct_solve`)."""
    if not linalg.HAS_PETSC:
        u = linalg.direct_solve(a, L, V, bcs, name)
        for bc in bcs:
            bc.set(u.x.array)
        u.x.scatter_forward()
        return u

    def run(opts: dict[str, Any]) -> dolfinx.fem.Function:
        prefix = f"cc_{name}_{next(_counter)}_"  # the same on every rank
        problem = dolfinx.fem.petsc.LinearProblem(
            a, L, bcs=bcs, petsc_options=opts, petsc_options_prefix=prefix
        )
        u = problem.solve()
        assert isinstance(u, dolfinx.fem.Function)
        # PETSc raises for ksp_error_if_not_converged only once per process (after a first error
        # it returns silently), so the reason is checked here
        reason: Any = problem.solver.getConvergedReason()
        if reason < 0:
            raise SolveError(f"solve {name} did not converge (KSP reason {reason})")
        return u

    u = solve_with_retry(V.mesh.comm, run, petsc_options, name)
    # exact Dirichlet values (the solver only reaches them to its tolerance)
    for bc in bcs:
        bc.set(u.x.array)
    u.x.scatter_forward()
    return u


def laplace(
    V: dolfinx.fem.FunctionSpace,
    conditions: Sequence[tuple[np.ndarray, float]],
    petsc_options: dict | None = None,
    name: str = "laplace",
) -> dolfinx.fem.Function:
    """Solve ``-div grad u = 0``: Dirichlet ``(dofs, value)`` pairs, zero Neumann elsewhere."""
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    bcs = [
        dolfinx.fem.dirichletbc(float(value), np.asarray(dofs, dtype=np.int32), V)
        for dofs, value in conditions
    ]
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = dolfinx.fem.Constant(V.mesh, 0.0) * v * ufl.dx
    linalg.ignore_petsc_options(petsc_options)
    return _solve(a, L, V, bcs, petsc_options, name)


def normalized_gradient(
    u: dolfinx.fem.Function,
    tol: float = 1e-8,
    cell_sign: np.ndarray | None = None,
    invalid: np.ndarray | None = None,
) -> dolfinx.fem.Function:
    """Unit-length gradient of ``u`` as a DG0 vector field.

    ``cell_sign``: optional factor per local cell (owned and ghost, in cell order), applied to
    the gradient before the length check and the fill below (e.g. -1 in the RV to flip ``tm``
    there cell by cell).

    A cell whose gradient is not longer than ``tol`` times the median gradient length (over all
    ranks), or that is ``invalid`` (optional bool per local cell, owned and ghost, in cell
    order), takes the vector of the geometrically nearest valid cell by centroid, else zero. The
    search is over the valid owned cells of all ranks (ties: the lexicographically smallest
    centroid, from the exact geometry), so the result does not depend on the partition or on the
    cell numbering.
    """
    mesh = u.function_space.mesh
    comm = mesh.comm
    tdim, gdim = mesh.topology.dim, mesh.geometry.dim
    cell_map = mesh.topology.index_map(tdim)
    n_owned = cell_map.size_local
    Q = dolfinx.fem.functionspace(mesh, ("DG", 0, (gdim,)))
    G = dolfinx.fem.Function(Q)
    G.interpolate(dolfinx.fem.Expression(ufl.grad(u), Q.element.interpolation_points))

    # work in cell order; the DG0 dof of a cell is not assumed to equal the cell index
    cell_dof = Q.dofmap.list[:, 0]
    t = G.x.array.reshape(-1, gdim)[cell_dof].copy()
    if cell_sign is not None:
        cell_sign = np.asarray(cell_sign, dtype=float)
        if cell_sign.shape != (t.shape[0],):
            raise ValueError(f"cell_sign has shape {cell_sign.shape}, expected ({t.shape[0]},)")
        t *= cell_sign[:, None]
    length = np.linalg.norm(t, axis=1)

    all_len = np.concatenate(comm.allgather(length[:n_owned]))
    thresh = tol * float(np.median(all_len)) if all_len.size else 0.0
    below = length <= thresh
    if invalid is not None:
        invalid = np.asarray(invalid, dtype=bool)
        if invalid.shape != (t.shape[0],):
            raise ValueError(f"invalid has shape {invalid.shape}, expected ({t.shape[0]},)")
        below = below | invalid
    t /= np.where(below, 1.0, length)[:, None]
    t[below] = 0.0

    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(n_owned, dtype=np.int32))
    below_owned = np.flatnonzero(below[:n_owned])
    queries = np.concatenate(comm.allgather(mid[below_owned]))
    if queries.shape[0]:
        valid = np.flatnonzero(~below[:n_owned])
        nq = queries.shape[0]
        dist = np.full(nq, np.inf)
        cen = np.full((nq, 3), np.inf)
        vec = np.zeros((nq, gdim))
        if valid.size:
            # the k nearest, then among the equally near ones the smallest centroid
            k = min(_TIE_CANDIDATES, valid.size)
            d, idx = cKDTree(mid[valid]).query(queries, k=k)
            d, idx = d.reshape(nq, k), idx.reshape(nq, k)
            c = mid[valid[idx]]  # (nq, k, 3)
            masked = np.where((d == d[:, :1])[:, :, None], c, np.inf)
            j = np.array([np.lexsort(masked[q].T[::-1])[0] for q in range(nq)], dtype=np.int64)
            dist = d[np.arange(nq), j]
            cen = c[np.arange(nq), j]
            vec = t[valid[idx[np.arange(nq), j]]]
        d_all = np.stack(comm.allgather(dist))
        c_all = np.stack(comm.allgather(cen))  # (ranks, nq, 3)
        v_all = np.stack(comm.allgather(vec))
        best = np.array(
            [
                np.lexsort((c_all[:, q, 2], c_all[:, q, 1], c_all[:, q, 0], d_all[:, q]))[0]
                for q in range(nq)
            ]
        )
        win = np.where(
            np.isfinite(d_all[best, np.arange(nq)])[:, None], v_all[best, np.arange(nq)], 0.0
        )
        offset = sum(len(a) for a in comm.allgather(mid[below_owned])[: comm.rank])
        t[below_owned] = win[offset : offset + below_owned.size]

    out = dolfinx.fem.Function(Q)
    out.x.array.reshape(-1, gdim)[cell_dof] = t
    out.x.scatter_forward()
    return out


def _trajectory_forms(
    V: dolfinx.fem.FunctionSpace, T: dolfinx.fem.Function, regularization: float = 0.0
):
    """Bilinear and linear forms of the trajectory least squares (weight 1/cell volume, the
    integrated volume on a curved mesh), plus ``regularization`` times the same-weighted
    Laplacian."""
    mesh = V.mesh
    W = dolfinx.fem.functionspace(mesh, ("DG", 0))
    w = dolfinx.fem.Function(W)
    if (
        fenicsx_compat.cmap(mesh).degree == 1
        and mesh.topology.cell_type == dolfinx.mesh.CellType.tetrahedron
    ):
        w.interpolate(dolfinx.fem.Expression(ufl.CellVolume(mesh), W.element.interpolation_points))
    else:
        # curved cells: ufl.CellVolume is the affine (vertex) volume, with a warning; hexahedra:
        # UFL has no CellVolume for non-affine cells; integrate
        vol = dolfinx.fem.assemble_vector(dolfinx.fem.form(ufl.TestFunction(W) * ufl.dx))
        w.x.array[:] = vol.array
        w.x.scatter_forward()  # ghost cells are not integrated locally
    w.x.array[:] = 1.0 / w.x.array
    w.x.scatter_forward()
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = w * ufl.dot(T, ufl.grad(u)) * ufl.dot(T, ufl.grad(v)) * ufl.dx
    if regularization:
        a += float(regularization) * w * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = w * ufl.dot(T, ufl.grad(v)) * ufl.dx
    return a, L


def trajectory_distance(
    V: dolfinx.fem.FunctionSpace,
    T: dolfinx.fem.Function,
    zero_dofs: np.ndarray,
    petsc_options: dict | None = None,
    name: str = "trajectory",
    regularization: float = 0.0,
) -> dolfinx.fem.Function:
    """Distance ``d`` along ``T``: minimise ``sum_cells (T . grad d - 1)^2``.

    ``d = 0`` on ``zero_dofs``. ``petsc_options`` defaults to `default_trajectory_petsc_options`
    (a direct solve).

    The finite-element form weights each cell by 1/volume, which equals the MATLAB
    per-cell least-squares rows (``solveTrajectDist.m``).

    ``regularization`` (eps, default 0) adds ``eps * sum_cells |grad d|^2`` (same weights, so
    scale-free). The least-squares system is singular when a group of vertices where trajectories
    leave the domain is touched by fewer cells than it has vertices (MATLAB's minres tolerates
    this; CG with GAMG stops with an indefinite-matrix error). A small eps gives such vertices
    the smooth continuation of their neighbours and changes the determined values by O(eps).
    """
    a, L = _trajectory_forms(V, T, regularization)
    bc = dolfinx.fem.dirichletbc(0.0, np.asarray(zero_dofs, dtype=np.int32), V)
    linalg.ignore_petsc_options(petsc_options)
    opts = default_trajectory_petsc_options() if petsc_options is None else petsc_options
    return _solve(a, L, V, [bc], opts, name)
