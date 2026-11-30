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
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import ufl
from scipy.spatial import cKDTree

__all__ = [
    "default_petsc_options",
    "default_trajectory_petsc_options",
    "laplace",
    "normalized_gradient",
    "trajectory_distance",
]

_counter = itertools.count()


def default_petsc_options() -> dict[str, Any]:
    """PETSc options used for all solves (as fenicsx-ldrb 0.5.0)."""
    return {
        "ksp_type": "cg",
        "pc_type": "gamg",
        "ksp_rtol": 1e-10,
        "ksp_error_if_not_converged": True,
    }


def default_trajectory_petsc_options() -> dict[str, Any]:
    """PETSc options for the trajectory-distance solves: a direct solve (MUMPS LU), see the
    module docstring."""
    return {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_error_if_not_converged": True,
    }


def _solve(a, L, V, bcs, petsc_options, name) -> dolfinx.fem.Function:
    opts = default_petsc_options() if petsc_options is None else dict(petsc_options)
    prefix = f"cc_{name}_{next(_counter)}_"
    problem = dolfinx.fem.petsc.LinearProblem(
        a, L, bcs=bcs, petsc_options=opts, petsc_options_prefix=prefix
    )
    u = problem.solve()
    assert isinstance(u, dolfinx.fem.Function)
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
    return _solve(a, L, V, bcs, petsc_options, name)


def normalized_gradient(u: dolfinx.fem.Function, tol: float = 1e-8) -> dolfinx.fem.Function:
    """Unit-length gradient of ``u`` as a DG0 vector field.

    A cell whose gradient is not longer than ``tol`` times the median gradient length (over all
    ranks) takes the vector of the geometrically nearest valid cell by centroid, else zero. The
    search is over the valid owned cells of all ranks (ties: lowest global cell index), so the
    result does not depend on the partition.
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
    length = np.linalg.norm(t, axis=1)

    all_len = np.concatenate(comm.allgather(length[:n_owned]))
    thresh = tol * float(np.median(all_len)) if all_len.size else 0.0
    below = length <= thresh
    t /= np.where(below, 1.0, length)[:, None]
    t[below] = 0.0

    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(n_owned, dtype=np.int32))
    below_owned = np.flatnonzero(below[:n_owned])
    queries = np.concatenate(comm.allgather(mid[below_owned]))
    if queries.shape[0]:
        valid = np.flatnonzero(~below[:n_owned])
        nq = queries.shape[0]
        dist = np.full(nq, np.inf)
        gidx = np.full(nq, np.iinfo(np.int64).max, dtype=np.int64)
        vec = np.zeros((nq, gdim))
        if valid.size:
            dist, idx = cKDTree(mid[valid]).query(queries)
            gidx = valid[idx].astype(np.int64) + cell_map.local_range[0]
            vec = t[valid[idx]]
        d_all = np.stack(comm.allgather(dist))
        g_all = np.stack(comm.allgather(gidx))
        v_all = np.stack(comm.allgather(vec))
        best = np.array([np.lexsort((g_all[:, q], d_all[:, q]))[0] for q in range(nq)])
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
    """Bilinear and linear forms of the trajectory least squares (weight 1/cell volume), plus
    ``regularization`` times the same-weighted Laplacian."""
    mesh = V.mesh
    W = dolfinx.fem.functionspace(mesh, ("DG", 0))
    w = dolfinx.fem.Function(W)
    w.interpolate(dolfinx.fem.Expression(ufl.CellVolume(mesh), W.element.interpolation_points))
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
    opts = default_trajectory_petsc_options() if petsc_options is None else petsc_options
    return _solve(a, L, V, [bc], opts, name)
