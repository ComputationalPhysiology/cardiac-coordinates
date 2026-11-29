# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), solveTrajectDist.m,
# normalizedGradField.m, solveLaplace.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
# The PETSc defaults and the exact-Dirichlet step follow fenicsx-ldrb (MIT, same author).
"""Laplace, normalised-gradient and trajectory-distance solvers."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import ufl
from scipy.spatial import cKDTree

__all__ = ["default_petsc_options", "laplace", "normalized_gradient", "trajectory_distance"]

_counter = itertools.count()


def default_petsc_options() -> dict[str, Any]:
    """PETSc options used for all solves (as fenicsx-ldrb 0.5.0)."""
    return {
        "ksp_type": "cg",
        "pc_type": "gamg",
        "ksp_rtol": 1e-10,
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

    A cell whose gradient is shorter than ``tol`` times the median gradient length (over all ranks)
    takes the vector of the nearest valid cell by centroid (local and ghost cells), else zero.
    """
    mesh = u.function_space.mesh
    gdim = mesh.geometry.dim
    Q = dolfinx.fem.functionspace(mesh, ("DG", 0, (gdim,)))
    G = dolfinx.fem.Function(Q)
    G.interpolate(dolfinx.fem.Expression(ufl.grad(u), Q.element.interpolation_points))
    t = G.x.array.reshape(-1, gdim).copy()
    length = np.linalg.norm(t, axis=1)

    n_owned = mesh.topology.index_map(mesh.topology.dim).size_local
    all_len = np.concatenate(mesh.comm.allgather(length[:n_owned]))
    thresh = tol * float(np.median(all_len)) if all_len.size else 0.0
    below = length <= thresh
    safe = np.where(below, 1.0, length)
    t /= safe[:, None]

    if below.any():
        t[below] = 0.0
        if (~below).any():
            ncell = length.size
            mid = dolfinx.mesh.compute_midpoints(
                mesh, mesh.topology.dim, np.arange(ncell, dtype=np.int32)
            )
            valid = np.flatnonzero(~below)
            _, idx = cKDTree(mid[valid]).query(mid[below])
            t[below] = t[valid[idx]]

    out = dolfinx.fem.Function(Q)
    out.x.array[:] = t.ravel()
    out.x.scatter_forward()
    return out


def trajectory_distance(
    V: dolfinx.fem.FunctionSpace,
    T: dolfinx.fem.Function,
    zero_dofs: np.ndarray,
    petsc_options: dict | None = None,
    name: str = "trajectory",
) -> dolfinx.fem.Function:
    """Distance ``d`` along ``T``: minimise ``sum_cells (T . grad d - 1)^2``.

    ``d = 0`` on ``zero_dofs``.

    The finite-element form weights each cell by 1/volume, which equals the MATLAB
    per-cell least-squares rows (``solveTrajectDist.m``).
    """
    mesh = V.mesh
    W = dolfinx.fem.functionspace(mesh, ("DG", 0))
    w = dolfinx.fem.Function(W)
    w.interpolate(dolfinx.fem.Expression(ufl.CellVolume(mesh), W.element.interpolation_points))
    w.x.array[:] = 1.0 / w.x.array
    w.x.scatter_forward()

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = w * ufl.dot(T, ufl.grad(u)) * ufl.dot(T, ufl.grad(v)) * ufl.dx
    L = w * ufl.dot(T, ufl.grad(v)) * ufl.dx
    bc = dolfinx.fem.dirichletbc(0.0, np.asarray(zero_dofs, dtype=np.int32), V)
    return _solve(a, L, V, [bc], petsc_options, name)
