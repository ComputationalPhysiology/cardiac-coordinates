from mpi4py import MPI

import dolfinx
import numpy as np

from cardiac_coordinates.solvers import (
    default_petsc_options,
    laplace,
    normalized_gradient,
    trajectory_distance,
)

DIRECT = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "mat_mumps_icntl_24": 1,
}


def _box(lx=1.0, n=4):
    mesh = dolfinx.mesh.create_box(
        MPI.COMM_WORLD,
        [[0, 0, 0], [lx, 1, 1]],
        [n * int(lx), n, n],
        dolfinx.mesh.CellType.tetrahedron,
    )
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    x = V.tabulate_dof_coordinates()
    return mesh, V, x


def _dofs(V, x, axis, value):
    n = V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts
    return np.flatnonzero(np.isclose(x[:n, axis], value)).astype(np.int32)


def _const_field(V, vec):
    Q = dolfinx.fem.functionspace(V.mesh, ("DG", 0, (3,)))
    T = dolfinx.fem.Function(Q)
    T.x.array[:] = np.tile(vec, T.x.array.size // 3)
    return T


def test_default_options():
    o = default_petsc_options()
    assert o["ksp_type"] == "cg" and o["pc_type"] == "gamg"
    assert o["ksp_rtol"] == 1e-10 and o["ksp_error_if_not_converged"] is True


def test_laplace_slab():
    _, V, x = _box()
    u = laplace(V, [(_dofs(V, x, 0, 0.0), 0.0), (_dofs(V, x, 0, 1.0), 1.0)])
    n = V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts
    assert np.abs(u.x.array[:n] - x[:n, 0]).max() < 1e-8


def test_exact_dirichlet():
    _, V, x = _box()
    d0, d1 = _dofs(V, x, 0, 0.0), _dofs(V, x, 0, 1.0)
    u = laplace(V, [(d0, 0.1), (d1, 0.7)])
    assert np.all(u.x.array[d0] == 0.1)
    assert np.all(u.x.array[d1] == 0.7)


def test_trajectory_distance_slab():
    _, V, x = _box(2.0)
    n = V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts
    d = trajectory_distance(V, _const_field(V, [1.0, 0, 0]), _dofs(V, x, 0, 0.0))
    assert np.abs(d.x.array[:n] - x[:n, 0]).max() < 1e-8
    d = trajectory_distance(V, _const_field(V, [-1.0, 0, 0]), _dofs(V, x, 0, 2.0))
    assert np.abs(d.x.array[:n] - (2 - x[:n, 0])).max() < 1e-8


def test_trajectory_matches_direct():
    _, V, x = _box(2.0)
    T = _const_field(V, [1.0, 0, 0])
    z = _dofs(V, x, 0, 0.0)
    a = trajectory_distance(V, T, z)
    b = trajectory_distance(V, T, z, petsc_options=DIRECT)
    assert np.abs(a.x.array - b.x.array).max() < 1e-7


def test_normalized_gradient_zero_cells():
    mesh, V, x = _box(n=6)
    u = dolfinx.fem.Function(V)
    u.x.array[:] = np.where(x[: u.x.array.size, 0] > 0.5, x[: u.x.array.size, 0], 0.5)
    T = normalized_gradient(u)
    t = T.x.array.reshape(-1, 3)
    assert np.all(np.isfinite(t))
    ln = np.linalg.norm(t, axis=1)
    assert np.all(np.isclose(ln, 1.0) | (ln == 0.0))
    assert np.isclose(ln, 1.0).any()
    # flat cells copy their nearest valid neighbour, so no zero vectors remain
    assert np.all(np.isclose(ln, 1.0))
    assert u.function_space.mesh is mesh
