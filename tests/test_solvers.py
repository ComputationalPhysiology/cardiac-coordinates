from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates import linalg
from cardiac_coordinates.solvers import (
    default_petsc_options,
    default_trajectory_petsc_options,
    laplace,
    normalized_gradient,
    trajectory_distance,
)

#: the retry of a failed default solve is PETSc's (without PETSc every solve is direct)
requires_petsc = pytest.mark.skipif(not linalg.HAS_PETSC, reason="tests the PETSc solver")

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


def test_default_trajectory_options():
    o = default_trajectory_petsc_options()
    assert o["ksp_type"] == "preonly" and o["pc_type"] == "lu"
    assert o["pc_factor_mat_solver_type"] == "mumps" and o["ksp_error_if_not_converged"] is True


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


def _warp(mesh, amp=0.03):
    x = mesh.geometry.x
    d = amp * np.sin(7 * x[:, 1] + 3 * x[:, 2] + 5 * x[:, 0])
    x[:, 0] += d
    x[:, 1] += amp * np.sin(4 * x[:, 0] + 2 * x[:, 2])
    x[:, 2] += amp * np.cos(3 * x[:, 0] + 6 * x[:, 1])


def _split_field(V):
    """P1 field: x on the left, flat in a middle band, y on the right (two valid directions)."""
    x = V.tabulate_dof_coordinates()
    u = dolfinx.fem.Function(V)
    n = u.x.array.size
    u.x.array[:] = np.where(x[:n, 0] < 0.3, x[:n, 0], np.where(x[:n, 0] > 0.7, x[:n, 1], 0.5))
    return u


def _warped_box(comm, n=8):
    mesh = dolfinx.mesh.create_box(
        comm, [[0, 0, 0], [1, 1, 1]], [n, n, n], dolfinx.mesh.CellType.tetrahedron
    )
    _warp(mesh)
    return mesh, dolfinx.fem.functionspace(mesh, ("Lagrange", 1))


def _cell_gradients(V):
    """Per-cell P1 gradient and centroid from vertex coordinates (serial, numpy)."""
    X = V.tabulate_dof_coordinates()
    ncell = V.mesh.topology.index_map(3).size_local
    return X, V.dofmap.list[:ncell]


def test_normalized_gradient_zero_cells():
    mesh, V = _warped_box(MPI.COMM_SELF)
    u = _split_field(V)
    T = normalized_gradient(u)
    X, cells = _cell_gradients(V)
    g = np.zeros((len(cells), 3))
    mid = np.zeros((len(cells), 3))
    for c, dofs in enumerate(cells):
        P = X[dofs]
        E = P[1:] - P[0]
        h = u.x.array[dofs]
        g[c] = np.linalg.solve(E, h[1:] - h[0])
        mid[c] = P.mean(axis=0)
    ln = np.linalg.norm(g, axis=1)
    below = ln <= 1e-8 * np.median(ln)
    assert below.any() and (~below).any()
    expected = g / np.where(below, 1.0, ln)[:, None]
    valid = np.flatnonzero(~below)
    for c in np.flatnonzero(below):
        expected[c] = expected[valid[np.argmin(np.linalg.norm(mid[valid] - mid[c], axis=1))]]
    # at least two different valid directions
    assert np.linalg.norm(expected[valid] - expected[valid[0]], axis=1).max() > 0.5
    Q = T.function_space
    got = T.x.array.reshape(-1, 3)[Q.dofmap.list[: len(cells), 0]]
    assert np.all(np.isfinite(got))
    assert np.abs(got - expected).max() < 1e-10
    ln_got = np.linalg.norm(got, axis=1)
    assert np.all(np.isclose(ln_got, 1.0))


@pytest.mark.mpi
def test_normalized_gradient_invalid_cells():
    """``invalid`` cells take the vector of the nearest valid cell, like cells without a
    gradient: the abLaplace gradient of a hexahedron with more than one face on the base is set
    by the one to three vertices just below 1, and its direction by solver noise."""
    mesh, V = _warped_box(MPI.COMM_SELF)
    x = V.tabulate_dof_coordinates()
    u = dolfinx.fem.Function(V)
    u.x.array[:] = x[:, 0] + 2 * x[:, 1] ** 2
    n = mesh.topology.index_map(3).size_local
    mid = dolfinx.mesh.compute_midpoints(mesh, 3, np.arange(n, dtype=np.int32))
    invalid = mid[:, 2] > 0.8
    T0 = normalized_gradient(u)
    T = normalized_gradient(u, invalid=invalid)
    Q = T.function_space
    v0 = T0.x.array.reshape(-1, 3)[Q.dofmap.list[:n, 0]]
    v = T.x.array.reshape(-1, 3)[Q.dofmap.list[:n, 0]]
    assert np.array_equal(v[~invalid], v0[~invalid])
    valid = np.flatnonzero(~invalid)
    for c in np.flatnonzero(invalid):
        d = np.linalg.norm(mid[valid] - mid[c], axis=1)
        near = valid[d == d.min()]
        assert any(np.array_equal(v[c], v0[k]) for k in near)


def test_base_heavy_cells():
    """Cells with more vertices on the base than a facet has: two or three faces of a hexahedron;
    all four vertices of a tetrahedron (whose gradient is zero anyway)."""
    from cardiac_coordinates.rotational import _base_heavy_cells

    for ct, nf in ((dolfinx.mesh.CellType.hexahedron, 4), (dolfinx.mesh.CellType.tetrahedron, 3)):
        mesh = dolfinx.mesh.create_box(MPI.COMM_SELF, [[0, 0, 0], [1, 1, 1]], [3, 3, 3], ct)
        V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
        x = V.tabulate_dof_coordinates()
        base = np.flatnonzero((x[:, 2] > 1 - 1e-9) | (x[:, 0] > 1 - 1e-9)).astype(np.int32)
        heavy = _base_heavy_cells(V, base)
        on = np.isin(V.dofmap.list, base).sum(axis=1)
        assert np.array_equal(heavy, on > nf)
        if ct == dolfinx.mesh.CellType.hexahedron:
            assert heavy.sum() == 3  # the cells along the edge x = z = 1


def test_normalized_gradient_partition_independent():
    mesh, V = _warped_box(MPI.COMM_WORLD)
    T = normalized_gradient(_split_field(V))
    n = mesh.topology.index_map(3).size_local
    mid = dolfinx.mesh.compute_midpoints(mesh, 3, np.arange(n, dtype=np.int32))
    vec = T.x.array.reshape(-1, 3)[T.function_space.dofmap.list[:n, 0]]
    rows = np.hstack([mid, vec])
    rows = np.vstack(MPI.COMM_WORLD.allgather(rows))

    mesh1, V1 = _warped_box(MPI.COMM_SELF)
    T1 = normalized_gradient(_split_field(V1))
    n1 = mesh1.topology.index_map(3).size_local
    mid1 = dolfinx.mesh.compute_midpoints(mesh1, 3, np.arange(n1, dtype=np.int32))
    vec1 = T1.x.array.reshape(-1, 3)[T1.function_space.dofmap.list[:n1, 0]]
    ref = np.hstack([mid1, vec1])
    key = lambda a: np.lexsort(np.round(a[:, :3], 9).T)  # noqa: E731
    assert rows.shape == ref.shape
    assert np.abs(rows[key(rows)] - ref[key(ref)]).max() < 1e-9


def test_trajectory_weight_is_unweighted_least_squares():
    from cardiac_coordinates.solvers import _trajectory_forms

    mesh, V = _warped_box(MPI.COMM_SELF, n=2)
    Q = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))
    T = dolfinx.fem.Function(Q)
    T.x.array[:] = np.random.default_rng(1).normal(size=T.x.array.size)
    a, L = _trajectory_forms(V, T)
    A = dolfinx.fem.assemble_matrix(dolfinx.fem.form(a)).to_dense()
    b = dolfinx.fem.assemble_vector(dolfinx.fem.form(L)).array
    X, cells = _cell_gradients(V)
    ncell = len(cells)
    S = np.zeros((ncell, X.shape[0]))
    vols = []
    for c, dofs in enumerate(cells):
        P = X[dofs]
        E = P[1:] - P[0]
        vols.append(abs(np.linalg.det(E)) / 6)
        grads = np.linalg.inv(E)  # columns: grad of phi_1..3
        g = np.column_stack([-grads.sum(axis=1), grads])
        tc = T.x.array.reshape(-1, 3)[Q.dofmap.list[c, 0]]
        S[c, dofs] = tc @ g
    assert max(vols) / min(vols) > 1.2
    assert np.abs(A - S.T @ S).max() < 1e-10 * np.abs(A).max()
    assert np.abs(b - S.T @ np.ones(ncell)).max() < 1e-10 * np.abs(b).max()


def test_trajectory_regularization():
    _, V, x = _box(2.0)
    n = V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts
    T = _const_field(V, [1.0, 0, 0])
    # well posed: O(eps) change
    z = _dofs(V, x, 0, 0.0)
    d = trajectory_distance(V, T, z, regularization=1e-8)
    assert np.abs(d.x.array[:n] - x[:n, 0]).max() < 1e-6
    # singular: half of the inflow face has no value, so d = x + f(y, z) there for any f;
    # the regularised solution is the smoothest one, d = x (the components that only eps
    # determines converge to the solver tolerance divided by about eps: ~2e-3 here)
    half = z[x[z, 1] <= 0.5]
    d = trajectory_distance(V, T, half, regularization=1e-8)
    assert np.all(np.isfinite(d.x.array))
    assert np.abs(d.x.array[:n] - x[:n, 0]).max() < 1e-2
    d = trajectory_distance(V, T, half, petsc_options=DIRECT, regularization=1e-8)
    assert np.abs(d.x.array[:n] - x[:n, 0]).max() < 1e-6


def _rotated_distance(comm):
    """Trajectory distance (package defaults) along a rotating, partly degenerate field on the
    warped box, from the x = 0 face, with the rotational regularisation; (coordinates, values)
    of the owned vertices gathered on every rank."""
    from cardiac_coordinates.parallel import dof_coordinates, gather
    from cardiac_coordinates.rotational import TRAJECTORY_REGULARIZATION

    mesh, V = _warped_box(comm)
    T = normalized_gradient(_split_field(V))
    x = dof_coordinates(V)
    n = V.dofmap.index_map.size_local
    zero = np.flatnonzero(np.isclose(x[:, 0], 0.0)).astype(np.int32)
    d = trajectory_distance(V, T, zero, regularization=TRAJECTORY_REGULARIZATION)
    return gather(comm, x[:n]), gather(comm, d.x.array[:n])


@pytest.mark.mpi
def test_trajectory_distance_partition_independent():
    """With the default (direct) trajectory solve, 1 and N ranks agree to round-off (measured
    7e-13 on 2 and 4 ranks). The bound 1e-10 (stricter than the 1e-8 asked for) also catches a
    return to CG + GAMG, which differs by 2.5e-9 here."""
    from scipy.spatial import cKDTree

    x, d = _rotated_distance(MPI.COMM_WORLD)
    x1, d1 = _rotated_distance(MPI.COMM_SELF)
    dist, idx = cKDTree(x1).query(x)
    assert dist.max() < 1e-12
    assert np.abs(d - d1[idx]).max() < 1e-10


_FAILING = {
    "ksp_type": "cg",
    "pc_type": "jacobi",
    "ksp_max_it": 1,
    "ksp_error_if_not_converged": True,
}


@pytest.mark.mpi
@requires_petsc
def test_default_solve_retries_direct(monkeypatch, caplog):
    """A failing default solve (patched to one CG iteration) is retried once with a direct solve,
    on every rank together, gives the exact answer and is logged (not warned)."""
    import logging
    import warnings

    import cardiac_coordinates.solvers as solvers

    monkeypatch.setattr(solvers, "default_petsc_options", lambda: dict(_FAILING))
    _, V, x = _box()
    n = V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            u = laplace(V, [(_dofs(V, x, 0, 0.0), 0.0), (_dofs(V, x, 0, 1.0), 1.0)], name="slab")
    assert np.abs(u.x.array[:n] - x[:n, 0]).max() < 1e-10
    logged = any(
        "solve slab" in r.getMessage() and "direct" in r.getMessage() for r in caplog.records
    )
    assert logged == (MPI.COMM_WORLD.rank == 0)  # logged on rank 0 only


@requires_petsc
def test_user_options_never_retried():
    """Options passed by the caller are not retried. The failure is raised every time (PETSc's
    own ksp_error_if_not_converged only raises once per process, so the solver checks the
    reason itself)."""
    from petsc4py import PETSc

    _, V, x = _box()
    for _ in range(2):
        with pytest.raises((PETSc.Error, RuntimeError)):
            laplace(V, [(_dofs(V, x, 0, 0.0), 0.0), (_dofs(V, x, 0, 1.0), 1.0)], dict(_FAILING))


@pytest.mark.mpi
@requires_petsc
def test_solve_with_retry_collective():
    """A failure on one rank only makes every rank retry (no rank is left waiting)."""
    from petsc4py import PETSc

    from cardiac_coordinates.solvers import solve_with_retry

    comm = MPI.COMM_WORLD
    calls = []

    def run(opts):
        calls.append(opts["pc_type"])
        if opts["pc_type"] == "gamg" and comm.rank == comm.size - 1:
            raise PETSc.Error(91)
        return opts["pc_type"]

    assert solve_with_retry(comm, run, None, "probe") == "lu"
    assert calls == ["gamg", "lu"]
    calls.clear()
    assert (
        solve_with_retry(comm, lambda o: calls.append(o["pc_type"]) or 1, {"pc_type": "x"}, "u")
        == 1
    )
    assert calls == ["x"]


@pytest.mark.mpi
@requires_petsc
def test_solve_with_retry_empty_message(caplog):
    """A failure with an empty message is retried and logged (no IndexError), on rank 0 only."""
    import logging

    from cardiac_coordinates.solvers import solve_with_retry

    comm = MPI.COMM_WORLD

    def run(opts):
        if opts["pc_type"] == "gamg":
            raise RuntimeError("")
        return opts["pc_type"]

    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        assert solve_with_retry(comm, run, None, "empty") == "lu"
    logged = [r for r in caplog.records if "solve empty" in r.getMessage()]
    assert len(logged) == (1 if comm.rank == 0 else 0)
    if comm.rank == 0:
        assert "RuntimeError" in logged[0].getMessage()


def _tie_mesh(order):
    """Three tetrahedra: a middle one with zero gradient between two mirror images (centroids
    exactly equally far from its centroid), listed in ``order``."""
    import basix.ufl
    import ufl

    x = np.array(
        [[-1, 0, 0], [1, 0, 0], [0, 1, 1], [0, -1, 1], [-2, 0, 1], [2, 0, 1]], dtype=np.float64
    )
    cells = {"middle": [0, 1, 2, 3], "left": [0, 2, 3, 4], "right": [1, 2, 3, 5]}
    topo = np.array([cells[k] for k in order], dtype=np.int64)
    element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    mesh = dolfinx.mesh.create_mesh(MPI.COMM_SELF, topo, ufl.Mesh(element), x)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    u = dolfinx.fem.Function(V)
    X = V.tabulate_dof_coordinates()
    u.x.array[:] = np.isclose(np.abs(X[:, 0]), 2.0)  # 1 at the two outer vertices
    return mesh, u


@pytest.mark.parametrize("order", [("middle", "left", "right"), ("middle", "right", "left")])
def test_normalized_gradient_tie_by_centroid(order):
    """Equally near valid cells: the one with the lexicographically smallest centroid wins (exact
    geometry), whatever the cell numbering."""
    mesh, u = _tie_mesh(order)
    T = normalized_gradient(u)
    mid = dolfinx.mesh.compute_midpoints(mesh, 3, np.arange(3, dtype=np.int32))
    vec = T.x.array.reshape(-1, 3)[T.function_space.dofmap.list[:, 0]]
    middle = int(np.argmin(np.abs(mid[:, 0])))
    left = int(np.argmin(mid[:, 0]))
    assert np.linalg.norm(vec[left]) > 0.99 and vec[left][0] < 0  # towards x = -2
    assert np.allclose(vec[middle], vec[left], atol=1e-12)


@pytest.mark.mpi
def test_normalized_gradient_cell_sign():
    """cell_sign flips the gradient cell by cell, also where the shared vertices of flipped and
    unflipped cells have u != 0 (a nodal flip of u would get those cells wrong)."""
    mesh, V, _ = _box()
    u = dolfinx.fem.Function(V)
    u.interpolate(lambda p: p[0] + 1.0)
    n = mesh.topology.index_map(3).size_local + mesh.topology.index_map(3).num_ghosts
    mid = dolfinx.mesh.compute_midpoints(mesh, 3, np.arange(n, dtype=np.int32))
    sign = np.where(mid[:, 0] > 0.5, -1.0, 1.0)
    T = normalized_gradient(u, cell_sign=sign)
    t = T.x.array.reshape(-1, 3)[T.function_space.dofmap.list[:, 0]]
    assert np.allclose(t, sign[:, None] * np.array([1.0, 0.0, 0.0]), atol=1e-12)
    with pytest.raises(ValueError, match="cell_sign has shape"):
        normalized_gradient(u, cell_sign=sign[:-1])
