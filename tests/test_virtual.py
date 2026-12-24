"""The virtual 24-tet split of hexahedral meshes (`cardiac_coordinates.virtual`)."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl
from scipy.spatial import cKDTree

from cardiac_coordinates.parallel import canonical_ids, gather
from cardiac_coordinates.virtual import virtual_tets


def _cube(comm=MPI.COMM_WORLD, n=3, cell=dolfinx.mesh.CellType.hexahedron, perturb=False):
    mesh = dolfinx.mesh.create_unit_cube(comm, n, n, n, cell)
    if perturb:
        x = mesh.geometry.x
        inner = np.all((x > 1e-12) & (x < 1 - 1e-12), axis=1)
        # a function of the coordinates only, so every partition perturbs alike
        d = 0.08 / n * np.sin(7.0 * x[:, [1, 2, 0]] + 3.0 * x[:, [2, 0, 1]] + 1.0)
        x[inner] += d[inner]
    return mesh


def _space(mesh):
    return dolfinx.fem.functionspace(mesh, ("Lagrange", 1))


def _vt(mesh):
    V = _space(mesh)
    return V, virtual_tets(V, canonical_ids(V))


def _volumes(points, tets):
    X = points[tets]
    return (
        np.abs(
            np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))
        )
        / 6.0
    )


def test_virtual_volume():
    mesh = _cube()
    V, vt = _vt(mesh)
    n_cells = mesh.topology.index_map(3).size_local
    assert vt.tets.shape == (24 * n_cells, 4)
    per_cell = np.bincount(vt.cell, weights=_volumes(vt.points, vt.tets), minlength=n_cells)
    W = dolfinx.fem.functionspace(mesh, ("DG", 0))
    vol = dolfinx.fem.assemble_vector(dolfinx.fem.form(ufl.TestFunction(W) * ufl.dx)).array
    assert np.allclose(per_cell, vol[:n_cells], rtol=1e-12)

    mesh = _cube(perturb=True)
    V, vt = _vt(mesh)
    total = mesh.comm.allreduce(float(_volumes(vt.points, vt.tets).sum()), op=MPI.SUM)
    exact = mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(domain=mesh))), op=MPI.SUM
    )
    assert np.isclose(total, exact, rtol=1e-2)


def test_virtual_conforming():
    mesh = _cube(comm=MPI.COMM_SELF, perturb=True)
    _, vt = _vt(mesh)
    k = vt.keys[vt.tets]
    tris = np.sort(np.concatenate([np.delete(k, j, axis=1) for j in range(4)]), axis=1)
    _, counts = np.unique(tris, axis=0, return_counts=True)
    assert set(counts.tolist()) <= {1, 2}
    mesh.topology.create_connectivity(2, 3)
    n_ext = len(dolfinx.mesh.exterior_facet_indices(mesh.topology))
    assert (counts == 1).sum() == 4 * n_ext  # each boundary quad: 4 triangles (edge + centre)


def test_virtual_extend_q1_exact():
    mesh = _cube(comm=MPI.COMM_SELF, perturb=True)
    V, vt = _vt(mesh)
    u = dolfinx.fem.Function(V)
    u.interpolate(lambda x: x[0] * x[1] * x[2] + x[0])
    ext = vt.extend(u.x.array)
    n = len(u.x.array)
    assert np.array_equal(ext[:n], u.x.array)
    # every virtual point is a corner of a virtual tet of its cell: evaluate u there
    pts = np.arange(n, len(vt.points))
    tet_of = np.full(len(vt.points), -1)
    tet_of[vt.tets.ravel()] = np.repeat(np.arange(len(vt.tets)), 4)
    cells = vt.cell[tet_of[pts]].astype(np.int32)
    vals = u.eval(vt.points[pts], cells).ravel()
    assert np.allclose(ext[pts], vals, rtol=0, atol=1e-12)


def _gathered(mesh):
    _, vt = _vt(mesh)
    keys = gather(mesh.comm, vt.keys.astype(np.int64))
    pts = gather(mesh.comm, vt.points).reshape(-1, 3)
    keys, first = np.unique(keys, return_index=True)
    return keys, pts[first]


@pytest.mark.mpi
def test_virtual_keys_partition_independent():
    k, p = _gathered(_cube(perturb=True))
    ks, ps = _gathered(_cube(comm=MPI.COMM_SELF, perturb=True))
    assert np.array_equal(k, ks)
    assert np.array_equal(p, ps)


@pytest.mark.mpi
def test_virtual_shared_points_identical():
    """A key seen on several ranks has bit-identical coordinates and extended values on each."""
    mesh = _cube(perturb=True)
    V, vt = _vt(mesh)
    u = dolfinx.fem.Function(V)
    u.interpolate(lambda x: np.sin(3 * x[0]) + x[1] * x[2])
    u.x.scatter_forward()
    ext = vt.extend(u.x.array)
    keys = gather(mesh.comm, vt.keys.astype(np.int64))
    rows = gather(mesh.comm, np.column_stack([vt.points, ext])).reshape(-1, 4)
    order = np.argsort(keys, kind="stable")
    keys, rows = keys[order], rows[order]
    same = keys[1:] == keys[:-1]
    assert np.array_equal(rows[1:][same], rows[:-1][same])


def test_virtual_extend_global_matches_local():
    mesh = _cube(perturb=True)
    V = _space(mesh)
    canon = canonical_ids(V)
    vt = virtual_tets(V, canon)
    u = dolfinx.fem.Function(V)
    u.interpolate(lambda x: np.cos(2 * x[2]) + x[0] * x[1])
    u.x.scatter_forward()
    n = V.dofmap.index_map.size_local
    glob = np.empty(V.dofmap.index_map.size_global)
    glob[gather(mesh.comm, canon[:n])] = gather(mesh.comm, u.x.array[:n])
    eg = vt.extend_global(glob)
    assert np.array_equal(eg[vt.keys], vt.extend(u.x.array))


def test_virtual_identity_on_tets():
    mesh = _cube(cell=dolfinx.mesh.CellType.tetrahedron)
    V = _space(mesh)
    canon = canonical_ids(V)
    vt = virtual_tets(V, canon)
    n_cells = mesh.topology.index_map(3).size_local
    assert np.array_equal(vt.tets, V.dofmap.list[:n_cells])
    assert np.array_equal(vt.keys, canon)
    assert np.array_equal(vt.cell, np.arange(n_cells))
    v = np.arange(len(canon), dtype=float)
    assert vt.extend(v) is v
    g = np.arange(V.dofmap.index_map.size_global, dtype=float)
    assert vt.extend_global(g) is g


# --- isosurfaces on the virtual tets -------------------------------------------------------------


def _field(V, f):
    """A P1/Q1 function with the values ``f(x)`` at the exact dof coordinates."""
    from cardiac_coordinates.parallel import dof_coordinates

    u = dolfinx.fem.Function(V)
    u.x.array[:] = f(dof_coordinates(V).T)
    return u


def _tm(x):
    return np.clip((x[0] + 0.5 * x[1] + 0.3 * x[2]) / 1.8 + 0.04 * np.sin(5 * x[1] * x[2]), 0, 1)


def _surfaces(V, u, xfield):
    from cardiac_coordinates.apicobasal import _contour_surfaces, _global_values

    ids = canonical_ids(V)
    return _contour_surfaces(V, u, _global_values(V, ids, u, xfield), ids)


def test_hex_isosurface_matches_split_mesh():
    from hexsplit import split_hexahedra

    from cardiac_coordinates.axes import triangle_areas

    mesh = _cube(comm=MPI.COMM_SELF, n=4, perturb=True)
    V = _space(mesh)
    u = _field(V, _tm)
    xh = _field(V, lambda x: x[0] - 2 * x[2])
    ffun = dolfinx.mesh.meshtags(mesh, 2, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))
    tet, _, _ = split_hexahedra(mesh, ffun)
    Vt = _space(tet)
    ncell = tet.topology.index_map(3).size_local
    data = dolfinx.fem.create_interpolation_data(Vt, V, np.arange(ncell, dtype=np.int32))
    w, xt = dolfinx.fem.Function(Vt), dolfinx.fem.Function(Vt)
    w.interpolate_nonmatching(u, np.arange(ncell, dtype=np.int32), data)
    xt.interpolate_nonmatching(xh, np.arange(ncell, dtype=np.int32), data)
    hex_s, tet_s = _surfaces(V, u, xh), _surfaces(Vt, w, xt)
    assert len(hex_s) == len(tet_s)
    nonempty = 0
    for (ph, th, fh), (pt, tt, ft) in zip(hex_s, tet_s):
        assert len(ph) == len(pt) and len(th) == len(tt)
        nonempty += len(th) > 0
        if len(ph) == 0:
            continue
        # match the points by position (sorting would pair rows that differ in the last bits)
        d, i = cKDTree(pt).query(ph)
        assert d.max() < 1e-12 and len(np.unique(i)) == len(i)
        assert np.allclose(fh, ft[i], rtol=0, atol=1e-12)
        assert np.isclose(triangle_areas(ph, th).sum(), triangle_areas(pt, tt).sum(), rtol=1e-9)
    assert nonempty >= 5


@pytest.mark.mpi
def test_hex_isosurface_partition_independent(hex_biv, hex_biv_serial):
    def run(mesh):
        V = _space(mesh)
        lo = mesh.comm.allreduce(float(mesh.geometry.x[:, 0].min()), op=MPI.MIN)
        hi = mesh.comm.allreduce(float(mesh.geometry.x[:, 0].max()), op=MPI.MAX)
        u = _field(V, lambda x: (x[0] - lo) / (hi - lo))
        return _surfaces(V, u, _field(V, lambda x: x[1]))

    for (p, t, f), (ps, ts, fs) in zip(run(hex_biv[0]), run(hex_biv_serial[0])):
        assert np.array_equal(p, ps) and np.array_equal(t, ts) and np.array_equal(f, fs)


# --- point location and barycentric interpolation -------------------------------------------------


def _linear(x):
    return 2.0 * x[0] - x[1] + 3.0 * x[2] + 1.0


def test_locate_linear_exact():
    from cardiac_coordinates.apicobasal import _locate
    from cardiac_coordinates.parallel import dof_coordinates

    mesh = _cube(perturb=True)
    V = _space(mesh)
    rng = np.random.default_rng(3)
    points = 0.05 + 0.9 * rng.random((200, 3))
    mine, cell_dofs, w = _locate(V, points)
    assert cell_dofs.shape == w.shape == (len(mine), 8)
    assert np.allclose(w.sum(axis=1), 1.0, rtol=0, atol=1e-13)
    f = _linear(dof_coordinates(V).T)
    assert np.allclose((w * f[cell_dofs]).sum(axis=1), _linear(points[mine].T), atol=1e-12)
    allmine = np.sort(gather(mesh.comm, mine))
    assert np.array_equal(allmine, np.arange(len(points)))
    # a point outside the mesh extrapolates linearly too
    out = np.array([[1.02, 0.5, 0.5], [-0.03, 0.2, 0.9]])
    mine, cell_dofs, w = _locate(V, out)
    assert np.allclose((w * f[cell_dofs]).sum(axis=1), _linear(out[mine].T), atol=1e-12)


@pytest.mark.mpi
def test_locate_on_shared_face():
    from cardiac_coordinates.apicobasal import _locate
    from cardiac_coordinates.parallel import dof_coordinates

    mesh = _cube(n=2)
    V = _space(mesh)
    points = np.array([[0.5, 0.3, 0.7], [0.5, 0.5, 0.5], [0.2, 0.5, 0.8]])
    mine, cell_dofs, w = _locate(V, points)
    x = dof_coordinates(V)
    cen = gather(mesh.comm, x[cell_dofs].mean(axis=1)).reshape(-1, 3)
    ids = gather(mesh.comm, mine)
    cen = cen[np.argsort(ids)]
    # the cell with the smallest centroid (x, then y, then z) among those containing the point
    assert np.allclose(cen, [[0.25, 0.25, 0.75], [0.25, 0.25, 0.25], [0.25, 0.25, 0.75]])


@pytest.mark.mpi
def test_bary_values_hex():
    from cardiac_coordinates.cobivecox import _bary_values
    from cardiac_coordinates.parallel import dof_coordinates, submesh

    mesh = _cube(perturb=True)
    n_cells = mesh.topology.index_map(3).size_local
    mid = dolfinx.mesh.compute_midpoints(mesh, 3, np.arange(n_cells, dtype=np.int32))
    sm = submesh(mesh, np.flatnonzero(mid[:, 0] < 0.5).astype(np.int32))
    f = _linear(dof_coordinates(sm.V).T)
    rng = np.random.default_rng(5)
    pts = rng.random((150, 3)) * [0.45, 1.0, 1.0]  # inside the submesh
    pts = np.concatenate([pts, [[0.6, 0.5, 0.5]]])  # outside: extrapolated
    # on the faces shared by cells (x = 1/3, y = 2/3), where ranks may tie
    pts = np.concatenate([pts, [[1 / 3, 0.25, 0.4], [0.2, 2 / 3, 0.7], [1 / 3, 2 / 3, 0.5]]])
    vals = _bary_values(sm, pts, [f])
    allv = np.stack(mesh.comm.allgather(vals))
    assert (allv == allv[0]).all()  # the same on every rank
    assert np.allclose(vals[:, 0], _linear(pts.T), atol=1e-12)


def test_on_axis_means_tets_unchanged():
    """On tetrahedra an on-axis vertex keeps the plain circular mean of its neighbours, also when
    they cancel (the lowest-id rule is for hexahedra only)."""
    import math

    from cardiac_coordinates.uvc.lv_rotational import _on_axis_means

    mesh = _cube(comm=MPI.COMM_SELF, n=2, cell=dolfinx.mesh.CellType.tetrahedron)
    V = _space(mesh)
    canon = canonical_ids(V)
    x = V.tabulate_dof_coordinates()
    v = int(np.argmin(np.linalg.norm(x - 0.5, axis=1)))  # the centre vertex
    mesh.topology.create_connectivity(1, 0)
    e = mesh.topology.connectivity(1, 0).array.reshape(-1, 2)
    from cardiac_coordinates.surfaces import vertex_to_dof

    e = vertex_to_dof(V)[e]
    nb = np.unique(e[(e == v).any(axis=1)].ravel())
    nb = nb[nb != v]
    nb = nb[np.argsort(canon[nb])]
    phi = np.zeros(len(canon))
    phi[nb] = 2 * np.pi * np.arange(len(nb)) / len(nb) - np.pi + 0.1  # all around: they cancel
    on = np.zeros(len(canon), dtype=bool)
    on[v] = True
    got = _on_axis_means(V, phi, on)[v]
    p = phi[nb]
    expect = math.atan2(math.fsum(np.sin(p)), math.fsum(np.cos(p)))
    assert got == (np.pi if expect <= -np.pi else expect)
