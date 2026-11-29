from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.markers import boundaries_from_markers
from cardiac_coordinates.parallel import gather, global_dofs, or_reduce, submesh
from cardiac_coordinates.surfaces import boundary_surface
from cardiac_coordinates.transventricular import transventricular


def _setup(geo):
    mesh, ffun, markers = geo
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = boundaries_from_markers(markers)
    return mesh, ffun, V, b


def _num_dofs(V):
    im = V.dofmap.index_map
    return im.size_local + im.num_ghosts


def _boundary_dofs(V, ffun, tag):
    mesh = V.mesh
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    return dolfinx.fem.locate_dofs_topological(V, mesh.topology.dim - 1, ffun.find(tag))


def _septal_coords(geo):
    mesh, ffun, V, b = _setup(geo)
    s = transventricular(V, ffun, b)
    n = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()
    sept = s.septal_dofs[s.septal_dofs < n]
    curve = s.curve_dofs[s.curve_dofs < n]
    return gather(mesh.comm, x[sept]), gather(mesh.comm, x[curve])


def _sorted_rows(a):
    a = np.round(a, 8)
    return a[np.lexsort(a.T)]


def test_tv_binary_and_boundaries(biv_flat):
    mesh, ffun, V, b = _setup(biv_flat)
    s = transventricular(V, ffun, b)
    lv = _boundary_dofs(V, ffun, b.lv_endo)
    rv = _boundary_dofs(V, ffun, b.rv_endo)
    n_lv_dofs = mesh.comm.allreduce(lv.size)
    n_rv_dofs = mesh.comm.allreduce(rv.size)
    n_rv = mesh.comm.allreduce(int(s.rv_cells.sum()))
    n_lv = mesh.comm.allreduce(int((~s.rv_cells).sum()))

    assert set(np.unique(s.tv.x.array)) <= {0.0, 1.0}
    assert np.array_equal(s.tv.x.array, np.floor(s.laplace.x.array + 0.5))
    assert n_lv_dofs > 0 and n_rv_dofs > 0
    assert np.all(s.laplace.x.array[lv] == 0.0)
    assert np.all(s.laplace.x.array[rv] == 1.0)
    # both ventricles are present
    assert n_rv > 0 and n_lv > 0


def test_septal_vertices_form_a_surface(biv_flat):
    mesh, ffun, V, b = _setup(biv_flat)
    s = transventricular(V, ffun, b)
    comm = mesh.comm
    # expected septal set from the gathered owned cells, in global dof numbers (no or_reduce)
    n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    g = global_dofs(V)
    cells = g[V.dofmap.list[:n_cells]]
    rv = s.rv_cells[:n_cells]
    lv_dofs = np.unique(gather(comm, cells[~rv].ravel()))
    rv_dofs = np.unique(gather(comm, cells[rv].ravel()))
    expected = np.intersect1d(lv_dofs, rv_dofs)

    # all collectives before any assert (a failing rank must not leave the others waiting)
    n = V.dofmap.index_map.size_local
    got = np.unique(gather(comm, g[s.septal_dofs[s.septal_dofs < n]]))
    curve_g = np.unique(gather(comm, g[s.curve_dofs[s.curve_dofs < n]]))
    epi = np.zeros(_num_dofs(V), dtype=bool)
    for tag in (b.epi, b.base):
        epi[_boundary_dofs(V, ffun, tag)] = True

    assert expected.size > 0
    assert np.array_equal(got, expected)
    # ghosts agree with their owners
    assert np.all(np.isin(g[s.septal_dofs], expected))
    ghost_sept = np.isin(g[n:], expected)
    assert np.array_equal(np.flatnonzero(ghost_sept) + n, s.septal_dofs[s.septal_dofs >= n])

    # the curve is the part of the septum on the epicardium (and base)
    assert np.all(np.isin(s.curve_dofs, s.septal_dofs))
    assert curve_g.size > 0
    assert np.all(np.isin(g[s.septal_dofs[epi[s.septal_dofs]]], curve_g))


@pytest.mark.mpi
def test_septal_vertices_mpi(biv_flat, biv_flat_serial):
    mesh = biv_flat[0]
    serial_mesh = biv_flat_serial[0]
    vmap = mesh.topology.index_map(0)
    sept, curve = _septal_coords(biv_flat)  # distributed over all ranks
    sept1, curve1 = _septal_coords(biv_flat_serial)  # whole mesh on this rank

    assert serial_mesh.comm.size == 1
    if mesh.comm.size > 1:
        # the mesh is really distributed
        assert vmap.size_local < vmap.size_global
    assert vmap.size_global == serial_mesh.topology.index_map(0).size_global
    assert sept1.shape[0] > 0 and curve1.shape[0] > 0
    assert sept.shape == sept1.shape
    assert np.array_equal(_sorted_rows(sept), _sorted_rows(sept1))
    assert curve.shape == curve1.shape
    assert np.array_equal(_sorted_rows(curve), _sorted_rows(curve1))


@pytest.mark.mpi
def test_or_reduce(biv_flat):
    mesh, _, V, _ = _setup(biv_flat)
    comm = mesh.comm
    g = global_dofs(V)
    flags = np.zeros(_num_dofs(V), dtype=bool)
    if comm.rank == comm.size - 1:
        flags[::7] = True  # owned and ghost dofs of the last rank only
    out = or_reduce(V, flags)
    flagged = np.unique(gather(comm, g[flags]))
    assert out.dtype == bool and out.shape == flags.shape
    assert np.array_equal(out, np.isin(g, flagged))


def test_submesh_roundtrip(biv_flat):
    mesh, ffun, V, b = _setup(biv_flat)
    s = transventricular(V, ffun, b)
    f = dolfinx.fem.Function(V)
    f.interpolate(lambda x: x[0] + 2 * x[1] + 3 * x[2])
    sm = submesh(mesh, np.flatnonzero(s.rv_cells).astype(np.int32))
    n_sub = sm.mesh.comm.allreduce(sm.mesh.topology.index_map(3).size_local, op=MPI.SUM)
    assert n_sub > 0

    sub = sm.from_parent(f.x.array)
    xs = sm.V.tabulate_dof_coordinates()
    assert np.allclose(sub, xs[:, 0] + 2 * xs[:, 1] + 3 * xs[:, 2])

    out = np.full_like(f.x.array, np.nan)
    sm.to_parent(sub, out)
    touched = ~np.isnan(out)
    rv_dofs = np.unique(V.dofmap.list[s.rv_cells])
    assert np.array_equal(np.flatnonzero(touched), rv_dofs)
    assert np.array_equal(out[touched], f.x.array[touched])


def test_boundary_surface(biv_flat):
    mesh, ffun, V, b = _setup(biv_flat)
    surf = boundary_surface(V, ffun, [b.lv_endo])
    fdim = mesh.topology.dim - 1
    owned = ffun.find(b.lv_endo)
    owned = owned[owned < mesh.topology.index_map(fdim).size_local]
    n_tri = mesh.comm.allreduce(owned.size, op=MPI.SUM)
    all_tri = mesh.comm.allgather(surf.triangles)

    assert surf.triangles.shape == (n_tri, 3)
    assert surf.points.shape == (surf.dofs_global.size, 3)
    assert np.unique(surf.dofs_global).size == surf.dofs_global.size
    assert np.array_equal(np.unique(surf.triangles), np.arange(surf.dofs_global.size))
    # points are the coordinates of their dofs
    g = global_dofs(V)
    x = V.tabulate_dof_coordinates()
    local = np.flatnonzero(np.isin(g, surf.dofs_global))
    pos = np.searchsorted(surf.dofs_global, g[local])
    assert np.allclose(surf.points[pos], x[local])
    # same on every rank
    assert all(np.array_equal(a, surf.triangles) for a in all_tri)
