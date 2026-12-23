"""Cobiveco, CobivecoX and UVC on hexahedral meshes (cardiac-geometriesx ``cell_type=
"hexahedron"``): the solves in Q1, the geometric steps on the 24-tet virtual split
(`cardiac_coordinates.virtual`) or on quads split into two triangles."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl

from cardiac_coordinates import cells, solvers


def _unit_cube(cell_type):
    return dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, cell_type)


def test_check_supported_accepts():
    for ct in (dolfinx.mesh.CellType.tetrahedron, dolfinx.mesh.CellType.hexahedron):
        cells.check_supported(_unit_cube(ct))
    assert cells.is_hex(_unit_cube(dolfinx.mesh.CellType.hexahedron))
    assert not cells.is_hex(_unit_cube(dolfinx.mesh.CellType.tetrahedron))


def test_check_supported_rejects_prism():
    with pytest.raises(ValueError, match="prism"):
        cells.check_supported(_unit_cube(dolfinx.mesh.CellType.prism))


def test_trajectory_forms_hex(hex_biv):
    mesh, _, _ = hex_biv
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    T = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (3,))))
    T.x.array[0::3] = 1.0
    a, L = solvers._trajectory_forms(V, T)
    w = next(c for c in a.coefficients() if c.ufl_function_space().ufl_element().degree == 0)
    W = w.function_space
    vol = dolfinx.fem.assemble_vector(dolfinx.fem.form(ufl.TestFunction(W) * ufl.dx)).array
    n = W.dofmap.index_map.size_local
    assert np.allclose(w.x.array[:n] * vol[:n], 1.0, rtol=1e-12)
    total = mesh.comm.allreduce(float(vol[:n].sum()), op=MPI.SUM)
    exact = mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(domain=mesh))), op=MPI.SUM
    )
    assert np.isclose(total, exact, rtol=1e-12)


def test_compute_rejects_prism():
    import cardiac_coordinates
    from cardiac_coordinates import uvc

    mesh = _unit_cube(dolfinx.mesh.CellType.prism)
    ffun = dolfinx.mesh.meshtags(mesh, 2, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))
    for fn in (cardiac_coordinates.compute, uvc.compute):
        with pytest.raises(ValueError, match="prism"):
            fn(mesh, ffun, {"LV_ENDO": [1], "RV_ENDO": [2], "EPI": [3], "BASE": [4]})


# --- quad facets as triangles (Rule 2) ------------------------------------------------------------


def test_triangulate_diagonal():
    from cardiac_coordinates.surfaces import triangulate

    # a quad in tensor order (a, b, c, d) = dofs (0, 1, 2, 3); cyclic a, b, d, c
    x = np.array([[1.0, 0, 0], [0.0, 0, 0], [1.0, 1, 0], [0.0, 1, 0]])  # smallest at b (dof 1)
    tri = triangulate(np.array([[0, 1, 2, 3]]), x)
    assert sorted(map(sorted, tri.tolist())) == [[0, 1, 2], [1, 2, 3]]  # diagonal b-c
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [1.0, 1, 0]])  # smallest at a
    tri = triangulate(np.array([[0, 1, 2, 3]]), x)
    assert sorted(map(sorted, tri.tolist())) == [[0, 1, 3], [0, 2, 3]]  # diagonal a-d
    tets = np.array([[4, 5, 6]])
    assert np.array_equal(triangulate(tets, np.zeros((7, 3))), tets)


def _epi(markers):
    return int(markers["EPI"][0])


def test_hex_boundary_surface_area(hex_biv):
    from cardiac_coordinates.axes import triangle_areas
    from cardiac_coordinates.surfaces import boundary_surface

    mesh, ffun, markers = hex_biv
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    surf = boundary_surface(V, ffun, [_epi(markers)])
    n_owned = mesh.topology.index_map(2).size_local
    quads = ffun.find(_epi(markers))
    nq = mesh.comm.allreduce(int((quads < n_owned).sum()), op=MPI.SUM)
    assert surf.triangles.shape == (2 * nq, 3)
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=ffun)
    exact = mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ds(_epi(markers)))), op=MPI.SUM
    )
    assert np.isclose(triangle_areas(surf.points, surf.triangles).sum(), exact, rtol=1e-3)


@pytest.mark.mpi
def test_hex_surface_partition_independent(hex_biv, hex_biv_serial):
    from cardiac_coordinates.surfaces import boundary_surface

    def canonical(mesh, ffun, markers):
        V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
        s = boundary_surface(V, ffun, [_epi(markers)])
        # triangles by their exact corner coordinates (partition-independent), sorted
        t = s.points[s.triangles]
        t = np.sort(t.view([("", t.dtype)] * 3).reshape(t.shape[:2]), axis=1)
        return np.sort(t.reshape(len(t), -1), axis=0)

    assert np.array_equal(canonical(*hex_biv), canonical(*hex_biv_serial))
