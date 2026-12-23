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
