from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.inputs import from_cobiveco_folder

pv = pytest.importorskip("pyvista")

SIDES = {
    "endo_lv": (0, 0.0),
    "endo_rv": (0, 2.0),
    "epi_no_base": (1, 0.0),
    "epi_base": (1, 2.0),
    "mv": (2, 0.0),
    "av": (2, 2.0),
}


def _write_box(folder, skip=()):
    grid = pv.ImageData(dimensions=(3, 3, 3)).triangulate()
    grid.save(folder / "result.vtu")
    surf = grid.extract_surface(algorithm=None).triangulate()
    pts = np.asarray(surf.points)
    tris = np.asarray(surf.regular_faces)
    for name, (axis, value) in SIDES.items():
        if name in skip:
            continue
        keep = np.all(pts[tris][:, :, axis] == value, axis=1)
        faces = np.hstack([np.full((keep.sum(), 1), 3), tris[keep]]).ravel()
        pv.PolyData(pts, faces).clean().save(folder / f"box_{name}.ply")
    return grid


def test_from_cobiveco_folder_labels(tmp_path):
    _write_box(tmp_path)
    mesh, ffun, markers = from_cobiveco_folder(tmp_path, MPI.COMM_WORLD, case="box")
    assert set(markers) == {"LV_ENDO", "RV_ENDO", "EPI", "BASE", "MV", "AV"}
    assert all(dim == 2 for _, dim in markers.values())
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    n_owned = mesh.topology.index_map(tdim - 1).size_local
    ext = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    ext = ext[ext < n_owned]
    assert sorted(ffun.indices.tolist()) == sorted(ext.tolist())
    # 2x2 cells per side, 2 triangles per cell
    for name, (tag, _) in markers.items():
        assert mesh.comm.allreduce(len(ffun.find(tag))) == 8, name
    # tag matches the side: LV_ENDO facets are on x == 0
    facets = ffun.find(markers["LV_ENDO"][0])
    dofs = dolfinx.mesh.entities_to_geometry(mesh, tdim - 1, facets)
    assert np.allclose(mesh.geometry.x[dofs][:, :, 0], 0.0)


def test_unlabelled_facet_error(tmp_path):
    _write_box(tmp_path, skip=("av",))
    with pytest.raises(ValueError, match="unlabelled: 8 of 48"):
        from_cobiveco_folder(tmp_path, MPI.COMM_SELF, case="box")
