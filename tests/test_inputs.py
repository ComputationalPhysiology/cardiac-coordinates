from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from scipy.spatial import cKDTree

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


def test_vertex_class_files(tmp_path):
    # Cobiveco's examples (geo2): each boundary vertex is in exactly one surface file and the rim
    # triangles (vertices of two classes) are in none; they take the majority class
    grid = pv.ImageData(dimensions=(5, 5, 5)).triangulate()
    grid.save(tmp_path / "result.vtu")
    surf = grid.extract_surface(algorithm=None).triangulate()
    pts = np.asarray(surf.points)
    tris = np.asarray(surf.regular_faces)
    cls = np.full(len(pts), -1)
    for k, (axis, value) in enumerate(SIDES.values()):  # first side wins
        cls[(cls < 0) & (pts[:, axis] == 2 * value)] = k
    for k, name in enumerate(SIDES):
        keep = np.all(cls[tris] == k, axis=1)
        used = np.unique(tris[keep])
        remap = -np.ones(len(pts), dtype=int)
        remap[used] = np.arange(len(used))
        faces = np.hstack([np.full((keep.sum(), 1), 3), remap[tris[keep]]]).ravel()
        assert keep.any()
        # the file holds every vertex of the class (also those on no triangle of it)
        extra = np.setdiff1d(np.flatnonzero(cls == k), used)
        pv.PolyData(np.vstack([pts[used], pts[extra]]), faces).save(tmp_path / f"box_{name}.ply")
    mesh, ffun, markers = from_cobiveco_folder(tmp_path, MPI.COMM_SELF, case="box")
    assert mesh.comm.allreduce(len(ffun.indices)) == 192
    tdim = mesh.topology.dim
    names = list(markers)
    for name, (tag, _) in markers.items():
        facets = ffun.find(tag)
        x = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, tdim - 1, facets)]
        # the tag is the class of most vertices of the facet (ties: the first class)
        _, idx = cKDTree(pts).query(x.reshape(-1, 3))
        c = cls[idx].reshape(-1, 3)
        votes = np.stack([(c == k).sum(axis=1) for k in range(len(SIDES))], axis=1)
        assert np.all(np.argmax(votes, axis=1) == names.index(name)), name


def test_case_inferred_volume(tmp_path):
    """Without ``case`` the case name comes from the ``*_endo_lv.ply`` file, and the volume
    ``<case>.vtu`` is found; the communicator defaults to COMM_WORLD."""
    _write_box(tmp_path)
    (tmp_path / "result.vtu").rename(tmp_path / "box.vtu")
    mesh, ffun, markers = from_cobiveco_folder(tmp_path)
    assert mesh.comm.size == MPI.COMM_WORLD.size
    assert set(markers) == {"LV_ENDO", "RV_ENDO", "EPI", "BASE", "MV", "AV"}


def test_missing_volume_names_inferred_case(tmp_path):
    _write_box(tmp_path)
    (tmp_path / "result.vtu").unlink()
    with pytest.raises(ValueError, match=r"no volume mesh \(box\.vtu or result\.vtu\)") as e:
        from_cobiveco_folder(tmp_path, MPI.COMM_SELF)
    assert "None" not in str(e.value)
