"""Write the inputs of Cobiveco's ``@uvc`` for a mesh, from the same markers, septum and apex that
`cardiac_coordinates.uvc.compute` uses, so that both codes get the same inputs.

    python3 export_inputs.py MESH_FOLDER OUT

``MESH_FOLDER`` is a Cobiveco or CobivecoX case folder (``*_endo_lv.ply`` files), Cobiveco's
``geo1`` example (``heart.vtu`` and ``heart_for_UVC.vtp``; needs the repository's ``tests``) or a
cardiac-geometriesx folder. ``OUT`` receives ``heart.vtu`` (the tetrahedra) and
``heart_for_UVC.vtp`` (the boundary triangles, point data ``class``: 1 base, 2 epicardium,
3 LV endocardium, 4 RV endocardium (free wall), 5 apex point, 6 RV septum). The classes are those
of ``uvc.split`` (the lowest class wins at a rim vertex), and the apex is one vertex of class 5.
All valve facets are class 1 on a mesh with valves (``@uvc`` has no valves). Serial only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
from scipy.spatial import cKDTree

from cardiac_coordinates import uvc
from cardiac_coordinates.parallel import dof_coordinates, mean_edge_length
from cardiac_coordinates.uvc.apicobasal import APEX_VERTEX_TOL
from cardiac_coordinates.uvc.inputs import boundaries
from cardiac_coordinates.uvc.split import _dirichlet_dofs, _facet_mask, _owned_facets

__all__ = ["Inputs", "export_inputs", "inputs_for", "point_classes", "read_folder"]


@dataclass
class Inputs:
    """What the two codes share: the mesh with its markers, the RV septum (owned facets) and the
    apex point."""

    mesh: dolfinx.mesh.Mesh
    ffun: dolfinx.mesh.MeshTags
    markers: dict
    names: dict
    septum_facets: np.ndarray
    apex: np.ndarray

    @classmethod
    def from_uvc(cls, result: uvc.UVC) -> Inputs:
        """The septum and apex ``result`` was computed with."""
        return cls(
            result.mesh,
            result.ffun,
            result.markers,
            result.options["names"],
            result.septum_facets,
            result.apex,
        )


def inputs_for(mesh, ffun, markers, apex=None) -> Inputs:
    """The inputs as `uvc.compute` would find them (septum by its default method, Cobiveco's apex
    unless ``apex`` is given), without the rest of the computation: for a mesh that `uvc.compute`
    cannot do and ``@uvc`` still can be tried on."""
    from cardiac_coordinates.uvc.apicobasal import apex_point
    from cardiac_coordinates.uvc.septum import T_SEPT, rv_septum

    b = boundaries(markers)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    septum = rv_septum(mesh, ffun, b, "laplace", T_SEPT, None, {})
    point = apex_point(V, ffun, b, None if apex is None else np.asarray(apex), None, {})
    return Inputs(mesh, ffun, dict(markers), {}, septum, point)


def point_classes(result: Inputs) -> np.ndarray:
    """The ``@uvc`` class of every vertex of ``result.mesh`` (serial, P1 mesh), by the geometry
    node order: 1 base (and valves), 2 epicardium, 3 LV endocardium, 4 RV free wall, 5 the apex
    vertex, 6 septum, 0 inside.

    Raises
    ------
    ValueError
        If ``result.apex`` is not a vertex of the mesh (``@uvc`` takes its apex from a vertex).
    """
    mesh = result.mesh
    if mesh.comm.size != 1:
        raise ValueError("export_inputs runs on one rank")
    if mesh.geometry.cmap.degree != 1:
        raise ValueError("export_inputs needs a mesh of geometry degree 1")
    b = boundaries(result.markers, result.names)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
    base = _facet_mask(V, _owned_facets(mesh, result.ffun, tags))
    epi = _facet_mask(V, _owned_facets(mesh, result.ffun, [b.epi])) & ~base
    lv, sept, fw = _dirichlet_dofs(V, result.ffun, b, result.septum_facets)
    cls = np.zeros(len(base), dtype=np.uint8)
    cls[sept], cls[fw], cls[lv], cls[epi], cls[base] = 6, 4, 3, 2, 1
    x = dof_coordinates(V)
    h = mean_edge_length(mesh)
    dist, i = cKDTree(x).query(np.asarray(result.apex, dtype=float))
    if dist >= APEX_VERTEX_TOL * h:
        raise ValueError(f"the apex {result.apex} is {dist / h:.3g} h from the nearest vertex")
    cls[i] = 5
    dist, node = cKDTree(mesh.geometry.x).query(x)
    assert dist.max() < 1e-9 * h
    return cls[np.argsort(node)]  # class per geometry node


def export_inputs(result: Inputs | uvc.UVC, out: Path | str) -> dict:
    """Write ``heart.vtu`` and ``heart_for_UVC.vtp`` of the inputs of ``result`` (`Inputs`, or a
    `uvc.UVC`, whose septum and apex are used) to ``out`` (created).

    Returns the number of vertices per class (``"counts"``, keys 0..6).
    """
    import pyvista

    if isinstance(result, uvc.UVC):
        result = Inputs.from_uvc(result)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mesh = result.mesh
    cls = point_classes(result)
    x = np.asarray(mesh.geometry.x, dtype=np.float64)
    cells = mesh.geometry.dofmap
    n = len(cells)
    vtu = pyvista.UnstructuredGrid(
        np.hstack([np.full((n, 1), 4), cells]).ravel(),
        np.full(n, pyvista.CellType.TETRA),
        x,
    )
    vtu.save(out / "heart.vtu")

    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    tri = dolfinx.mesh.entities_to_geometry(mesh, fdim, facets)
    used, inv = np.unique(tri, return_inverse=True)
    surface = pyvista.PolyData(
        x[used], np.hstack([np.full((len(tri), 1), 3), inv.reshape(-1, 3)]).ravel()
    )
    surface.point_data["class"] = cls[used]
    surface.save(out / "heart_for_UVC.vtp")
    return {"counts": {int(c): int(np.sum(cls == c)) for c in range(7)}}


def read_folder(folder: Path, comm: MPI.Comm = MPI.COMM_SELF):
    """``(mesh, ffun, markers, apex)`` of a mesh folder (see the module docstring); ``apex`` is
    None unless the folder gives one (geo1)."""
    folder = Path(folder)
    if (folder / "heart_for_UVC.vtp").is_file() and (folder / "heart.vtu").is_file():
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
        import conftest

        return conftest._geo1_uvc_inputs(comm, str(folder))
    if any(folder.glob("*_endo_lv.ply")):
        from cardiac_coordinates.inputs import from_cobiveco_folder

        return (*from_cobiveco_folder(folder, comm), None)
    from cardiac_geometries.geometry import Geometry

    path = next(p for p in (folder / "geometry.h5", folder / "geometry.bp") if p.exists())
    geo = Geometry.from_file(comm, path)
    renamed = {"LV": "LV_ENDO", "RV": "RV_ENDO"}
    markers = {renamed.get(k, k): v for k, v in geo.markers.items() if v[1] == 2}
    return geo.mesh, geo.ffun, markers, None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mesh_folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    mesh, ffun, markers, apex = read_folder(args.mesh_folder)
    result = uvc.compute(mesh, ffun, markers, apex=apex, bridges=())
    print(export_inputs(result, args.out))


if __name__ == "__main__":
    main()
