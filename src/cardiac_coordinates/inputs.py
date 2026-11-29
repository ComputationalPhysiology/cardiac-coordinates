"""Read meshes: a Cobiveco/CobivecoX folder (volume mesh plus labelled surface files).

The facet labelling is ported from cardiac-geometriesx 0.23.1 (``labelled.py``: ``label_facets``
and ``check_labels``; ``mesh.from_volume``), MIT licence, same author. Not imported at runtime.
"""

from __future__ import annotations

from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np

from .parallel import mean_edge_length

__all__ = ["from_cobiveco_folder"]

# Surface file suffix (``<case>_<suffix>.ply``) to marker name, CobivecoX and Cobiveco
SURFACE_FILES: dict[str, str] = {
    "endo_lv": "LV_ENDO",
    "endo_rv": "RV_ENDO",
    "epi_no_base": "EPI",
    "epi_base": "BASE",
    "mv": "MV",
    "av": "AV",
    "tv": "TV",
    "pv": "PV",
    "epi": "EPI",
    "base": "BASE",
}
MARKER_ORDER = ["LV_ENDO", "RV_ENDO", "EPI", "BASE", "MV", "AV", "TV", "PV"]
# Vertices match within this fraction of the mean edge length, but at least the round-off of the
# single-precision surface files (PLY stores float32: 1e-6 of h is below it for mm meshes)
ROUND_OFF = 1e-6
FLOAT32_EPS = float(np.finfo(np.float32).eps)


def _find_surfaces(folder: Path, case: str | None) -> dict[str, Path]:
    if case is None:  # the case name is the prefix of the LV endocardium file
        lv = sorted(folder.glob("*_endo_lv.ply"))
        if len(lv) != 1:
            raise ValueError(f"cannot tell the case: {len(lv)} *_endo_lv.ply files in {folder}")
        case = lv[0].name[: -len("_endo_lv.ply")]
    prefix = f"{case}_"
    found: dict[str, Path] = {}
    for suffix, name in SURFACE_FILES.items():
        files = sorted(folder.glob(f"{prefix}{suffix}.ply"))
        if len(files) > 1:
            raise ValueError(f"several surface files for {suffix!r} in {folder}: {files}")
        if files:
            if name in found:
                raise ValueError(f"{found[name].name} and {files[0].name} are both {name}")
            found[name] = files[0]
    if not found:
        raise ValueError(f"no surface files ({prefix}<surface>.ply) in {folder}")
    return found


def _read_surfaces(files: dict[str, Path]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    import pyvista

    out = {}
    for name, path in files.items():
        surface = pyvista.read(path)
        if not isinstance(surface, pyvista.PolyData):
            surface = surface.extract_surface()
        if not surface.is_all_triangles:
            raise ValueError(f"surface {path} is not a triangle surface")
        out[name] = (
            np.asarray(surface.points, dtype=float),
            np.asarray(surface.regular_faces, dtype=np.int64),
        )
    return out


def _label_facets(coords: np.ndarray, surfaces: dict, tol: float) -> tuple[np.ndarray, dict]:
    """Name of the surface that has a triangle on the three vertices of each facet, else (rim
    facets between vertex classes, see below) the class of most of its vertices ("" if none).

    ``coords`` is (F, 3, 3); vertices match by k-d tree within ``tol``.
    """
    from scipy.spatial import cKDTree

    names = np.full(len(coords), "", dtype=object)
    matched: dict[str, int] = {}
    vertices = coords.reshape(-1, 3)
    for name, (points, triangles) in surfaces.items():
        known = {tuple(t) for t in np.sort(triangles, axis=1).tolist()}
        if len(vertices) == 0:
            matched[name] = 0
            continue
        dist, nodes = cKDTree(points).query(vertices, distance_upper_bound=tol)
        close = (dist <= tol).reshape(-1, 3).all(axis=1)
        keys = np.sort(nodes.reshape(-1, 3), axis=1)
        hit = np.array([c and tuple(k) in known for c, k in zip(close, keys.tolist())], dtype=bool)
        double = int(np.sum(hit & (names != "")))
        if double:
            raise ValueError(f"boundary facets labelled by 2 names or more: {double} ({name!r})")
        names[hit] = name
        matched[name] = int(np.sum(hit))
    # Facets on a rim between two surfaces can be missing from every surface file: Cobiveco's own
    # examples (e.g. geo2) split the boundary vertices into classes, one surface file per class,
    # and ``prepareMesh0`` maps the classes per vertex. A facet whose three vertices each lie on
    # exactly one surface takes the class of most of its vertices (three different classes: the
    # first in MARKER_ORDER).
    rest = np.flatnonzero(names == "")
    if rest.size:
        order = sorted(surfaces, key=MARKER_ORDER.index)
        corners = coords[rest].reshape(-1, 3)
        on = np.stack(
            [
                cKDTree(surfaces[n][0]).query(corners, distance_upper_bound=tol)[0] <= tol
                for n in order
            ],
            axis=1,
        ).reshape(len(rest), 3, len(order))
        single = (on.sum(axis=2) == 1).all(axis=1)
        votes = on.sum(axis=1)  # (facets, surfaces)
        best = np.argmax(votes, axis=1)  # first maximum: MARKER_ORDER priority
        names[rest[single]] = np.array(order, dtype=object)[best[single]]
    return names, matched


def from_cobiveco_folder(
    folder: Path, comm: MPI.Comm, case: str | None = None
) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.MeshTags, dict[str, tuple[int, int]]]:
    """Read a Cobiveco or CobivecoX case folder: ``(mesh, ffun, markers)``.

    The volume is ``<case>.vtu`` (else ``result.vtu``), read already distributed with
    io4dolfinx's pyvista backend. Every boundary facet is labelled with the surface
    (``<case>_endo_lv.ply`` -> LV_ENDO, ``endo_rv`` -> RV_ENDO, ``epi_no_base`` or ``epi`` -> EPI,
    ``epi_base`` or ``base`` -> BASE, and ``mv``, ``av``, ``tv``, ``pv``) that has a triangle on
    its three vertices (vertices matched within 1e-6 of the mean edge length, or 4 float32
    epsilons times the max |coordinate| (the round-off of the PLY files) if larger).

    Raises
    ------
    ValueError
        If boundary facets are unlabelled, labelled twice, or surface triangles match no facet.
    """
    import io4dolfinx

    folder = Path(folder)
    volume = folder / f"{case}.vtu" if case else folder / "result.vtu"
    if not volume.is_file():
        volume = folder / "result.vtu"
    if not volume.is_file():
        raise ValueError(f"no volume mesh ({case}.vtu or result.vtu) in {folder}")

    # read on rank 0 (an error is raised on every rank) and send to all
    data = error = None
    if comm.rank == 0:
        try:
            files = _find_surfaces(folder, case)
            data = _read_surfaces(files)
        except Exception as e:
            error = e
    error = comm.bcast(error, root=0)
    if error is not None:
        raise error
    surfaces = comm.bcast(data, root=0)

    mesh = io4dolfinx.read_mesh(volume, comm, backend="pyvista", backend_args={"dtype": np.float64})
    if mesh.topology.cell_name() != "tetrahedron":
        raise ValueError(f"the volume must be tetrahedral, got {mesh.topology.cell_name()}")
    size = comm.allreduce(float(np.abs(mesh.geometry.x).max(initial=0.0)), op=MPI.MAX)
    tol = max(ROUND_OFF * mean_edge_length(mesh), 4 * FLOAT32_EPS * size)

    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    n_owned = mesh.topology.index_map(tdim - 1).size_local
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    facets = facets[facets < n_owned].astype(np.int32)
    coords = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, tdim - 1, facets)]

    names, matched = _label_facets(coords, surfaces, tol)
    unlabelled = comm.allreduce(int(np.sum(names == "")))
    total = comm.allreduce(len(names))
    if unlabelled:
        raise ValueError(f"boundary facets unlabelled: {unlabelled} of {total}")
    missing = {
        n: len(t) - comm.allreduce(matched[n])
        for n, (_, t) in surfaces.items()
        if len(t) != comm.allreduce(matched[n])
    }
    if missing:
        raise ValueError(f"surface triangles that are not boundary facets of the volume: {missing}")

    markers = {n: (MARKER_ORDER.index(n) + 1, 2) for n in MARKER_ORDER if n in surfaces}
    values = np.array([markers[n][0] for n in names], dtype=np.int32)
    order = np.argsort(facets)
    ffun = dolfinx.mesh.meshtags(mesh, tdim - 1, facets[order], values[order])
    ffun.name = "Facet tags"
    return mesh, ffun, markers
