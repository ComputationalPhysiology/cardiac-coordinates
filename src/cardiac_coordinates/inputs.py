"""Read meshes: a file io4dolfinx reads (`read`), or a Cobiveco/CobivecoX folder (volume mesh plus
labelled surface files, `from_cobiveco_folder`).

The facet labelling is ported from cardiac-geometriesx 0.23.1 (``labelled.py``: ``label_facets``
and ``check_labels``; ``mesh.from_volume``), MIT licence, same author. Not imported at runtime.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np

from .io import ATTRIBUTES, _decode
from .parallel import mean_edge_length

__all__ = ["SUFFIX_BACKENDS", "from_cobiveco_folder", "infer_backend", "read"]

#: io4dolfinx backend of an input file by its suffix (`read`; other backends must be named)
SUFFIX_BACKENDS: dict[str, str] = {".vtkhdf": "vtkhdf", ".bp": "adios2", ".h5": "h5py"}
#: facet tags names tried after the default ``facet_tags`` (`save`): cardiac-geometriesx's
FALLBACK_TAG_NAMES = ("Facet tags",)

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


def _infer_case(folder: Path) -> str:
    """The case name: the prefix of the folder's only ``*_endo_lv.ply`` file."""
    lv = sorted(folder.glob("*_endo_lv.ply"))
    if len(lv) != 1:
        raise ValueError(f"cannot tell the case: {len(lv)} *_endo_lv.ply files in {folder}")
    return lv[0].name[: -len("_endo_lv.ply")]


def _find_surfaces(folder: Path, case: str | None) -> dict[str, Path]:
    if case is None:
        case = _infer_case(folder)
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
    folder: Path, comm: MPI.Comm = MPI.COMM_WORLD, case: str | None = None
) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.MeshTags, dict[str, tuple[int, int]]]:
    """Read a Cobiveco or CobivecoX case folder: ``(mesh, ffun, markers)``.

    ``case`` defaults to the prefix of the folder's only ``*_endo_lv.ply`` file.
    The volume is ``<case>.vtu`` (else ``result.vtu``), read already distributed with
    io4dolfinx's pyvista backend. Every boundary facet is labelled with the surface
    (``<case>_endo_lv.ply`` -> LV_ENDO, ``endo_rv`` -> RV_ENDO, ``epi_no_base`` or ``epi`` -> EPI,
    ``epi_base`` or ``base`` -> BASE, and ``mv``, ``av``, ``tv``, ``pv``) that has a triangle on
    its three vertices (vertices matched within 1e-6 of the mean edge length, or 4 float32
    epsilons times the max ``|coordinate|`` (the round-off of the PLY files) if larger).

    Raises
    ------
    ValueError
        If boundary facets are unlabelled, labelled twice, or surface triangles match no facet.
    """
    try:
        import pyvista  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "Reading a Cobiveco/CobivecoX folder (.vtu and .ply files) needs pyvista: "
            "pip install cardiac-coordinates[cobiveco-files]"
        ) from e
    import io4dolfinx

    folder = Path(folder)
    if case is None:
        case = _infer_case(folder)
    volume = folder / f"{case}.vtu"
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


def infer_backend(filename: Path | str) -> str:
    """The io4dolfinx backend of ``filename`` from its suffix (`SUFFIX_BACKENDS`).

    Raises
    ------
    ValueError
        For another suffix: name the backend then.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in SUFFIX_BACKENDS:
        raise ValueError(
            f"Cannot tell the io4dolfinx backend of {filename} from its suffix "
            f"({', '.join(f'{k} {v}' for k, v in SUFFIX_BACKENDS.items())}); name it"
        )
    return SUFFIX_BACKENDS[suffix]


def _normalise(markers: Mapping[str, Any], source: str) -> dict[str, tuple[int, int]]:
    """``name -> (tag, dim)``: ``[tag, dim]`` as cardiac-geometriesx, ``[tag]`` a facet marker."""
    if not isinstance(markers, Mapping):
        raise ValueError(f"markers from {source} must map names to [tag, dim], got {markers!r}")
    out: dict[str, tuple[int, int]] = {}
    for name, value in markers.items():
        try:
            vals = [int(v) for v in np.ravel(np.asarray(value))]
        except (TypeError, ValueError):
            vals = []
        if len(vals) == 1:
            vals.append(2)
        if len(vals) != 2:
            raise ValueError(
                f"marker {name!r} from {source} must be [tag, dim] or [tag], got {value!r}"
            )
        out[str(name)] = (vals[0], vals[1])
    return out


def _on_root(comm: MPI.Comm, f: Any) -> Any:
    """``f()`` on rank 0, its result (or its exception, raised) on every rank."""
    result = error = None
    if comm.rank == 0:
        try:
            result = f()
        except Exception as e:
            error = e
    error = comm.bcast(error, root=0)
    if error is not None:
        raise error
    return comm.bcast(result, root=0)


def _json_markers(path: Path, comm: MPI.Comm) -> dict[str, tuple[int, int]]:
    def load() -> Any:
        if not path.is_file():
            raise FileNotFoundError(f"markers file {path} does not exist")
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"markers file {path} is not JSON: {e}") from e

    return _normalise(_on_root(comm, load), str(path))


def _attribute_markers(
    filename: Path, comm: MPI.Comm, backend: str
) -> dict[str, tuple[int, int]] | None:
    """Markers stored in the file: the attribute group ``markers`` (``name -> [tag, dim]``, as
    ``io4dolfinx.write_attributes`` writes it) or the ``markers`` of a file written by `save`."""
    import io4dolfinx

    base = backend.removesuffix("-serial")
    if base not in ("vtkhdf", "adios2", "h5py"):
        return None  # no attributes
    # the VTKHDF backend has no attributes; `save` writes them with the h5py backend
    abackend = backend.replace("vtkhdf", "h5py")
    for group in ("markers", ATTRIBUTES):
        try:
            attrs = io4dolfinx.read_attributes(filename, comm, group, backend=abackend)
        except (KeyError, NotImplementedError):
            continue
        if group == ATTRIBUTES:
            attrs = _decode(attrs["markers"]) if "markers" in attrs else {}
        if attrs:
            return _normalise(attrs, f"the {group!r} attributes of {filename}")
    return None


def read(
    filename: Path | str,
    comm: MPI.Comm = MPI.COMM_WORLD,
    markers: Mapping[str, Sequence[int]] | Path | str | None = None,
    backend: str | None = None,
    meshtags_name: str = "facet_tags",
) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.MeshTags, dict[str, tuple[int, int]]]:
    """Read a mesh with facet tags from a file io4dolfinx reads: ``(mesh, ffun, markers)``.
    Collective on ``comm``.

    Parameters
    ----------
    filename
        The file, e.g. written by `save`, by cardiac-geometriesx (``geometry.bp``,
        ``geometry.h5``) or by io4dolfinx's ``write_mesh`` and ``write_meshtags``.
    comm
        The mesh is distributed over this communicator.
    markers
        ``name -> [tag, dim]`` (or ``[tag]``, a facet marker), or a JSON file holding it. By
        default, the first of: the file's attribute group ``markers`` (as
        ``io4dolfinx.write_attributes`` writes it), the markers of a file written by `save`,
        ``markers_<stem>.json`` next to the file (cardiac-geometriesx's ``save_geometry``) and
        ``markers.json`` next to it (cardiac-geometriesx's ``save_folder``).
    backend
        The io4dolfinx backend; by default from the suffix (`SUFFIX_BACKENDS`: ``.vtkhdf``
        VTKHDF, ``.bp`` ADIOS2, ``.h5`` h5py).
    meshtags_name
        Name of the facet tags in the file. When the default ``facet_tags`` (what `save` writes)
        is not there, ``Facet tags`` (cardiac-geometriesx) is tried.

    Raises
    ------
    FileNotFoundError
        If the file or the markers file does not exist.
    ValueError
        If the backend cannot be told from the suffix, the file has no facet tags of that name,
        or no markers are found or they are malformed.
    """
    import io4dolfinx

    filename = Path(filename)
    _on_root(comm, lambda: _exists(filename))
    backend = backend or infer_backend(filename)

    # markers first: a bad markers argument fails before reading the mesh
    found: dict[str, tuple[int, int]] | None
    if isinstance(markers, str | Path):
        found = _json_markers(Path(markers), comm)
    elif markers is not None:
        found = _normalise(markers, "the markers argument")
    else:
        found = _attribute_markers(filename, comm, backend)
        if found is None:
            beside = [filename.parent / f"markers_{filename.stem}.json"]
            beside.append(filename.parent / "markers.json")
            first = _on_root(comm, lambda: next((p for p in beside if p.is_file()), None))
            if first is None:
                raise ValueError(
                    f"no markers for {filename}: none in its attributes, no "
                    f"{' or '.join(p.name for p in beside)} next to it; give a markers file"
                )
            found = _json_markers(first, comm)

    mesh = io4dolfinx.read_mesh(filename, comm, backend=backend)
    names = [meshtags_name]
    if meshtags_name == "facet_tags":
        names += FALLBACK_TAG_NAMES
    ffun = None
    for name in names:
        try:
            ffun = io4dolfinx.read_meshtags(filename, mesh, name, backend=backend)
            break
        except (KeyError, RuntimeError, ValueError):
            continue
    if ffun is None:
        raise ValueError(f"no facet tags named {' or '.join(map(repr, names))} in {filename}")
    if ffun.dim != mesh.topology.dim - 1:
        raise ValueError(
            f"the tags {name!r} in {filename} have dimension {ffun.dim}, not facets "
            f"({mesh.topology.dim - 1})"
        )
    return mesh, ffun, found


def _exists(filename: Path) -> None:
    if not filename.exists():
        raise FileNotFoundError(f"{filename} does not exist")
