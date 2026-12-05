"""`save` and `load`: a `Coordinates` result in one file, read back without recomputing.

Everything goes through io4dolfinx. The file holds:

- the mesh (``write_mesh``) and the facet tags under the name ``facet_tags``;
- optionally the regions (`regions.regions`) as cell tags under the name ``regions``, with their
  markers in the attribute ``region_markers``;
- every field (`Coordinates.fields`, under the output names ``tv``, ``tm``, ``ab``, ``rt``,
  ``rtSin``, ``rtCos``, ``bridge``) and every Laplace solution under ``laplace.<key>`` with each
  ``/`` of the key replaced by ``.`` (``laplace.bayer.apex``). A Function stored under two keys
  (CobivecoX's ``ab`` and ``ab_ventricles``) is written once; the keys are restored as the same
  Function;
- the attributes in the group ``cardiac_coordinates``, each a JSON string: ``format``,
  ``method``, ``version``, ``markers``, ``options``, what the class adds
  (`CardiacCoordinates.attributes`; for Cobiveco ``variant``, ``axes`` and ``valve_centres``,
  arrays as ``{"shape", "data"}``, JSON keeps every float64 bit), ``facet_tags`` (the names of
  the extra facet tags a class stores, `CardiacCoordinates.facet_tags`; absent for Cobiveco), and
  ``functions`` (output name or Laplace key -> array name and Lagrange degree), which is how
  `load` finds the arrays.

Backends (by default from the suffix: ``.bp`` ADIOS2, ``.h5`` h5py, any other VTKHDF):

- ``"vtkhdf"``: the functions are point data on the geometry nodes, which ParaView
  opens directly. On a higher-order mesh, a P1 field is interpolated into the geometry's
  Lagrange space for writing and its vertex values are copied back on reading. Values are
  copied, not interpolated, wherever the nodes coincide (vertices; every node for Lagrange of
  the geometry's degree up to 2), so they come back bit for bit; only a Laplace solution of
  degree 3 or more is interpolated (last-bit differences). io4dolfinx's VTKHDF backend cannot
  write attributes, so they are written with its h5py backend into the same HDF5 file, outside
  the ``/VTKHDF`` group (which the VTKHDF specification leaves free for such metadata).
- ``"adios2"`` and ``"h5py"``: the functions are io4dolfinx function checkpoints in their own
  spaces (io4dolfinx cannot write or read point data with these backends); exact.

Every backend reads on any number of ranks, independent of the number the file was written on.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mpi4py import MPI

import dolfinx
import io4dolfinx
import numpy as np

from .result import METHODS, CardiacCoordinates, Coordinates
from .uvc import result as _uvc_result  # noqa: F401  (registers the UVC result class)

__all__ = [
    "BACKENDS",
    "FACET_TAGS",
    "REGIONS",
    "SUFFIX_BACKENDS",
    "backend_from_suffix",
    "save",
    "load",
]

#: backends `save` and `load` accept (each also as io4dolfinx's ``<name>-serial``)
BACKENDS = ("vtkhdf", "adios2", "h5py")
#: backend of `save` and `load` by suffix when none is given (any other suffix: VTKHDF)
SUFFIX_BACKENDS: dict[str, str] = {".bp": "adios2", ".h5": "h5py"}
#: name of the facet tags in the file
FACET_TAGS = "facet_tags"
#: name of the region cell tags in the file
REGIONS = "regions"
#: name of the attribute group
ATTRIBUTES = "cardiac_coordinates"
#: version of the file layout, stored as the ``format`` attribute
FORMAT = 1


def backend_from_suffix(filename: Path | str) -> str:
    """The backend `save` and `load` use for ``filename`` when none is given: ``"adios2"`` for
    ``.bp``, ``"h5py"`` for ``.h5``, else ``"vtkhdf"`` (`SUFFIX_BACKENDS`; case ignored)."""
    return SUFFIX_BACKENDS.get(Path(filename).suffix.lower(), "vtkhdf")


def _check_backend(backend: str) -> str:
    """The io4dolfinx backend for the functions; raises for one that cannot hold the result."""
    if backend.removesuffix("-serial") not in BACKENDS:
        raise ValueError(
            f"Backend {backend!r} cannot write or read everything a Coordinates result holds "
            "(mesh, facet tags, fields and attributes); use VTKHDF ('vtkhdf', the default) or "
            "ADIOS2 ('adios2'), or 'h5py'."
        )
    return backend


def _attribute_backend(backend: str) -> str:
    # io4dolfinx's VTKHDF backend has no attributes; its h5py backend writes them to the same
    # HDF5 file
    if backend.startswith("vtkhdf"):
        return backend.replace("vtkhdf", "h5py")
    return backend


def _point_data(backend: str) -> bool:
    return backend.startswith("vtkhdf")


def _plain(value: Any) -> Any:
    # numpy scalars and arrays a user may have put in the options
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    raise TypeError(f"Cannot store {type(value).__name__} in the attributes (not JSON-able)")


def _encode(value: Any, backend: str) -> str | np.ndarray:
    s = json.dumps(value, default=_plain)
    # io4dolfinx's ADIOS2 backend reads no string attributes; store the UTF-8 bytes
    return np.frombuffer(s.encode(), dtype=np.uint8).copy() if backend.startswith("adios2") else s


def _decode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        value = value.astype(np.uint8).tobytes().decode()
    elif isinstance(value, bytes):
        value = value.decode()
    return json.loads(value)


def _degree(f: dolfinx.fem.Function) -> int:
    return int(f.function_space.element.basix_element.degree)


def _layout(coords: CardiacCoordinates) -> tuple[dict[str, Any], dict[str, dolfinx.fem.Function]]:
    """The ``functions`` attribute (``{"fields": {name: entry}, "laplace": {key: entry}}``, an
    entry ``{"array": name in the file, "degree": Lagrange degree}``) and the Functions to write
    by array name, each once."""
    arrays: dict[str, dolfinx.fem.Function] = {}
    by_id: dict[int, str] = {}

    def entry(f: dolfinx.fem.Function, name: str) -> dict[str, Any]:
        if id(f) not in by_id:
            while name in arrays:  # keys that differ only by "/" versus "."
                name += "_"
            arrays[name] = f
            by_id[id(f)] = name
        return {"array": by_id[id(f)], "degree": _degree(f)}

    layout = {
        "fields": {k: entry(f, k) for k, f in coords.fields().items()},
        "laplace": {
            k: entry(f, "laplace." + k.replace("/", ".")) for k, f in coords.laplace.items()
        },
    }
    return layout, arrays


def save(
    coords: CardiacCoordinates,
    filename: Path | str,
    backend: str | None = None,
    regions: tuple[Any, ...] | None = None,
) -> None:
    """Save ``coords`` to ``filename`` (overwritten), to be read back with `load`. Collective.

    Parameters
    ----------
    coords
        The result of `compute`.
    filename
        The file (``.vtkhdf`` for VTKHDF; ADIOS2 writes a folder, e.g. ``.bp``).
    backend
        ``"vtkhdf"`` (the functions as point data, opens in ParaView), ``"adios2"`` or
        ``"h5py"`` (the functions as io4dolfinx function checkpoints). Default: from the suffix
        (`backend_from_suffix`: ``.bp`` ADIOS2, ``.h5`` h5py, else VTKHDF).
    regions
        Cell tags and markers to store with the result, ``(MeshTags, markers)`` or the triple
        `regions.regions` returns (the list of empty regions is not stored). Default:
        ``coords.regions`` (None: no regions).

    Raises
    ------
    ValueError
        For a backend that cannot write attributes or functions (e.g. ``"pyvista"``).
    """
    filename = Path(filename)
    backend = _check_backend(backend or backend_from_suffix(filename))
    mesh = coords.mesh
    layout, arrays = _layout(coords)

    io4dolfinx.write_mesh(filename, mesh, mode=io4dolfinx.FileMode.write, backend=backend)
    io4dolfinx.write_meshtags(filename, mesh, coords.ffun, meshtag_name=FACET_TAGS, backend=backend)
    extra_tags = coords.facet_tags()
    for name, tags in extra_tags.items():
        io4dolfinx.write_meshtags(filename, mesh, tags, meshtag_name=name, backend=backend)
    if regions is None:
        regions = coords.regions
    if regions is not None:
        region_tags, region_markers = regions[0], regions[1]
        io4dolfinx.write_meshtags(
            filename, mesh, region_tags, meshtag_name=REGIONS, backend=backend
        )
    geometry_space = _geometry_space(mesh) if _point_data(backend) else None
    for name, f in arrays.items():
        if geometry_space is not None:
            io4dolfinx.write_point_data(
                filename,
                _to_geometry_space(f, geometry_space, name),
                time=0.0,
                mode=io4dolfinx.FileMode.append,
                backend_args=None,
                backend=backend,
            )
        else:
            io4dolfinx.write_function(filename, f, name=name, backend=backend)

    attributes = {
        "format": FORMAT,
        "method": coords.method,
        "version": coords.version,
        "markers": {k: [int(t) for t in v] for k, v in coords.markers.items()},
        "options": coords.options,
        "functions": layout,
    }
    if extra_tags:  # Cobiveco's files stay as they were
        attributes["facet_tags"] = sorted(extra_tags)
    attributes.update(coords.attributes())
    if regions is not None:
        attributes["region_markers"] = {k: [int(t) for t in v] for k, v in region_markers.items()}
    abackend = _attribute_backend(backend)
    # io4dolfinx types the values as arrays; its h5py backend stores strings as they are
    encoded: dict[str, Any] = {k: _encode(v, abackend) for k, v in attributes.items()}
    io4dolfinx.write_attributes(filename, mesh.comm, ATTRIBUTES, encoded, backend=abackend)


def _geometry_space(mesh: dolfinx.mesh.Mesh) -> dolfinx.fem.FunctionSpace:
    """Scalar Lagrange space with the mesh's coordinate element (degree and variant): io4dolfinx
    interpolates into its geometry-node space from this one by copying values, exactly."""
    domain = mesh.ufl_domain()
    assert domain is not None
    return dolfinx.fem.functionspace(mesh, domain.ufl_coordinate_element().sub_elements[0])


def _cellwise(src: dolfinx.fem.FunctionSpace, dst: dolfinx.fem.FunctionSpace) -> int | None:
    """Number of leading cell nodes that ``src`` and ``dst`` share in the same order, or None.

    A Lagrange cell lists its vertices first, so a P1 space shares them (4 on a tetrahedron)
    with any Lagrange space. Two Lagrange spaces of the same degree up to 2 share every node (at
    most one node per edge, so no orientation permutations). Copying values through the cell
    dofmaps at those nodes is exact, where interpolating between elements of another Lagrange
    variant leaves last-bit noise.
    """
    ds = int(src.element.basix_element.degree)
    dd = int(dst.element.basix_element.degree)
    if ds == 1 or dd == 1:
        return int(min(src.dofmap.list.shape[1], dst.dofmap.list.shape[1]))
    if ds == dd <= 2:
        return int(src.dofmap.list.shape[1])
    return None


def _transfer(f: dolfinx.fem.Function, g: dolfinx.fem.Function) -> None:
    """``g`` takes the values of ``f`` (Lagrange spaces on the same mesh): copied at the cell
    nodes the spaces share (exact, see `_cellwise`), interpolated at the others."""
    k = _cellwise(f.function_space, g.function_space)
    if k is None or k < g.function_space.dofmap.list.shape[1]:
        g.interpolate(f)
    if k is not None:
        src = f.function_space.dofmap.list[:, :k]
        dst = g.function_space.dofmap.list[:, :k]
        g.x.array[dst.ravel()] = f.x.array[src.ravel()]


def _to_geometry_space(
    f: dolfinx.fem.Function, W: dolfinx.fem.FunctionSpace, name: str
) -> dolfinx.fem.Function:
    w = dolfinx.fem.Function(W, name=name)
    _transfer(f, w)
    return w


def _reader(
    filename: Path, mesh: dolfinx.mesh.Mesh, backend: str
) -> Callable[[str, int], dolfinx.fem.Function]:
    """``read(array, degree)``: the array as a Function in Lagrange of that degree."""
    spaces: dict[int, dolfinx.fem.FunctionSpace] = {}

    def read(array: str, degree: int) -> dolfinx.fem.Function:
        if degree not in spaces:
            spaces[degree] = dolfinx.fem.functionspace(mesh, ("Lagrange", degree))
        f = dolfinx.fem.Function(spaces[degree], name=array)
        if _point_data(backend):
            g = io4dolfinx.read_point_data(filename, array, mesh, time=None, backend=backend)
            _transfer(g, f)
        else:
            io4dolfinx.read_function(filename, f, name=array, backend=backend)
        return f

    return read


def load(
    filename: Path | str, comm: MPI.Comm = MPI.COMM_WORLD, backend: str | None = None
) -> CardiacCoordinates:
    """Load a result written by `save`: the class registered for the file's ``method`` (a
    `Coordinates` for ``"cobiveco"``, which a file without the attribute is), on any number of
    ranks. Collective on ``comm``.

    The mesh is distributed over ``comm`` (independently of the number of ranks it was saved
    on). Fields and Laplace solutions come back in Lagrange of the degree they were saved with
    (P1 for the coordinates), named by their output name (fields) or key (Laplace solutions);
    keys that shared a Function when saved share one again. Regions saved with the result come
    back as ``Coordinates.regions`` (cell tags named ``regions`` and their markers), else None;
    the loaded tags include the ghost cells (`regions.regions` returns owned cells only). The
    options come back through JSON: tuples become lists and non-string keys strings.

    ``backend`` defaults to the one `save` picks for the suffix (`backend_from_suffix`).

    Raises
    ------
    ValueError
        For a backend that cannot read attributes or functions (e.g. ``"pyvista"``), or a file
        not written by `save`, of a file format or a method this version does not know.
    """
    filename = Path(filename)
    backend = _check_backend(backend or backend_from_suffix(filename))
    abackend = _attribute_backend(backend)
    if not filename.exists():
        raise FileNotFoundError(filename)
    try:
        raw = io4dolfinx.read_attributes(filename, comm, ATTRIBUTES, backend=abackend)
    except KeyError as e:  # h5py: no attribute group
        raise ValueError(f"{filename} was not written by cardiac_coordinates.save") from e
    attrs = {k: _decode(v) for k, v in raw.items()}
    fmt = attrs.get("format")
    if fmt is None:
        raise ValueError(f"{filename} was not written by cardiac_coordinates.save")
    if fmt != FORMAT:
        raise ValueError(
            f"{filename} is in file format {fmt}; this version of cardiac-coordinates reads "
            f"format {FORMAT} (a newer format needs a newer cardiac-coordinates)"
        )

    method = attrs.get("method", Coordinates.method)  # files from before UVC have none
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(
            f"{filename} holds the coordinates of method {method!r}; this version reads "
            f"{sorted(METHODS)}"
        )
    # every rank has the same attributes, so every rank raises above before any collective read

    mesh = io4dolfinx.read_mesh(filename, comm, backend=backend)
    ffun = io4dolfinx.read_meshtags(filename, mesh, FACET_TAGS, backend=backend)
    read = _reader(filename, mesh, backend)
    loaded: dict[str, dolfinx.fem.Function] = {}

    def get(entry: dict[str, Any]) -> dolfinx.fem.Function:
        if entry["array"] not in loaded:
            loaded[entry["array"]] = read(entry["array"], int(entry["degree"]))
        return loaded[entry["array"]]

    layout = attrs["functions"]
    fields: dict[str, dolfinx.fem.Function] = {}
    for name, entry in layout["fields"].items():
        fields[name] = get(entry)
        fields[name].name = name
    laplace = {k: get(entry) for k, entry in layout["laplace"].items()}
    for k, f in laplace.items():
        if not any(f is g for g in fields.values()) and f.name.startswith("laplace."):
            f.name = k

    regions = None
    if "region_markers" in attrs:
        region_tags = io4dolfinx.read_meshtags(filename, mesh, REGIONS, backend=backend)
        region_tags.name = REGIONS
        region_markers = {k: (int(v[0]), int(v[1])) for k, v in attrs["region_markers"].items()}
        regions = (region_tags, region_markers)

    cls = METHODS[method]
    tags = {}
    for name in attrs.get("facet_tags", []):
        tags[name] = io4dolfinx.read_meshtags(filename, mesh, name, backend=backend)
        tags[name].name = name
    common = {
        "mesh": mesh,
        "ffun": ffun,
        "markers": {k: tuple(int(t) for t in v) for k, v in attrs["markers"].items()},
        "laplace": laplace,
        "options": attrs["options"],
        "version": attrs["version"],
        "regions": regions,
    }
    return cls.from_file(common, fields, attrs, tags)
