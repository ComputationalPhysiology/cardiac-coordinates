"""Comparison against the authors' ``result.vtu`` (node by node) and error statistics."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np

__all__ = [
    "BANDS",
    "compare_case",
    "coordinates_for_case",
    "error_stats",
    "reference_values",
    "region_stats",
]

# Distance bands in units of the mean edge length h: [lo, hi)
BANDS: tuple[tuple[float, float], ...] = (
    (0.0, 0.25),
    (0.25, 1.0),
    (1.0, 2.0),
    (2.0, 4.0),
    (4.0, np.inf),
)


def reference_values(
    mesh_points: np.ndarray, vtu: Path, names: Sequence[str]
) -> dict[str, np.ndarray]:
    """The point data ``names`` of ``vtu`` at ``mesh_points``, matched node by node (k-d tree).

    Raises
    ------
    AssertionError
        If a node is further than 1e-6 of the mean edge length from its match.
    """
    import pyvista
    from scipy.spatial import cKDTree

    grid = pyvista.read(vtu)
    ref = np.asarray(grid.points, dtype=float)
    edges = grid.extract_all_edges()
    seg = np.asarray(edges.lines).reshape(-1, 3)[:, 1:]
    h = float(np.linalg.norm(ref[seg[:, 0]] - ref[seg[:, 1]], axis=1).mean())
    dist, idx = cKDTree(ref).query(np.asarray(mesh_points, dtype=float))
    assert dist.max() < 1e-6 * h, f"node mismatch: max distance {dist.max():.3e}, h = {h:.3e}"
    return {n: np.asarray(grid.point_data[n], dtype=float)[idx] for n in names}


def _stats(d: np.ndarray) -> dict:
    if d.size == 0:
        return {"n": 0, "median": None, "p95": None, "p99": None, "max": None}
    return {
        "n": int(d.size),
        "median": float(np.median(d)),
        "p95": float(np.percentile(d, 95)),
        "p99": float(np.percentile(d, 99)),
        "max": float(d.max()),
    }


def error_stats(
    ours: np.ndarray,
    theirs: np.ndarray,
    circular: bool = False,
    distance: np.ndarray | None = None,
    h: float | None = None,
) -> dict:
    """Median, 95th, 99th percentile and maximum of ``|ours - theirs|``.

    ``circular`` takes the difference on the unit circle (period 1, for ``rt``). With
    ``distance`` and ``h`` the statistics are also given per band of distance in units of h:
    [0, 1/4), [1/4, 1), [1, 2), [2, 4), [4, inf).
    """
    d = np.abs(np.asarray(ours, dtype=float) - np.asarray(theirs, dtype=float))
    if circular:
        d = d % 1.0
        d = np.minimum(d, 1.0 - d)
    out: dict = {"all": _stats(d)}
    if distance is not None:
        if h is None:
            raise ValueError("h is needed with distance")
        r = np.asarray(distance, dtype=float) / h
        bands = {}
        for lo, hi in BANDS:
            label = f"[{lo:g}h,{hi:g}h)" if np.isfinite(hi) else f"[{lo:g}h,inf)"
            bands[label] = _stats(d[(r >= lo) & (r < hi)])
        out["bands"] = bands
    return out


def coordinates_for_case(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: dict,
    petsc_options: dict | None = None,
    info: dict | None = None,
    cobivecox: bool = True,
    trajectory_petsc_options: dict | None = None,
) -> dict[str, Any]:
    """Our coordinates of a case, gathered on every rank over the owned vertices.

    Returns ``x`` (n, 3), ``h`` (mean edge length), the coordinates ``tv`` and ``tm`` and
    ``septal_x`` (m, 3), the septal vertices. For CobivecoX (all four valves) also ``rt``,
    ``rtSin``, ``rtCos``, ``ab``, ``bridge`` and the internal boundaries ``ridge_x`` (the
    ventricles' ridge) and ``cut_x`` (the bridges' cut faces), computed by `result.compute`.
    ``info`` receives the `cobivecox.cobivecox_coordinates` info. ``cobivecox=False`` stops after
    ``tm``. ``trajectory_petsc_options`` is for the trajectory distances, ``petsc_options`` for
    the other solves (see `solvers`).
    """
    from .markers import boundaries_from_markers, detect_variant
    from .parallel import gather, mean_edge_length
    from .result import _compute
    from .transmural import transmural
    from .transventricular import transventricular

    comm = mesh.comm
    b = boundaries_from_markers(markers)
    variant = detect_variant(b)
    full = variant == "cobivecox" and cobivecox
    steps: dict = {}
    coords = None
    if full:
        coords = _compute(
            mesh,
            ffun,
            markers,
            variant=variant,
            petsc_options=petsc_options,
            trajectory_petsc_options=trajectory_petsc_options,
            info=steps,
        )
        septum, tr = steps["septum"], steps["transmural"]
        V = coords.tv.function_space
    else:
        V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
        septum = transventricular(V, ffun, b, petsc_options)
        tr = transmural(V, ffun, b, septum, variant, petsc_options, trajectory_petsc_options)
    n = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n]

    def owned_x(dofs: np.ndarray) -> np.ndarray:
        return gather(comm, x[dofs[dofs < n]]).reshape(-1, 3)

    out: dict[str, Any] = {
        "x": gather(comm, x),
        "h": mean_edge_length(mesh),
        "tv": gather(comm, septum.tv.x.array[:n]),
        "tm": gather(comm, tr.tm.x.array[:n]),
        "septal_x": owned_x(septum.septal_dofs),
    }
    if coords is None:
        return out
    cinfo = steps["cobivecox"]
    if info is not None:
        info.update(cinfo)
    for k, f in coords.fields().items():
        if k not in ("tv", "tm"):
            out[k] = gather(comm, f.x.array[:n])
    out["ridge_x"] = owned_x(cinfo["ridge_dofs"])
    out["cut_x"] = owned_x(cinfo["cut_dofs"])
    out["n_extrapolated"] = len(owned_x(cinfo["extrapolated_dofs"]))
    return out


#: internal boundaries for the distance bands of `region_stats`
INTERNAL = ("septal_x", "ridge_x", "cut_x")


def region_stats(ours: dict, vtu: Path | str, mesh_h: float) -> dict:
    """Error statistics of the CobivecoX coordinates against the reference ``result.vtu``.

    Regions: ``ventricles`` (ours and theirs ventricle vertices), ``lv_bridge``, ``rv_bridge``
    (ours and theirs on that bridge; the reference's bridge vertices are those with ``ab > 1`` or
    ``rt > 1``, split by its ``tv``). ``label_mismatch`` counts the other vertices. Per region:
    ``rt`` (circular on the ventricles, plain on the bridges), ``rtSin``, ``rtCos``, ``ab``, each
    with bands of the distance to the nearest internal boundary (septum, ridge, cut faces;
    `INTERNAL`), and ``near`` the statistics within 2h of each internal boundary separately.
    """
    from scipy.spatial import cKDTree

    ref = reference_values(ours["x"], Path(vtu), ["rt", "rtSin", "rtCos", "ab", "tv"])
    theirs_bridge = (ref["ab"] > 1.0) | (ref["rt"] > 1.0)
    theirs = np.where(theirs_bridge, np.where(ref["tv"] < 0.5, 1, 2), 0)
    mine = np.rint(ours["bridge"]).astype(int)
    dist = {k: cKDTree(ours[k]).query(ours["x"])[0] for k in INTERNAL}
    nearest = np.min(np.vstack([dist[k] for k in INTERNAL]), axis=0)
    out: dict = {
        "n_nodes": int(len(mine)),
        "n_extrapolated": int(ours.get("n_extrapolated", -1)),
        "label_mismatch": int(np.sum(mine != theirs)),
        "label_mismatch_by": {
            f"ours{a}_theirs{b}": int(np.sum((mine == a) & (theirs == b)))
            for a in (0, 1, 2)
            for b in (0, 1, 2)
            if a != b
        },
    }
    for name, value in (("ventricles", 0), ("lv_bridge", 1), ("rv_bridge", 2)):
        sel = (mine == value) & (theirs == value)
        region: dict = {}
        for k in ("rt", "rtSin", "rtCos", "ab"):
            circ = k == "rt" and value == 0
            st = error_stats(
                ours[k][sel], ref[k][sel], circular=circ, distance=nearest[sel], h=mesh_h
            )
            d = np.abs(ours[k][sel] - ref[k][sel])
            if circ:
                d = np.minimum(d % 1.0, 1.0 - d % 1.0)
            st["near"] = {b: _stats(d[dist[b][sel] < 2 * mesh_h]) for b in INTERNAL}
            region[k] = st
        out[name] = region
    return out


def compare_case(
    zip_path: Path,
    case: str,
    comm: MPI.Comm = MPI.COMM_WORLD,
    folder: Path | None = None,
    petsc_options: dict | None = None,
    cobivecox: bool = True,
    trajectory_petsc_options: dict | None = None,
) -> dict | None:
    """Extract a case, compute our coordinates and compare them with the authors' ``result.vtu``.

    Returns the statistics (``tv_mismatch`` count; ``tm`` stats overall and by distance to the
    septum, with h the mean edge length; ``tm_beyond_2h`` for vertices at least 2h away; for
    CobivecoX ``cobivecox``, see `region_stats`) on rank 0, None on the other ranks.
    ``petsc_options`` and ``trajectory_petsc_options`` as `coordinates_for_case`;
    ``cobivecox=False`` compares ``tv`` and ``tm`` only.
    """
    from scipy.spatial import cKDTree

    from .datasets import extract_case
    from .inputs import from_cobiveco_folder
    from .parallel import mean_edge_length

    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp = comm.bcast(tmp, root=0)
        if comm.rank == 0:
            extract_case(zip_path, case, Path(tmp))
        comm.Barrier()
        case_folder = Path(tmp) / case
        mesh, ffun, markers = from_cobiveco_folder(case_folder, comm)
        h = mean_edge_length(mesh)
        ours = coordinates_for_case(
            mesh,
            ffun,
            markers,
            petsc_options,
            cobivecox=cobivecox,
            trajectory_petsc_options=trajectory_petsc_options,
        )
        stats = None
        if comm.rank == 0:
            ref = reference_values(ours["x"], case_folder / "result.vtu", ["tv", "tm"])
            distance = cKDTree(ours["septal_x"]).query(ours["x"])[0]
            tm_err = np.abs(ours["tm"] - ref["tm"])
            stats = {
                "case": case,
                "n_nodes": int(len(ours["x"])),
                "h": h,
                "tv_mismatch": int(np.sum(ours["tv"] != ref["tv"])),
                "tm": error_stats(ours["tm"], ref["tm"], distance=distance, h=h),
                "tm_beyond_2h": _stats(tm_err[distance >= 2 * h]),
            }
            if "rt" in ours:
                stats["cobivecox"] = region_stats(ours, case_folder / "result.vtu", h)
        comm.Barrier()
    return stats
