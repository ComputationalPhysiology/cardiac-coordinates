"""Comparison against the authors' ``result.vtu`` (node by node) and error statistics."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np

__all__ = [
    "BANDS",
    "compare_case",
    "coordinates_for_case",
    "error_stats",
    "reference_values",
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
    mesh: dolfinx.mesh.Mesh, ffun: dolfinx.mesh.MeshTags, markers: dict
) -> dict[str, np.ndarray]:
    """Our coordinates of a case, gathered on every rank over the owned vertices.

    Returns ``x`` (n, 3), the coordinates ``tv`` and ``tm`` and ``septal_x`` (m, 3), the septal
    vertices. This is the one place to switch to the full ``compute()`` (Task 13).
    """
    from .markers import boundaries_from_markers, detect_variant
    from .parallel import gather
    from .transmural import transmural
    from .transventricular import transventricular

    b = boundaries_from_markers(markers)
    variant = detect_variant(b)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    septum = transventricular(V, ffun, b)
    tm = transmural(V, ffun, b, septum, variant).tm
    n = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n]
    sept = septum.septal_dofs[septum.septal_dofs < n]
    return {
        "x": gather(mesh.comm, x),
        "tv": gather(mesh.comm, septum.tv.x.array[:n]),
        "tm": gather(mesh.comm, tm.x.array[:n]),
        "septal_x": gather(mesh.comm, x[sept]),
    }


def compare_case(
    zip_path: Path, case: str, comm: MPI.Comm = MPI.COMM_WORLD, folder: Path | None = None
) -> dict | None:
    """Extract a case, compute our coordinates and compare them with the authors' ``result.vtu``.

    Returns the statistics (``tv_mismatch`` count; ``tm`` stats overall and by distance to the
    septum, with h the mean edge length; ``tm_beyond_2h`` for vertices at least 2h away) on rank 0, None on the
    other ranks.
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
        ours = coordinates_for_case(mesh, ffun, markers)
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
        comm.Barrier()
    return stats
