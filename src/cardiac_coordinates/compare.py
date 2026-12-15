"""Comparison against the authors' ``result.vtu`` (node by node) and error statistics."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mpi4py import MPI

import dolfinx
import numpy as np

if TYPE_CHECKING:
    from .uvc import UVC

__all__ = [
    "BANDS",
    "compare_case",
    "coordinates_for_case",
    "error_stats",
    "reference_values",
    "region_stats",
    "uvc_error_stats",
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
    mesh_points: np.ndarray, vtu: Path, names: Sequence[str], h: float | None = None
) -> dict[str, np.ndarray]:
    """The point data ``names`` of ``vtu`` at ``mesh_points``, matched node by node (k-d tree).

    ``h`` is the mean edge length of the mesh; default: that of ``vtu``'s edges (which the file
    must then have: a file of points and point data only, as the ``@uvc`` reference asset, needs
    ``h``).

    Raises
    ------
    AssertionError
        If a node is further than 1e-6 of the mean edge length from its match.
    """
    import pyvista
    from scipy.spatial import cKDTree

    grid = pyvista.read(vtu)
    ref = np.asarray(grid.points, dtype=float)
    if h is None:
        edges = grid.extract_all_edges()
        seg = np.asarray(edges.lines).reshape(-1, 3)[:, 1:]
        h = float(np.linalg.norm(ref[seg[:, 0]] - ref[seg[:, 1]], axis=1).mean())
    dist, idx = cKDTree(ref).query(np.asarray(mesh_points, dtype=float))
    if not dist.max() < 1e-6 * h:
        raise ValueError(f"node mismatch: max distance {dist.max():.3e}, h = {h:.3e}")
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
    result: dict | None = None,
) -> dict[str, Any]:
    """Our coordinates of a case, gathered on every rank over the owned vertices.

    Returns ``x`` (n, 3), ``h`` (mean edge length), the coordinates ``tv`` and ``tm`` and
    ``septal_x`` (m, 3), the septal vertices. For CobivecoX (all four valves) also ``rt``,
    ``rtSin``, ``rtCos``, ``ab``, ``bridge`` and the internal boundaries ``ridge_x`` (the
    ventricles' ridge) and ``cut_x`` (the bridges' cut faces), computed by `result.compute`.
    ``info`` receives the `cobivecox.cobivecox_coordinates` info. ``cobivecox=False`` stops after
    ``tm``. ``trajectory_petsc_options`` is for the trajectory distances, ``petsc_options`` for
    the other solves (see `solvers`). ``result`` receives the `result.Coordinates` under
    ``"coordinates"`` when they are computed (CobivecoX).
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
        if result is not None:
            result["coordinates"] = coords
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
    The reference's bridge ``rt`` and ``ab`` are clipped to [1, 1.5] as ours are;
    ``ref_bridge_clipped`` is the largest change (docs/differences.md).
    """
    from scipy.spatial import cKDTree

    ref = reference_values(ours["x"], Path(vtu), ["rt", "rtSin", "rtCos", "ab", "tv"])
    theirs_bridge = (ref["ab"] > 1.0) | (ref["rt"] > 1.0)
    theirs = np.where(theirs_bridge, np.where(ref["tv"] < 0.5, 1, 2), 0)
    ref_clipped = 0.0
    for k in ("rt", "ab"):
        raw = ref[k][theirs_bridge]
        clipped = np.clip(raw, 1.0, 1.5)
        ref[k][theirs_bridge] = clipped
        ref_clipped = max(ref_clipped, float(np.max(np.abs(raw - clipped), initial=0.0)))
    mine = np.rint(ours["bridge"]).astype(int)
    dist = {k: cKDTree(ours[k]).query(ours["x"])[0] for k in INTERNAL}
    nearest = np.min(np.vstack([dist[k] for k in INTERNAL]), axis=0)
    out: dict = {
        "n_nodes": int(len(mine)),
        "n_extrapolated": int(ours.get("n_extrapolated", -1)),
        "ref_bridge_clipped": ref_clipped,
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


def _rank0(comm: MPI.Comm, f: Any, bcast: bool = False) -> Any:
    """``f()`` on rank 0; an exception there is raised on every rank (so none waits in a later
    collective call). Returns the result on rank 0 (on every rank with ``bcast``), else None."""
    result = error = None
    if comm.rank == 0:
        try:
            result = f()
        except Exception as e:
            error = e
    error = comm.bcast(error, root=0)
    if error is not None:
        raise error
    return comm.bcast(result, root=0) if bcast else result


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
    ``cobivecox=False`` compares ``tv`` and ``tm`` only. The case is extracted to a temporary
    directory in ``folder`` (default: the system's); on more than one node, ``folder`` must be on
    a file system all ranks share. An error on rank 0 (e.g. an unknown case) is raised on every
    rank.
    """
    from scipy.spatial import cKDTree

    from .datasets import extract_case
    from .inputs import from_cobiveco_folder
    from .parallel import mean_edge_length

    # One directory, made by rank 0 and seen by all ranks: with more than one node, ``folder``
    # must be on a shared file system (the default temporary directory is node-local).
    tmp = Path(_rank0(comm, lambda: tempfile.mkdtemp(dir=folder), bcast=True))
    try:
        case_folder = tmp / case
        _rank0(comm, lambda: extract_case(zip_path, case, tmp))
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

        def statistics() -> dict:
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
            return stats

        stats = _rank0(comm, statistics)
    finally:
        comm.Barrier()
        if comm.rank == 0:
            shutil.rmtree(tmp, ignore_errors=True)
        comm.Barrier()  # removed before any rank returns
    return stats


#: UVC field -> (our field, the field of ``@uvc``'s result.vtu, circular)
UVC_FIELDS = {
    "nu": ("nu", "tv", False),
    "z": ("z", "ab", False),
    "rho": ("rho", "tm", False),
    "phi": ("phi", "rt", True),
}


#: error levels counted per field by `uvc_error_stats` (``n_above``)
UVC_THRESHOLDS = (1e-4, 1e-3, 1e-2, 1e-1)

#: per field, the error above which a vertex is listed in ``outliers`` (at most 50, largest first)
UVC_OUTLIER_LEVEL = {"nu": 0.5, "z": 1e-3, "rho": 1e-2, "phi": 0.1}


def uvc_error_stats(ours: UVC, result_vtu: Path | str, h: float) -> dict:
    """Error statistics of our `uvc.UVC` against the ``result.vtu`` of Cobiveco's ``@uvc``
    (collective; the statistics are returned on every rank).

    Per field (``nu``, ``z``, ``rho``, ``phi``; ``@uvc``'s ``tv``, ``ab``, ``tm``, ``rt``) the
    statistics of ``|ours - theirs|`` as `error_stats`, over all vertices (``all``) and by band of
    the distance to the septum (``bands``, the vertices of the RV septum facets, in units of h:
    [0, 1/4), [1/4, 1), [1, 2), [2, 4), [4, inf)) and to the apex (``apex_bands``). ``nu`` is
    compared as -1 (LV) / +1 (RV), ``@uvc``'s ``tv`` (0, 1) being mapped; ``rho`` with ``@uvc``'s
    clipped to [0, 1] as ours is; ``phi`` as the angle
    difference wrapped to [-pi, pi]. ``phi_lv`` and ``phi_rv`` are ``phi`` on the vertices of
    each side (by our ``nu``). Each field also has ``n_above``: the number of vertices with an
    error above 1e-4, 1e-3, 1e-2 and 1e-1, ``outliers``: the vertices (at most 50) above 1e-3 (z),
    1e-2 (rho), 0.1 (phi) with their error and distances to the septum and apex in h, and
    ``max_at``: the position of its largest error (``x``, ours, theirs, the distances to the septum
    and the apex in h). Vertices where either code gives NaN are left out of the statistics and
    counted in ``n_nan`` (per field). Also
    ``n_nodes``, ``nu_mismatch`` (the vertices with another side), ``h``, and the largest change by
    the clipping of rho: ``rho_clipped`` (ours), ``rho_clipped_uvc`` and, below 0 only,
    ``rho_clipped_uvc_below``.

    ``h`` is the mean edge length (`parallel.mean_edge_length`); the vertices of ``result_vtu``
    must be those of the mesh (`reference_values`); the file needs the points and the point data
    ``tv``, ``tm``, ``ab``, ``rt`` only.
    """
    import dolfinx
    from scipy.spatial import cKDTree

    from .parallel import gather

    mesh = ours.mesh
    comm = mesh.comm
    V = ours.z.function_space
    n = V.dofmap.index_map.size_local
    x = gather(comm, V.tabulate_dof_coordinates()[:n]).reshape(-1, 3)
    mine = {k: gather(comm, getattr(ours, f).x.array[:n]) for k, (f, _, _) in UVC_FIELDS.items()}
    fdim = mesh.topology.dim - 1
    facets = np.unique(np.asarray(ours.septum_facets, dtype=np.int32))
    verts = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, fdim, facets)]
    septal = gather(comm, verts.reshape(-1, 3))

    ref = reference_values(x, Path(result_vtu), [t for _, t, _ in UVC_FIELDS.values()], h)
    theirs = {k: ref[t] for k, (_, t, _) in UVC_FIELDS.items()}
    theirs["nu"] = np.where(ref["tv"] > 0.5, 1.0, -1.0)
    # ours is clipped to [0, 1] (``info["rho_clipped"]``), ``@uvc``'s is not
    raw = np.asarray(theirs["rho"], dtype=float)
    theirs["rho"] = np.clip(raw, 0.0, 1.0)
    excursion = np.abs(raw - theirs["rho"])

    d_septum = cKDTree(septal).query(x)[0] if len(septal) else np.full(len(x), np.inf)
    d_apex = np.linalg.norm(x - np.asarray(ours.apex, dtype=float), axis=1)

    def stats(d: np.ndarray, mask: np.ndarray | None = None, level: float = 1.0) -> dict:
        """Statistics of the finite errors ``d`` (a NaN of ``@uvc``'s is counted, not compared)."""
        keep = np.isfinite(d) if mask is None else (mask & np.isfinite(d))
        d, ds, da, xs = d[keep], d_septum[keep], d_apex[keep], x[keep]
        out = error_stats(d, np.zeros_like(d), distance=ds, h=h)
        out["apex_bands"] = error_stats(d, np.zeros_like(d), distance=da, h=h)["bands"]
        out["n_above"] = {f"{t:g}": int(np.sum(d > t)) for t in UVC_THRESHOLDS}
        worst = np.argsort(-d)[:50]
        out["outliers"] = [
            {
                "error": float(d[i]),
                "distance_septum_h": float(ds[i] / h),
                "distance_apex_h": float(da[i] / h),
            }
            for i in worst
            if d[i] > level
        ]
        if d.size:
            i = int(np.argmax(d))
            out["max_at"] = {
                "x": [float(v) for v in xs[i]],
                "distance_septum_h": float(ds[i] / h),
                "distance_apex_h": float(da[i] / h),
            }
        return out

    out: dict[str, Any] = {
        "n_nodes": int(len(x)),
        "h": float(h),
        "nu_mismatch": int(np.sum(mine["nu"] != theirs["nu"])),
        "rho_clipped": ours.info.get("rho_clipped"),
        "rho_clipped_uvc": float(np.nanmax(excursion, initial=0.0)),
        "rho_clipped_uvc_below": float(np.nanmax(-raw, initial=0.0)),
    }
    diffs = {}
    for k, (_, _, circular) in UVC_FIELDS.items():
        d = mine[k] - theirs[k]
        if circular:
            d = (d + np.pi) % (2 * np.pi) - np.pi
        diffs[k] = np.abs(d)
        out[k] = stats(diffs[k], None, UVC_OUTLIER_LEVEL[k])
        out[k]["n_nan"] = int(np.sum(~np.isfinite(diffs[k])))
        if k != "nu" and "max_at" in out[k]:
            i = int(np.nanargmax(diffs[k]))
            out[k]["max_at"].update(ours=float(mine[k][i]), theirs=float(theirs[k][i]))
    for name, side in (("phi_lv", mine["nu"] < 0), ("phi_rv", mine["nu"] > 0)):
        out[name] = stats(diffs["phi"], side, UVC_OUTLIER_LEVEL["phi"])
    return out
