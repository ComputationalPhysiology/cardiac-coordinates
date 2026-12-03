# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), createGraphandSplitMesh.m.
# Also functions/calculateValveReferenceVector_update.m, calculatePointsAligningWithRotatedVector.m,
# createValveCenterConnectingVectors.m, projectSurOnToPlane.m, AxelRot.m, createGraphFromStruct.m,
# findPointInGraph.m, filterGlobalIndicesEndo.m, mapGlobalIndexToGraphIndex.m,
# findMatchingPointinEpi.m, defineBridgesShortestPath.m and utilities/inputPreparation/SplitMesh.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
"""CobivecoX intervalvular bridges: the parts of the wall between the inflow and the outflow valve
of each ventricle (LV: mitral-aortic, RV: tricuspid-pulmonary), cut off from the ventricles.

Steps (``createGraphandSplitMesh.m`` at v1.1.1):

1. Valve centres (centre of area) and normals (last principal component, oriented along the long
   axis). On each valve, the reference point is the one whose vector from the centre, projected
   onto the partner valve's plane, points most nearly at the partner's centre. Its vector in the
   valve's own plane is rotated about the valve normal by ``ROTATIONS`` (MV, AV, PV +-70 degrees,
   TV +75/-20); the valve points best aligned with the two rotated vectors are the start points.
2. Shortest paths (Dijkstra, Euclidean edge lengths) on the boundary-surface graph restricted to the
   vertices of one ventricle (rounded ``tv``) that are neither epicardial (EPI, BASE) nor inside the
   septal volume: MV(-70) -> AV(+70) and MV(+70) -> AV(-70); TV(+75) -> PV(-70) and TV(-20) ->
   PV(+70).
3. Each path plus the nearest epicardial vertex of each of its points is fitted by a surface
   ``z = f(x, y)`` (MATLAB ``fit(..., 'cubicinterp')``: here a Clough-Tocher interpolant with
   locally estimated gradients, see `fit_surface`).
   The mesh vertices of the ventricle within 1 mm of the surface sampled at the vertices' (x, y)
   form a band; the cells without a band vertex fall into connected parts; everything but the
   largest part, plus the band, is the bridge; every cell with a bridge vertex is a bridge cell
   (the RV cut first, the LV cut overwrites).

MATLAB (v1.1.1) does not remesh here: ``SplitMesh.m`` thresholds the original cells, so the
staircase cut is the code's own. All work runs on data gathered on every rank and put in a
canonical (coordinate-sorted) order, so every rank and every partition gives the same labels.

The two cuts are independent: `split_bridge` cuts one ventricle (the LV from MV and AV only, the
RV from TV and PV only), also on a mesh of one ventricle (UVC's LV valve bridge,
`uvc.bridges`); `split_bridges` makes both cuts on the same gathered data, in MATLAB's order
(all start points, then the paths), and gives the same result as before the split into
`split_bridge` (bit for bit on the ten CobivecoX cases).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import dolfinx
import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .axes import HeartAxes, _last_principal_component, center_of_area, pca_surface_normal
from .markers import Boundaries
from .parallel import dof_coordinates, gather, global_dofs, mean_edge_length
from .surfaces import boundary_surface
from .transmural import ridge_laplace as _ridge_laplace
from .transventricular import Septum, boundary_dofs

__all__ = [
    "LV_BRIDGE",
    "MM_PER_EDGE",
    "ROTATIONS",
    "RV_BRIDGE",
    "Bridge",
    "BridgePathError",
    "Bridges",
    "axel_rot",
    "cut_off",
    "find_points_in_graph",
    "fit_surface",
    "shortest_path",
    "split_bridge",
    "split_bridges",
    "valve_geometry",
]

#: ``cell_label`` values
LV_BRIDGE = 1
RV_BRIDGE = 2

#: Rotation of each valve's reference vector about its normal (degrees): (start "80", "Min80")
ROTATIONS: dict[str, tuple[float, float]] = {
    "mv": (70.0, -70.0),
    "av": (70.0, -70.0),
    "tv": (75.0, -20.0),
    "pv": (70.0, -70.0),
}
#: The valve whose plane and centre define each valve's reference point
#: (``calculateValveReferenceVector_update(o.surMv, normalSurAv, centerAv)`` etc.)
PARTNER = {"mv": "av", "av": "mv", "tv": "pv", "pv": "tv"}

#: The code's absolute lengths (millimetres) are converted to units of the mean edge length h with
#: the reference meshes' h (1.27 to 1.29 mm on all ten CobivecoX cases), so the port is scale-free.
MM_PER_EDGE = 1.275
#: ``rangesearch(..., 1.0)`` in ``defineBridgesShortestPath.m`` (mm)
BAND_RADIUS_MM = 1.0
#: ``findPointInGraph.m``: ``ismembertol`` tolerance 0.1, +0.2 per try, 7 tries (mm)
FIND_TOL_MM = 0.1
FIND_STEP_MM = 0.2
FIND_TRIES = 7

#: what to do when a bridge path cannot be found (`BridgePathError`)
REMEDY = "The mesh is likely too coarse or irregular near the valves; refine or re-mesh it."
#: the paths of each bridge (`split_bridges`), as in ``createGraphandSplitMesh.m``
PATHS = {
    "lv_1": "LV bridge path MV(-70) -> AV(+70)",
    "lv_2": "LV bridge path MV(+70) -> AV(-70)",
    "rv_1": "RV bridge path TV(+75) -> PV(-70)",
    "rv_2": "RV bridge path TV(-20) -> PV(+70)",
}
#: the ends of each path: (valve, i) with i the start point of ``ROTATIONS[valve][i]``
PATH_ENDS = {
    "lv_1": (("mv", 1), ("av", 0)),
    "lv_2": (("mv", 0), ("av", 1)),
    "rv_1": (("tv", 0), ("pv", 1)),
    "rv_2": (("tv", 1), ("pv", 0)),
}
#: the inflow and outflow valve of each ventricle's bridge
VENTRICLE_VALVES = {"lv": ("mv", "av"), "rv": ("tv", "pv")}
#: the rounded transventricular value of each ventricle (``tv``)
SIDE_TV = {"lv": 0.0, "rv": 1.0}


class BridgePathError(ValueError):
    """No start vertex or no path for an intervalvular bridge (CobivecoX, `split_bridges`).

    The start search (``findPointInGraph.m``) and the shortest paths are ported with the code's
    tolerances; on a mesh that is coarse or irregular near the valves they can find no endocardial
    vertex near a start point, or no path between the start vertices. Refining or re-meshing helps.
    Raised on every rank together (the search runs on data gathered on every rank).
    """


@dataclass(frozen=True)
class Bridges:
    """CobivecoX bridges.

    - ``cell_label``: per local cell (owned and ghost), int8: 0 ventricles, 1 LV bridge
      (`LV_BRIDGE`), 2 RV bridge (`RV_BRIDGE`). MATLAB's ``RegionIdVentricle`` uses 2 for the LV
      and 1 for the RV.
    - ``valve_centres``, ``valve_normals``: per valve (``mv``, ``av``, ``tv``, ``pv``), the centre
      of area and the unit normal (oriented along the long axis).
    - ``planes``: per cut (``lv_1``, ``lv_2``, ``rv_1``, ``rv_2``), the mean point and the unit
      normal (least principal direction) of the fitted path points. Information only: the cut is the
      fitted surface ``z = f(x, y)``, not a plane (MATLAB's normals are not used either).
    - ``boundary_dofs``: local dofs (owned and ghost) of
      ``lv_bridge``/``rv_bridge``: the cut-off vertices (MATLAB ``pointData.RegionIdVentricle``,
      2/1, the LV overwriting), where CobivecoX puts the bridge values (``ab > 1``);
      ``lv_cells``/``rv_cells``: all vertices of the LV/RV bridge cells; ``lv_interface``/
      ``rv_interface``: vertices of LV/RV bridge cells that are also on a ventricle cell.
    """

    cell_label: np.ndarray
    valve_centres: dict[str, np.ndarray]
    valve_normals: dict[str, np.ndarray]
    planes: dict[str, tuple[np.ndarray, np.ndarray]]
    boundary_dofs: dict[str, np.ndarray]


# --- valve geometry (pure numpy) ---------------------------------------------------------------


def axel_rot(v: np.ndarray, deg: float, u: np.ndarray) -> np.ndarray:
    """Rotate ``v`` by ``deg`` degrees about the axis ``u`` through the origin, right-handed
    (``AxelRot.m``: ``v cos + (u x v) sin + (u . v)(1 - cos) u``)."""
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)
    v = np.asarray(v, dtype=float)
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return v * c + np.cross(u, v) * s + float(u @ v) * (1 - c) * u


def _angles(vectors: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """``atan2(norm(cross(v, ref)), dot(v, ref))`` per row (0 for a zero vector)."""
    return np.arctan2(np.linalg.norm(np.cross(vectors, ref), axis=1), vectors @ ref)


def _reference_index(
    points: np.ndarray, triangles: np.ndarray, normal: np.ndarray, centre: np.ndarray
) -> int:
    """``calculateValveReferenceVector_update.m``: the point whose vector from the surface's centre,
    both projected onto the plane through ``centre`` with ``normal``, has the smallest angle to the
    vector from the projected centre to ``centre``."""
    own = center_of_area(points, triangles)
    projected = points + ((centre - points) @ normal)[:, None] * normal
    projected_centre = own + float((centre - own) @ normal) * normal
    return int(np.argmin(np.abs(_angles(projected - projected_centre, centre - projected_centre))))


def _in_plane_vectors(points: np.ndarray, triangles: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """``projectSurOnToPlane.m``: vectors from the centre to the points projected onto the plane
    through the centre with ``normal``."""
    centre = center_of_area(points, triangles)
    projected = points + ((centre - points) @ normal)[:, None] * normal
    return projected - centre


def valve_geometry(
    valves: Mapping[str, tuple[np.ndarray, np.ndarray]], long_axis: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Centres, normals and the two start points of each valve.

    ``valves`` maps ``mv``, ``av``, ``tv``, ``pv`` to ``(points, triangles)``. Returns
    ``(centres, normals, starts)`` with ``starts[k] = (point for ROTATIONS[k][0], point for
    ROTATIONS[k][1])``, points of the valve surface (``calculatePointsAligningWithRotatedVector.m``:
    smallest angle between the in-plane vectors and the rotated reference vector).
    """
    surf = {k: (np.asarray(p, dtype=float), np.asarray(t)) for k, (p, t) in valves.items()}
    centres = {k: center_of_area(p, t) for k, (p, t) in surf.items()}
    normals = {k: pca_surface_normal(p, t, long_axis) for k, (p, t) in surf.items()}
    starts = {}
    for k, (p, t) in surf.items():
        idx = _reference_index(p, t, normals[PARTNER[k]], centres[PARTNER[k]])
        vectors = _in_plane_vectors(p, t, normals[k])
        ref = vectors[idx]
        pts = []
        for deg in ROTATIONS[k]:
            rotated = axel_rot(ref, deg, normals[k])
            pts.append(p[int(np.argmin(np.abs(_angles(vectors, rotated))))])
        starts[k] = (pts[0], pts[1])
    return centres, normals, starts


# --- graph -------------------------------------------------------------------------------------


def find_points_in_graph(
    points: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    excluded: np.ndarray,
    tol: float,
    step: float,
    tries: int = FIND_TRIES,
) -> tuple[int, int]:
    """``findPointInGraph.m``: indices of the graph vertices matching ``p1`` and ``p2``.

    A vertex matches when it is not ``excluded`` and lies in the box ``|x - p|_inf <= tol``
    (``ismembertol(..., 'ByRows', true, 'DataScale', 1)``); the tolerance grows by ``step`` up to
    ``tries`` times and is not reset between the two points (as in MATLAB). MATLAB takes the first
    match in its vertex order; here the nearest match (then the lowest index). Raises
    `BridgePathError` when a point has no match.
    """
    points = np.asarray(points, dtype=float)
    allowed = ~np.asarray(excluded, dtype=bool)
    out = []
    for p in (p1, p2):
        for i in range(tries):
            cand = np.flatnonzero(allowed & np.all(np.abs(points - p) <= tol, axis=1))
            if cand.size:
                d = np.linalg.norm(points[cand] - p, axis=1)
                out.append(int(cand[np.argmin(d)]))
                break
            if i < tries - 1:
                tol += step
        else:
            raise BridgePathError(
                f"no graph vertex within {tol:g} of the start point {np.asarray(p)} "
                f"(after {tries} tries)"
            )
    return out[0], out[1]


def _edges(triangles: np.ndarray) -> np.ndarray:
    """Unique edges (sorted pairs) of a triangle list (``vtkExtractEdges``)."""
    t = np.asarray(triangles, dtype=np.int64)
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def shortest_path(
    points: np.ndarray, triangles: np.ndarray, nodes: np.ndarray, source: int, target: int
) -> np.ndarray:
    """Vertices of the shortest path from ``source`` to ``target`` along the triangle edges between
    ``nodes`` (bool per point), weighted by Euclidean length (MATLAB ``graph``, ``subgraph``,
    ``shortestpath``). Raises `BridgePathError` when there is no path."""
    points = np.asarray(points, dtype=float)
    nodes = np.asarray(nodes, dtype=bool)
    e = _edges(triangles)
    e = e[nodes[e[:, 0]] & nodes[e[:, 1]]]
    w = np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1)
    n = len(points)
    graph = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    dist, pred = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
    if not np.isfinite(dist[target]):
        raise BridgePathError(f"no path between graph vertices {source} and {target}")
    path = [target]
    while path[-1] != source:
        path.append(int(pred[path[-1]]))
    return np.asarray(path[::-1], dtype=np.int64)


# --- cut ---------------------------------------------------------------------------------------


def fit_surface(points: np.ndarray):
    """``fit([x, y], z, 'cubicinterp')``: a C1 piecewise-cubic interpolant ``z = f(x, y)`` on the
    Delaunay triangulation of the (x, y) points (NaN outside their convex hull). Points with equal
    (x, y) are merged with the mean z, as ``fit`` does.

    The element is Clough-Tocher (scipy), but with the vertex gradients estimated locally from the
    area-weighted mean normal of the vertex's triangles (MATLAB's triangle-based cubic, after
    Watson 1994, estimates them locally too). scipy's own global (minimum-curvature) estimate
    overshoots on the long thin triangles of a path ribbon, and the overshoot cuts into distant
    tissue; see docs/differences.md.
    """
    points = np.asarray(points, dtype=float)
    xy, inverse = np.unique(points[:, :2], axis=0, return_inverse=True)
    inverse = inverse.ravel()
    z = np.bincount(inverse, weights=points[:, 2]) / np.bincount(inverse)
    interp = CloughTocher2DInterpolator(xy, z)
    tri = interp.tri.simplices
    p = np.c_[xy, z]
    normals = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    normals *= np.where(normals[:, 2:3] < 0, -1.0, 1.0)  # upwards (Delaunay: n_z > 0 anyway)
    acc = np.zeros((len(xy), 3))
    for k in range(3):
        np.add.at(acc, tri[:, k], normals)
    grad = -acc[:, :2] / acc[:, 2:3]
    if getattr(interp, "grad", None) is None or np.shape(interp.grad) != (len(xy), 1, 2):
        raise RuntimeError("scipy's CloughTocher2DInterpolator no longer exposes .grad")
    interp.grad = np.ascontiguousarray(grad[:, None, :])

    def f(x, y):
        return interp(np.asarray(x, dtype=float), np.asarray(y, dtype=float))

    return f


def _band(points: np.ndarray, surface_points: np.ndarray, radius: float) -> np.ndarray:
    """``fit`` + ``rangesearch``: vertices within ``radius`` of the fitted surface sampled at the
    vertices' own (x, y)."""
    f = fit_surface(surface_points)
    z = f(points[:, 0], points[:, 1])
    sample = np.c_[points[:, :2], z][np.isfinite(z)]
    if sample.size == 0:
        return np.zeros(len(points), dtype=bool)
    d, _ = cKDTree(sample).query(points, distance_upper_bound=radius)
    return d <= radius


def cut_off(points: np.ndarray, cells: np.ndarray, band: np.ndarray) -> np.ndarray:
    """The vertices cut off by ``band`` (``defineBridgesShortestPath.m``), bool per point.

    The cells without a band vertex (``vtkThreshold`` of the band indicator, all points in range)
    are split into parts connected through shared vertices (``vtkConnectivityFilter``). The largest
    part (by vertex count) is the ventricle; the band and the vertices whose nearest vertex of the
    kept cells lies in another part are cut off (``vtkArrayMapperNearestNeighbor``). MATLAB takes
    the part holding the first cell as the ventricle when it is larger than the second part (the
    usual case) and otherwise only the first part as the bridge; here the rule does not depend on
    the numbering.
    """
    points = np.asarray(points, dtype=float)
    cells = np.asarray(cells, dtype=np.int64)
    band = np.asarray(band, dtype=bool)
    n = len(points)
    kept = cells[~band[cells].any(axis=1)]
    used = np.zeros(n, dtype=bool)
    used[kept] = True
    k = kept.shape[1]
    rows = np.repeat(kept[:, 0], k - 1)
    cols = kept[:, 1:].ravel()
    graph = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    counts = np.bincount(comp[used], minlength=comp.max() + 1)
    if np.count_nonzero(counts) < 2:
        raise ValueError("the band does not cut the mesh into two or more parts")
    vent = int(np.argmax(counts))
    out = band.copy()
    out[used] |= comp[used] != vent
    rest = np.flatnonzero(~used)
    if rest.size:
        ui = np.flatnonzero(used)
        _, j = cKDTree(points[ui]).query(points[rest])
        out[rest] |= comp[ui[j]] != vent
    return out


# --- driver ------------------------------------------------------------------------------------


def _canonical_surface(surf, canon: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A gathered surface with points in canonical order and sorted triangles (so sums run in the
    same order on every partition)."""
    c = canon[surf.dofs_global]
    order = np.argsort(c)
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    tri = np.sort(rank[surf.triangles], axis=1)
    tri = tri[np.lexsort(tri.T[::-1])]
    return x[c[order]], tri


@dataclass(frozen=True)
class _Graph:
    """The data of the cut, gathered on every rank in canonical order (sorted by the exact input
    coordinates): ``x`` the vertices, ``canon`` the canonical id per global dof, ``local`` per
    local dof (owned and ghost), ``cells`` the owned cells of all ranks and ``cell_canon`` the
    local cells (owned and ghost) as canonical ids, ``tv`` per vertex, ``nodes`` the path-graph
    candidates (surface vertices neither epicardial nor in the septal volume, either ventricle),
    ``surf_tri`` the boundary-surface triangles, ``epi_idx``/``epi_tree`` the epicardial vertices,
    ``mm`` one code millimetre in mesh units."""

    x: np.ndarray
    canon: np.ndarray
    local: np.ndarray
    cells: np.ndarray
    cell_canon: np.ndarray
    tv: np.ndarray
    nodes: np.ndarray
    surf_tri: np.ndarray
    epi_idx: np.ndarray
    epi_tree: cKDTree
    mm: float


def _gather_graph(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    tags: list[int],
    tv: np.ndarray,
    sept: np.ndarray,
    epi: np.ndarray,
) -> _Graph:
    """`_Graph` from per-local-dof ``tv`` (0 LV, 1 RV), ``sept`` and ``epi`` (bool) and the facet
    ``tags`` of the boundary surface. Collective."""
    mesh = V.mesh
    comm = mesh.comm
    tdim = mesh.topology.dim
    mm = mean_edge_length(mesh) / MM_PER_EDGE  # one code millimetre in mesh units

    # gather the owned vertices; canonical order = sorted by the exact input coordinates (the
    # last bits of tabulate_dof_coordinates depend on the partition, and the order breaks the ties
    # of the start search, Dijkstra, the band and the largest part)
    n = V.dofmap.index_map.size_local
    g = global_dofs(V)
    x_all = gather(comm, dof_coordinates(V)[:n].reshape(-1, 3))
    g_all = gather(comm, g[:n].astype(np.int64))
    order = np.lexsort(x_all.T[::-1])
    x = x_all[order]
    canon = np.empty(V.dofmap.index_map.size_global, dtype=np.int64)
    canon[g_all[order]] = np.arange(order.size)
    tv_c = np.empty(order.size)
    tv_c[canon[g_all]] = gather(comm, tv[:n])
    sept_c = np.zeros(order.size, dtype=bool)
    sept_c[canon[g_all]] = gather(comm, sept[:n])
    epi_c = np.zeros(order.size, dtype=bool)
    epi_c[canon[g_all]] = gather(comm, epi[:n])

    n_cells = mesh.topology.index_map(tdim).size_local
    cells = gather(comm, canon[g[V.dofmap.list[:n_cells]]].reshape(-1, V.dofmap.list.shape[1]))

    surface = boundary_surface(V, ffun, tags)
    surf_tri = canon[surface.dofs_global][surface.triangles]
    on_surface = np.zeros(order.size, dtype=bool)
    on_surface[canon[surface.dofs_global]] = True

    epi_idx = np.flatnonzero(epi_c)
    return _Graph(
        x=x,
        canon=canon,
        local=canon[g],
        cells=cells,
        cell_canon=canon[g[V.dofmap.list]],
        tv=tv_c,
        # filterGlobalIndicesEndo.m (with the ventricle, `_nodes`): no septal volume, no epicardium
        nodes=on_surface & ~sept_c & ~epi_c,
        surf_tri=surf_tri,
        epi_idx=epi_idx,
        epi_tree=cKDTree(x[epi_idx]),
        mm=mm,
    )


def _nodes(G: _Graph, side: str) -> np.ndarray:
    """The path-graph vertices of one ventricle (``filterGlobalIndicesEndo.m``)."""
    return G.nodes & (G.tv == SIDE_TV[side])


def _failed(G: _Graph, what: str, err: BridgePathError) -> BridgePathError:
    # the same data on every rank: every rank raises the same error
    h = MM_PER_EDGE * G.mm
    return BridgePathError(f"{what}: {err}; mean edge length h = {h:g}. {REMEDY}")


def _start(
    G: _Graph, starts: dict[str, tuple[np.ndarray, np.ndarray]], k: str, side: str
) -> tuple[int, int]:
    """The graph vertices of the two start points of valve ``k`` (``findPointInGraph.m``)."""
    p1, p2 = starts[k]
    try:
        return find_points_in_graph(
            G.x, p1, p2, ~_nodes(G, side), FIND_TOL_MM * G.mm, FIND_STEP_MM * G.mm
        )
    except BridgePathError as err:
        what = f"{side.upper()} bridge, start points on the {k.upper()}"
        raise _failed(G, what, err) from None


def _path(G: _Graph, key: str, source: int, target: int) -> np.ndarray:
    """The shortest path of cut ``key`` (`PATHS`) between two graph vertices."""
    try:
        return shortest_path(G.x, G.surf_tri, _nodes(G, key[:2]), source, target)
    except BridgePathError as err:
        raise _failed(G, PATHS[key], err) from None


def _paths(G: _Graph, side: str, s: dict[str, tuple[int, int]]) -> dict[str, np.ndarray]:
    """The two paths of one ventricle from the start vertices ``s`` (per valve, `_start`)."""
    out = {}
    for key in (f"{side}_1", f"{side}_2"):
        (k0, i0), (k1, i1) = PATH_ENDS[key]
        out[key] = _path(G, key, s[k0][i0], s[k1][i1])
    return out


def _cut(
    G: _Graph, side: str, paths: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """The vertices cut off for one ventricle (bool per canonical vertex) and its two planes."""
    band = np.zeros(G.x.shape[0], dtype=bool)
    planes = {}
    for key in (f"{side}_1", f"{side}_2"):
        path = paths[key]
        # findMatchingPointinEpi.m: the nearest epicardial vertex of each path vertex
        ids = np.concatenate([path, G.epi_idx[G.epi_tree.query(G.x[path])[1]]])
        pts = G.x[ids]
        band |= _band(G.x, pts, BAND_RADIUS_MM * G.mm)
        normal = _last_principal_component(pts, np.ones(len(pts)))
        planes[key] = (pts.mean(axis=0), normal)
    band &= G.tv == SIDE_TV[side]
    return cut_off(G.x, G.cells, band), planes


def _surface_tags(b: Boundaries, extra: Sequence[int] = ()) -> list[int]:
    all_tags = [b.lv_endo, b.rv_endo, b.epi, b.base, b.mv, b.av, b.tv, b.pv]
    tags = [int(t) for t in all_tags if t is not None]
    return tags + [int(t) for t in extra if t not in tags]


def split_bridges(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    septum: Septum,
    axes: HeartAxes,
    ridge_laplace: dolfinx.fem.Function | None = None,
    petsc_options: dict | None = None,
) -> Bridges:
    """Split the intervalvular bridges off the ventricles on the P1 space ``V`` (collective).

    ``ridge_laplace`` is `Transmural.ridge_laplace` (CobivecoX); it defines the septal volume whose
    vertices the paths avoid (MATLAB ``idsSept``: the vertices inside the 0.5 level set of
    ``m1.ridgeLaplace``). If not given it is solved here (with ``petsc_options``).

    Both cuts are those of `split_bridge` (one ventricle each), on the same gathered data; the
    start points of all valves are searched first, then the paths, as in MATLAB.

    Raises `BridgePathError` (on every rank) when a start vertex or a path is not found; the
    message names the bridge path, the mean edge length and what to do.
    """
    missing = [k for k in ("mv", "av", "tv", "pv") if getattr(b, k) is None]
    if missing:
        raise ValueError(f"split_bridges needs all four valves; missing {missing}")
    if ridge_laplace is None:
        ridge_laplace = _ridge_laplace(V, ffun, b, septum, "cobivecox", petsc_options)
    sept, epi = _septal_volume(ridge_laplace), _outer(V, ffun, b)
    G = _gather_graph(V, ffun, _surface_tags(b), septum.tv.x.array, sept, epi)

    valves = {
        k: _canonical_surface(boundary_surface(V, ffun, [getattr(b, k)]), G.canon, G.x)
        for k in ("mv", "av", "tv", "pv")
    }
    centres, normals, starts = valve_geometry(valves, axes.long_axis)
    s = {k: _start(G, starts, k, side) for side, pair in VENTRICLE_VALVES.items() for k in pair}
    paths = {**_paths(G, "lv", s), **_paths(G, "rv", s)}

    planes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cut: dict[str, np.ndarray] = {}
    for side in ("rv", "lv"):
        cut[side], p = _cut(G, side, paths)
        planes.update(p)

    # SplitMesh.m: cells with a cut-off vertex; the LV cut (second in MATLAB) overwrites
    def labels(cell_canon: np.ndarray) -> np.ndarray:
        lab = np.zeros(len(cell_canon), dtype=np.int8)
        lab[cut["rv"][cell_canon].any(axis=1)] = RV_BRIDGE
        lab[cut["lv"][cell_canon].any(axis=1)] = LV_BRIDGE
        return lab

    cell_label = labels(G.cell_canon)

    # point labels (MATLAB pointData.RegionIdVentricle, LV overwrites): where CobivecoX takes the
    # bridge values; the other vertices of bridge cells are interface vertices of the ventricles
    point_lv = cut["lv"]
    point_rv = cut["rv"] & ~cut["lv"]
    all_labels = labels(G.cells)
    vertex_of = {}
    for name, value in (("lv", LV_BRIDGE), ("rv", RV_BRIDGE), ("vent", 0)):
        flags = np.zeros(G.x.shape[0], dtype=bool)
        flags[G.cells[all_labels == value]] = True
        vertex_of[name] = flags
    masks = {
        "lv_bridge": point_lv,
        "rv_bridge": point_rv,
        "lv_cells": vertex_of["lv"],
        "rv_cells": vertex_of["rv"],
        "lv_interface": vertex_of["lv"] & vertex_of["vent"],
        "rv_interface": vertex_of["rv"] & vertex_of["vent"],
    }
    bdofs = {k: np.flatnonzero(m[G.local]).astype(np.int32) for k, m in masks.items()}
    return Bridges(
        cell_label=cell_label,
        valve_centres=centres,
        valve_normals=normals,
        planes=planes,
        boundary_dofs=bdofs,
    )


def _septal_volume(ridge_laplace: dolfinx.fem.Function) -> np.ndarray:
    # idsSept: MATLAB remeshes the 0.5 level set of ridgeLaplace, averages the classes to points
    # and keeps class 2. Every remeshed cell around an original vertex with ridge > 0.5 lies on the
    # > 0.5 side, so the set is the point-wise ridge > 0.5 (no reduction over ranks needed)
    return ridge_laplace.x.array > 0.5


def _outer(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    tags: Sequence[int] | None = None,
) -> np.ndarray:
    """Bool per local dof: on the epicardial set (classes 1|2: EPI and BASE, or ``tags``)."""
    if tags is None:
        tags = [b.epi] + ([b.base] if b.base is not None else [])
    epi = np.zeros(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts, dtype=bool)
    epi[boundary_dofs(V, ffun, list(tags))] = True
    return epi


@dataclass(frozen=True)
class Bridge:
    """The bridge of one ventricle (`split_bridge`).

    - ``ventricle``: ``"lv"`` or ``"rv"``.
    - ``cells``: per local cell (owned and ghost), bool: a cell with a cut-off vertex
      (``SplitMesh.m``).
    - ``boundary_dofs``: local dofs (owned and ghost) of ``bridge``: the cut-off vertices (MATLAB's
      point labels); ``cells``: all vertices of the bridge cells; ``interface``: the vertices of
      bridge cells that are also on a cell outside the bridge (the cut surface).
    - ``valve_centres``, ``valve_normals``: of its two valves (as `Bridges`).
    - ``planes``: of its two cuts (as `Bridges`).
    """

    ventricle: str
    cells: np.ndarray
    boundary_dofs: dict[str, np.ndarray]
    valve_centres: dict[str, np.ndarray]
    valve_normals: dict[str, np.ndarray]
    planes: dict[str, tuple[np.ndarray, np.ndarray]]


def split_bridge(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    ventricle: str,
    long_axis: np.ndarray,
    *,
    tv: np.ndarray | None = None,
    septal: np.ndarray | None = None,
    outer: Sequence[int] | None = None,
) -> Bridge:
    """Cut the bridge of one ventricle off the mesh (collective): the LV bridge from MV and AV only,
    the RV bridge from TV and PV only, each cut as in `split_bridges`.

    ``long_axis``: orients the valve normals (`HeartAxes.long_axis`). ``tv``: per local dof, 0 in
    the LV and 1 in the RV (`transventricular.Septum.tv`); None for a mesh of this ventricle
    alone. ``septal``: per local dof, True in the septal volume the paths avoid (`split_bridges`:
    ridge Laplace > 0.5); None for none. ``outer``: the facet tags of the epicardial set (the paths
    avoid it, the cut surface is fitted through its vertices nearest the paths): default EPI and
    BASE as `split_bridges`; on an LV-only mesh also the septal surfaces facing the RV. With the
    `split_bridges` inputs, the cut is the same as there.

    Raises `BridgePathError` (on every rank) when a start vertex or a path is not found or the
    band does not cut the mesh (`cut_off`'s ValueError; `split_bridges` keeps raising that
    ValueError), and ValueError for an unknown ``ventricle`` or a missing valve of it.
    """
    if ventricle not in VENTRICLE_VALVES:
        raise ValueError(f"ventricle must be 'lv' or 'rv', got {ventricle!r}")
    pair = VENTRICLE_VALVES[ventricle]
    missing = [k for k in pair if getattr(b, k) is None]
    if missing:
        raise ValueError(
            f"the {ventricle.upper()} bridge needs the valves {pair}; missing {missing}"
        )
    nd = V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts
    tv_v = np.full(nd, SIDE_TV[ventricle]) if tv is None else np.asarray(tv, dtype=float)
    sept = np.zeros(nd, dtype=bool) if septal is None else np.asarray(septal, dtype=bool)
    epi = _outer(V, ffun, b, outer)
    G = _gather_graph(V, ffun, _surface_tags(b, outer or ()), tv_v, sept, epi)

    valves = {
        k: _canonical_surface(boundary_surface(V, ffun, [getattr(b, k)]), G.canon, G.x)
        for k in pair
    }
    centres, normals, starts = valve_geometry(valves, long_axis)
    s = {k: _start(G, starts, k, ventricle) for k in pair}
    paths = _paths(G, ventricle, s)
    try:
        cut, planes = _cut(G, ventricle, paths)
    except BridgePathError:
        raise
    except ValueError as err:  # cut_off: the band does not cut the mesh (on every rank alike)
        raise _failed(G, f"{ventricle.upper()} bridge cut", BridgePathError(str(err))) from None

    in_bridge = cut[G.cells].any(axis=1)
    on_bridge = np.zeros(G.x.shape[0], dtype=bool)
    on_bridge[G.cells[in_bridge]] = True
    on_rest = np.zeros(G.x.shape[0], dtype=bool)
    on_rest[G.cells[~in_bridge]] = True
    masks = {"bridge": cut, "cells": on_bridge, "interface": on_bridge & on_rest}
    return Bridge(
        ventricle=ventricle,
        cells=cut[G.cell_canon].any(axis=1),
        boundary_dofs={k: np.flatnonzero(m[G.local]).astype(np.int32) for k, m in masks.items()},
        valve_centres=centres,
        valve_normals=normals,
        planes=planes,
    )
