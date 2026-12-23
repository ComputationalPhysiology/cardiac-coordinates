# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), computeHeartAxesAndApex.m,
# functions/computeLongAxis.m and functions/pcaSurfaceNormal.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
"""Global heart axes (long, left-right, anterior-posterior), the apex point and the split of the
epicardial septal curve into its anterior and posterior parts.

Cobiveco works on the remeshed ``m1`` mesh, where the septal surface and the epicardial septal
curve are exact isosurfaces of the transventricular Laplace solution. Here the septal surface is
the staircase of facets between an LV and an RV cell (`Septum.rv_cells`), and the septal curve is
made of the edges of EPI triangles whose two vertices are both epicardial septal vertices.

Everything below `heart_axes` is plain numpy on surfaces gathered on every rank. The inputs are
put in a canonical order (points sorted by coordinates) first, so that all ranks compute bitwise
the same result, and any number of ranks the same up to the round-off of the mesh coordinates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import dolfinx
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .markers import Boundaries, Variant
from .parallel import gather, global_dofs
from .parallel import mean_edge_length as _mean_edge_length
from .surfaces import Surface, boundary_surface, facets_surface
from .transventricular import Septum

__all__ = [
    "SPLIT_RADII",
    "TRUNC_SEPT_SUR",
    "HeartAxes",
    "axes_from_surfaces",
    "center_of_area",
    "compute_long_axis",
    "curve_base_point",
    "epicardial_septal_curve",
    "heart_axes",
    "pca_surface_normal",
    "septal_surface",
    "split_septal_curve",
    "triangle_areas",
]

#: ``cobiveco.m`` default ``truncSeptSur``: percent of septal triangles cut on the anterior and
#: posterior side, and (CobivecoX only) on the basal side.
TRUNC_SEPT_SUR = (20.0, 10.0, 15.0)


@dataclass(frozen=True)
class HeartAxes:
    """Heart axes and apex (``computeHeartAxesAndApex.m``).

    - ``long_axis``: unit vector from base to apex.
    - ``left_right``: unit vector from the LV to the RV, orthogonal to ``long_axis``.
    - ``ant_post``: ``cross(long_axis, left_right)``, from anterior to posterior.
    - ``apex``: the apex point, a vertex of the epicardial septal curve.
    - ``R``: 4x4 rigid transform (MATLAB's ``o.R``) moving the centre to the origin, ``-long_axis``
      to +z and (up to MATLAB's unsigned angle) ``-left_right`` to +x.
    - ``septal_curve_ant``, ``septal_curve_post``: points of the anterior and posterior parts of
      the epicardial septal curve, sorted by coordinates; together they hold every curve point
      (the apex included, see `split_septal_curve`).
    """

    long_axis: np.ndarray
    left_right: np.ndarray
    ant_post: np.ndarray
    apex: np.ndarray
    R: np.ndarray
    septal_curve_ant: np.ndarray
    septal_curve_post: np.ndarray


# --- small geometry helpers (MATLAB/gptoolbox/vtkToolbox equivalents) -------------------------


def triangle_areas(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area of each triangle (gptoolbox ``doublearea / 2``)."""
    p = np.asarray(points, dtype=float)[np.asarray(triangles)]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


def center_of_area(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted mean of the triangle centroids (vtkToolbox ``vtkCenterOfArea``)."""
    p = np.asarray(points, dtype=float)[np.asarray(triangles)]
    a = triangle_areas(points, triangles)
    return (a[:, None] * p.mean(axis=1)).sum(axis=0) / a.sum()


def _sign(d: float) -> float:
    # MATLAB sign(0) is 0, which would zero the vector; keep the orientation instead
    return -1.0 if d < 0 else 1.0


def _last_principal_component(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """MATLAB ``pc = pca(x, 'Weights', w); pc(:, end)``: the direction of least weighted variance,
    with MATLAB's sign convention (largest-magnitude component positive)."""
    w = np.asarray(weights, dtype=float)
    mu = (w[:, None] * x).sum(axis=0) / w.sum()
    xc = x - mu
    cov = (w[:, None] * xc).T @ xc
    _, vecs = np.linalg.eigh(cov)
    v = vecs[:, 0]
    return v if v[np.argmax(np.abs(v))] > 0 else -v


def _prctile(x: np.ndarray, p: float) -> float:
    """MATLAB ``prctile`` (midpoint rule (i - 0.5) / n, clamped at the ends)."""
    return float(np.percentile(x, p, method="hazen"))


def pca_surface_normal(points: np.ndarray, triangles: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Normal of a roughly planar surface as its last weighted principal component, oriented to
    have a non-negative dot product with ``ref`` (``pcaSurfaceNormal.m``)."""
    points = np.asarray(points, dtype=float)
    centroids = points[np.asarray(triangles)].mean(axis=1)
    areas = triangle_areas(points, triangles)
    n = _last_principal_component(centroids, areas / areas.mean())
    return -n if np.dot(ref, n) < 0 else n


#: ``computeLongAxis.m``: p-norm with average properties of the 1-norm and the 2-norm
_H = (1 / np.sqrt(2) + 1) / 2
P_NORM = 1 / np.log2(np.sqrt(2) / _H)


def compute_long_axis(
    points: np.ndarray, triangles: np.ndarray, direction: np.ndarray
) -> np.ndarray:
    """Unit vector "most orthogonal" to the normals of a surface (the LV endocardium), oriented
    along ``direction`` (coarsely base to apex) (``computeLongAxis.m``).

    Minimises ``sum |w_i n_i . v|^p + m |(|v| - 1)|^p`` with Nelder-Mead from the three unit
    vectors (MATLAB ``fminsearch``, ``MaxFunEvals`` 1e4, tolerances 1e-4) and keeps the best.
    """
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(triangles)
    p = points[triangles]
    cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    dbl_area = np.linalg.norm(cr, axis=1)
    normals = cr / dbl_area[:, None]
    weighted = (dbl_area / dbl_area.mean())[:, None] * normals
    m = len(triangles)

    def objective(v: np.ndarray) -> float:
        return float(
            np.sum(np.abs(weighted @ v) ** P_NORM) + m * abs(np.linalg.norm(v) - 1) ** P_NORM
        )

    options = {"maxfev": 10_000, "xatol": 1e-4, "fatol": 1e-4}
    results = [minimize(objective, x0, method="Nelder-Mead", options=options) for x0 in np.eye(3)]
    best = results[int(np.argmin([r.fun for r in results]))].x
    long_ax = best / np.linalg.norm(best)
    return _sign(float(np.dot(direction, long_ax))) * long_ax


# --- makehgtform ---------------------------------------------------------------------------------


def _translate(t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = t
    return T


def _axisrotate(u: np.ndarray, theta: float) -> np.ndarray:
    """``makehgtform('axisrotate', u, theta)``: right-handed rotation about ``u``."""
    n = np.linalg.norm(u)
    T = np.eye(4)
    if n < 1e-300:  # parallel axes; MATLAB would return NaN
        if np.cos(theta) < 0:
            T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        return T
    x, y, z = np.asarray(u, dtype=float) / n
    c, s = np.cos(theta), np.sin(theta)
    C = 1 - c
    T[:3, :3] = [
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ]
    return T


def _zrotate(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def _acos(x: float) -> float:
    return float(np.arccos(np.clip(x, -1.0, 1.0)))


# --- canonical, partition-independent ordering ---------------------------------------------------


def _canonical(points: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points sorted by (x, y, z); each cell's indices sorted, cells sorted lexicographically."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    order = np.lexsort(points.T[::-1])
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    cells = np.sort(inv[np.asarray(cells, dtype=np.int64)], axis=1)
    if len(cells):
        cells = cells[np.lexsort(cells.T[::-1])]
    return points[order], cells


# --- surfaces and curves from the mesh -----------------------------------------------------------


def septal_surface(V: dolfinx.fem.FunctionSpace, septum: Septum) -> Surface:
    """The facets between an LV and an RV cell (``Septum.rv_cells``), gathered on every rank.

    Collective. A facet on a partition boundary sees both cells through a reverse scatter over
    the facet index map (each rank marks the facets of its owned and ghost cells).
    """
    mesh = V.mesh
    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_entities(fdim)
    mesh.topology.create_connectivity(tdim, fdim)
    fmap = mesh.topology.index_map(fdim)
    rv_cells = np.asarray(septum.rv_cells, dtype=bool)
    c2f = mesh.topology.connectivity(tdim, fdim).array.reshape(len(rv_cells), -1)

    def touched(cells: np.ndarray) -> np.ndarray:
        vec = dolfinx.la.vector(fmap, 1, dtype=np.float64)
        vec.array[:] = 0.0
        vec.array[c2f[cells].ravel()] = 1.0
        vec.scatter_reverse(dolfinx.la.InsertMode.add)
        return vec.array[: fmap.size_local] > 0.5

    interface = touched(~rv_cells) & touched(rv_cells)
    return facets_surface(V, np.flatnonzero(interface).astype(np.int32))


def epicardial_septal_curve(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    septum: Septum,
    *,
    tags: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The epicardial septal curve, the same on every rank: ``(points (n, 3), edges (k, 2))``.

    Points are the septal vertices on EPI (MATLAB ``intersect(idsEpi, idsSeptSur)``; BASE is not
    part of ``idsEpi``, class 2 only), sorted by coordinates; edges are the edges of EPI triangles
    with both vertices on the curve, each once, as sorted index pairs. ``tags`` replaces EPI by
    other facet tags (default ``[b.epi]``). Collective.

    With BASE the curve is open at the base (two ends on the BASE rim). Without BASE (UKB meshes,
    where EPI also covers the base between the valves) it closes over the base into a loop; see
    `split_septal_curve`'s ``base``.
    """
    epi = boundary_surface(V, ffun, [b.epi] if tags is None else list(tags))
    g = global_dofs(V)
    curve_g = np.unique(gather(V.mesh.comm, g[septum.curve_dofs].astype(np.int64)))
    on = np.isin(epi.dofs_global, curve_g)
    tri = epi.triangles
    pairs = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
    pairs = pairs[on[pairs].all(axis=1)]
    idx = np.full(len(on), -1, dtype=np.int64)
    idx[on] = np.arange(int(on.sum()))
    points, edges = _canonical(epi.points[on], idx[pairs].reshape(-1, 2))
    return points, np.unique(edges, axis=0) if len(edges) else edges


def curve_base_point(points: np.ndarray, edges: np.ndarray, apex: int) -> int:
    """Index of the curve point farthest from ``apex`` along the curve (shortest paths over the
    ``edges``, weighted by their lengths): where a septal curve closed over the base (no BASE)
    is cut at the base, so that the anterior and posterior parts each get half of the loop.

    Ties go to the lowest index (the points are in canonical order, `epicardial_septal_curve`).
    Points not connected to the apex are ignored.
    """
    points = np.asarray(points, dtype=float)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    w = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    n = len(points)
    graph = coo_matrix((w, (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    dist = dijkstra(graph, directed=False, indices=int(apex))
    return int(np.argmax(np.where(np.isfinite(dist), dist, -1.0)))


#: radii (in mean edge lengths) of the ball around the apex tried by `split_septal_curve`
SPLIT_RADII = tuple(np.arange(4, 25) / 4)  # 1.0, 1.25, ..., 6.0


def split_septal_curve(
    points: np.ndarray,
    edges: np.ndarray,
    apex: int,
    center: np.ndarray,
    ant_post: np.ndarray,
    h: float,
    radii: Sequence[float] = SPLIT_RADII,
    base: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Split the epicardial septal curve at the apex point into anterior and posterior parts.

    MATLAB removes the apex's cells and keeps the two largest connected components. On the
    staircase the curve is a band two or more vertices wide, so removing one vertex does not cut
    it. Instead, the curve vertices within ``k * h`` of the apex are removed, for k = 1, 1.25, ...
    6, until the remaining edges form at least two connected components. The two largest (by edge
    count, as MATLAB's cell count) are the parts, swapped so that the posterior one lies on the
    ``+ant_post`` side of ``center``. Every other vertex (in the ball, the apex included, or in a
    smaller component) joins the part of its nearest part vertex.

    ``base`` (index of a curve point, or None): a curve closed over the base (no BASE marker) is
    also cut there, by a ball of the same radius around that point.

    Returns sorted index arrays ``(ant, post)`` covering all points, and the k used.
    """
    points = np.asarray(points, dtype=float)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    n = len(points)
    dist = np.linalg.norm(points - points[apex], axis=1)
    if base is not None:
        dist = np.minimum(dist, np.linalg.norm(points - points[base], axis=1))
    for k in radii:
        inside = dist <= k * h
        kept = edges[~inside[edges].any(axis=1)]
        graph = coo_matrix((np.ones(len(kept)), (kept[:, 0], kept[:, 1])), shape=(n, n))
        _, label = connected_components(graph, directed=False)
        edge_label = label[kept[:, 0]]
        regions, counts = np.unique(edge_label, return_counts=True)
        if len(regions) >= 2:
            break
    else:
        raise ValueError(
            "the epicardial septal curve does not split into two parts at the apex "
            f"(fewer than 2 components after removing a ball of {radii[-1]} h around it"
            + (" and the base point)" if base is not None else ")")
        )
    largest = regions[np.argsort(-counts, kind="stable")[:2]]
    parts = [np.unique(kept[edge_label == r]) for r in largest]
    if (points[parts[1]].mean(axis=0) - center) @ ant_post < 0:
        parts = parts[::-1]
    core = np.concatenate(parts)
    side = np.concatenate([np.zeros(len(parts[0]), int), np.ones(len(parts[1]), int)])
    _, nearest = cKDTree(points[core]).query(points)
    which = side[nearest]
    which[parts[0]] = 0
    which[parts[1]] = 1
    return np.flatnonzero(which == 0), np.flatnonzero(which == 1), float(k)


# --- the axes ------------------------------------------------------------------------------------


def axes_from_surfaces(
    lv_endo: tuple[np.ndarray, np.ndarray],
    rv_endo: tuple[np.ndarray, np.ndarray],
    base_points: np.ndarray,
    septum: tuple[np.ndarray, np.ndarray],
    curve: tuple[np.ndarray, np.ndarray],
    variant: Variant,
    trunc_sept_sur: Sequence[float] = TRUNC_SEPT_SUR,
    *,
    mean_edge_length: float,
    cut_at_base: bool = False,
) -> HeartAxes:
    """``computeHeartAxesAndApex.m`` on plain arrays.

    ``lv_endo``, ``rv_endo`` and ``septum`` are ``(points, triangles)``, ``curve`` is
    ``(points, edges)`` and ``base_points`` the points whose mean is the base (BASE for
    Cobiveco, MV and TV for CobivecoX). ``mean_edge_length`` (h) scales the ball removed around
    the apex to split the septal curve (`split_septal_curve`). The inputs are canonicalised first.

    ``cut_at_base`` (meshes without BASE, where the curve closes over the base): the curve is also
    cut at its base point, the point farthest from the apex along the curve (`curve_base_point`).
    """
    lv_pts, lv_tri = _canonical(*lv_endo)
    rv_pts, rv_tri = _canonical(*rv_endo)
    sept_pts, sept_tri = _canonical(*septum)
    curve_pts, curve_edges = curve
    base_points = np.asarray(base_points, dtype=float).reshape(-1, 3)
    base_points = base_points[np.lexsort(base_points.T[::-1])]
    if len(sept_tri) == 0:
        raise ValueError("empty septal surface: no facet between an LV and an RV cell")

    lv_center = center_of_area(lv_pts, lv_tri)
    rv_center = center_of_area(rv_pts, rv_tri)

    # longAx: vector that is on average most orthogonal to the LV endocardial normals
    long_ax = compute_long_axis(lv_pts, lv_tri, lv_center - base_points.mean(axis=0))

    centroids = sept_pts[sept_tri].mean(axis=1)
    areas = triangle_areas(sept_pts, sept_tri)

    # septVec: last principal component of the septal surface, from left to right
    sept_vec = _last_principal_component(centroids, areas / areas.mean())
    sept_vec = _sign(float((rv_center - lv_center) @ sept_vec)) * sept_vec

    # antPostVec, and the truncation of the septal surface on the anterior/posterior side
    ant_post_vec = np.cross(long_ax, sept_vec)
    d = (centroids - lv_center) @ ant_post_vec
    t = [float(v) for v in trunc_sept_sur]
    mask = (d > _prctile(d, t[0])) & (d < _prctile(d, 100 - t[1]))
    if variant == "cobivecox":
        # ... and on the basal side
        d_long = (centroids - lv_center) @ long_ax
        mask &= d_long > _prctile(d_long, t[2])
    if not mask.any():
        raise ValueError("truncated septal surface is empty")

    centroids_trunc = centroids[mask]
    areas_trunc = areas[mask]
    trunc_center = (areas_trunc[:, None] * centroids_trunc).sum(axis=0) / areas_trunc.sum()

    # leftRightAx: last principal component of the truncated septal surface, left to right,
    # orthogonalised wrt longAx (not renormalised in MATLAB; kept so for centre and R)
    left_right = _last_principal_component(centroids_trunc, areas_trunc / areas_trunc.mean())
    left_right = _sign(float((trunc_center - lv_center) @ left_right)) * left_right
    left_right = left_right - (left_right @ long_ax) * long_ax

    ant_post = np.cross(long_ax, left_right)

    # center: lvCenter projected onto the truncated septal surface
    center = lv_center + float((trunc_center - lv_center) @ left_right) * left_right

    # apex: the septal-curve point below the centre closest to the line centre + s * longAx
    curve_pts = np.asarray(curve_pts, dtype=float)
    curve_edges = np.asarray(curve_edges, dtype=np.int64).reshape(-1, 2)
    d = (curve_pts - center) @ long_ax
    ind1 = np.flatnonzero(d > 0)
    if ind1.size == 0:
        raise ValueError("no epicardial septal curve point below the heart centre")
    p_apex_curve = curve_pts[ind1]
    d = (center - p_apex_curve) @ long_ax
    proj = p_apex_curve + d[:, None] * long_ax
    ind3 = int(ind1[np.argmin(np.linalg.norm(proj - center, axis=1))])
    apex = curve_pts[ind3].copy()

    # base point of a curve closed over the base (no BASE): the far end of the loop from the apex
    base_idx = curve_base_point(curve_pts, curve_edges, ind3) if cut_at_base else None

    # split the septal curve at the apex (a ball around it on the staircase band)
    ant_idx, post_idx, _ = split_septal_curve(
        curve_pts, curve_edges, ind3, center, ant_post, mean_edge_length, base=base_idx
    )
    ant, post = curve_pts[ant_idx], curve_pts[post_idx]

    # R: rotation matrix aligning the heart axes with x, y, z (makehgtform composition)
    xvec = -left_right
    zvec = -long_ax
    ez = np.array([0.0, 0.0, 1.0])
    R1 = _translate(-center)
    R2 = _axisrotate(np.cross(ez, zvec), -_acos(float(ez @ zvec)))
    R3 = _zrotate(-_acos(float(np.array([1.0, 0.0, 0.0]) @ (R2[:3, :3] @ xvec))))
    R = R3 @ R2 @ R1

    return HeartAxes(
        long_axis=long_ax,
        left_right=left_right / np.linalg.norm(left_right),
        ant_post=ant_post / np.linalg.norm(ant_post),
        apex=apex,
        R=R,
        septal_curve_ant=ant,
        septal_curve_post=post,
    )


def heart_axes(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    septum: Septum,
    variant: Variant,
    trunc_sept_sur: Sequence[float] = TRUNC_SEPT_SUR,
) -> HeartAxes:
    """Heart axes, apex and the split septal curve on the P1 space ``V`` (collective; every rank
    returns the same).

    The base point set is BASE for Cobiveco and MV + TV for CobivecoX. ``trunc_sept_sur`` is
    MATLAB's ``truncSeptSur`` (percentiles); the third value is used by CobivecoX only. Without
    BASE (CobivecoX only) the epicardial septal curve closes over the base and is cut there too
    (`axes_from_surfaces` ``cut_at_base``).
    """
    if variant == "cobivecox":
        if b.mv is None or b.tv is None:
            raise ValueError("Variant 'cobivecox' needs MV and TV for the base direction")
        base_tags = [b.mv, b.tv]
    elif variant == "cobiveco":
        if b.base is None:
            raise ValueError("Variant 'cobiveco' needs BASE for the base direction")
        base_tags = [b.base]
    else:
        raise ValueError(f"Unknown variant {variant!r}")

    lv = boundary_surface(V, ffun, [b.lv_endo])
    rv = boundary_surface(V, ffun, [b.rv_endo])
    base = boundary_surface(V, ffun, base_tags)
    sept = septal_surface(V, septum)
    curve = epicardial_septal_curve(V, ffun, b, septum)
    return axes_from_surfaces(
        (lv.points, lv.triangles),
        (rv.points, rv.triangles),
        base.points,
        (sept.points, sept.triangles),
        curve,
        variant,
        trunc_sept_sur,
        mean_edge_length=_mean_edge_length(V.mesh),
        cut_at_base=b.base is None,
    )
