# Ported from Cobiveco's @uvc (https://github.com/KIT-IBT/Cobiveco), computeApicobasal.m.
# Copyright (c) 2021 Steffen Schuler, KIT (Cobiveco @uvc, Apache 2.0); changed: ported to
# Python/dolfinx, MPI-parallel and rank-independent, the geodesic by `geodesic` (numpy).
"""z, the apicobasal coordinate (Bayer 2018 §2.4), and the apex point it starts from.

As ``@uvc`` (``computeApicobasal.m``), with ``@uvc``'s surface classes as in `split` (1 base and
valves, 2 epicardium, 3 LV endocardium, 4 RV free wall; the lowest class wins at a rim vertex):

1. The epicardial LV-RV apex point: the RV epicardial vertex (class 2, ν = +1) nearest the given
   apex (`apex_point`), other than a vertex at the given apex itself (within `APEX_VERTEX_TOL`
   mean edge lengths; ``info["apex_vertex_excluded"]``; ``@uvc``'s given apex is
   class 5, so its search among class 2 never returns it); then the LV endocardial (class 3) and
   RV free-wall (class 4) vertices nearest it. The exclusion matters: on geo1 the apex is a
   vertex, the next RV epicardial vertex is one edge away, and the geodesics from the two run
   down different sides of the heart (the apex is close to the cut locus of the distance from
   the base), so z differs by up to 0.11 between them.
2. The apex nodes: every vertex within 1.5 mean edge lengths (`APEX_BAND`,
   `parallel.mean_edge_length`) of one of the two lines from the epicardial apex point to these
   endocardial vertices, between one mean edge length before the epicardial point and one beyond
   the endocardial one (``@uvc``'s ``d1``, ``d2``, ``d3``).
3. A Laplace solution with 0 on the apex nodes and 1 on the base (class 1).
4. The shortest geodesic on the surface of the mesh (all exterior facets) from the base vertices
   to the epicardial apex point (`geodesic.fast_marching` from all base vertices as one front,
   then `geodesic.trace_geodesic` from the apex point; ``@uvc``'s
   ``perform_fast_marching_mesh`` and ``compute_geodesic_mesh(..., 'continuous')``, but with
   one front per base vertex, which ``fronts="per_source"`` reproduces). Where
   ``@uvc``'s trace would stop above the base, `geodesic.trace_geodesic` steps on from a lower
   vertex; if it still ends above the base (or runs out of steps), the path is continued along
   vertices to the base (`geodesic.descend_on_vertices`), with one warning (rank 0) and
   ``info["geodesic_incomplete"]``.
5. The Laplace solution sampled along the geodesic and the normalised distance along it from the
   apex point (0) to the base (1). z is the distance at which the geodesic has a vertex's Laplace
   value: linear interpolation in the table of the distinct sampled values (each with the
   distance where it first occurs, MATLAB's ``unique``), padded with (-1e-10, -1e-10) and
   (1 + 1e-10, 1 + 1e-10) (``interp1``).

Deviations from ``@uvc``: the distance to the base is the true single-front distance (Bayer 2018
§2.4), where ``@uvc`` runs one front per base vertex; z differs by at most 0.0086
(docs/differences.md). Otherwise the same results up to round-off: the geodesic points lie on
surface edges and the Laplace solution is interpolated along the edge, where ``@uvc`` locates
each point on the surface again (``vtkBarycentricInterpMat``, which can miss points; those are
dropped there, 3 on geo1). A base vertex inside the apex band (``@uvc``'s ``solveLaplace`` stops
on such a duplicate) stays on the base: one warning (rank 0) and
``info["apex_band_on_base"]``. Outside the padded table (a Krylov value below -1e-10) z is
clamped to [0, 1] where ``interp1`` gives NaN.
An apex point farther than `APEX_FAR` mean edge lengths from the surface gets one warning and
``info["apex_far_from_surface"]`` (its distance).

Parallel layout: the surface is gathered in canonical order (triangles keyed by the canonical
ids of their vertices, `parallel.canonical_ids`, with the exact coordinates), rank 0 computes the
geodesic and broadcasts it, so the geodesic is the same on any number of ranks; nearest-vertex
searches run on gathered vertices in canonical order (`parallel.nearest`). Only the Laplace solve
differs between partitions (Krylov tolerance).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import dolfinx
import numpy as np

from ..parallel import (
    canonical_ids,
    dof_coordinates,
    gather,
    mean_edge_length,
    nearest,
    num_dofs,
)
from ..solvers import laplace as _laplace
from ..surfaces import vertex_to_dof
from . import geodesic
from .inputs import LVBoundaries, UVCBoundaries, cobiveco_tags
from .split import Split, _dirichlet_dofs, _facet_mask, _owned_facets

__all__ = [
    "APEX_BAND",
    "APEX_FAR",
    "APEX_VERTEX_TOL",
    "PAD",
    "apex_point",
    "lv_apex_point",
    "z",
    "z_lv",
]

logger = logging.getLogger("cardiac_coordinates")

#: the apex nodes lie within this many mean edge lengths of the apex lines (Bayer 2018, ``@uvc``)
APEX_BAND = 1.5
#: the end padding of the Laplace-to-distance table (``@uvc``)
PAD = 1e-10
#: an RV epicardial vertex closer than this many mean edge lengths to the given apex is the apex
#: vertex itself, which the search for the epicardial apex point skips (as ``@uvc``)
APEX_VERTEX_TOL = 1e-9
#: an apex point farther than this many mean edge lengths from the surface gets a warning
APEX_FAR = 3.0


def apex_point(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    point: np.ndarray | None = None,
    petsc_options: dict | None = None,
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """The apex z starts from, a point (3,): ``point`` if given, else Cobiveco's apex (a vertex
    of the epicardial septal curve, `axes.heart_axes` with `transventricular.transventricular`
    and the variant of `markers.detect_variant`, on `inputs.cobiveco_tags`: an RV_SEPTUM marker
    counts as RV endocardium, so the apex is the same with and without it).

    ``info`` (if given) gets ``"apex_method"`` (``"user"`` or ``"cobiveco"``) and ``"apex"``
    (``[x, y, z]``). Collective; the same point on every rank.

    Raises
    ------
    ValueError
        For a ``point`` that is not three finite numbers (on every rank).
    """
    from ..axes import heart_axes
    from ..markers import detect_variant
    from ..transventricular import transventricular

    if point is not None:
        p = np.asarray(point, dtype=float).ravel()
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"apex point must be three finite numbers, got {point!r}")
        method = "user"
    else:
        # the RV septum is part of the RV endocardium for Cobiveco (`inputs.cobiveco_tags`)
        tags = cobiveco_tags(V.mesh, ffun, b)
        septum = transventricular(V, tags, b, petsc_options)
        p = np.asarray(heart_axes(V, tags, b, septum, detect_variant(b)).apex, dtype=float)
        method = "cobiveco"
    if info is not None:
        info["apex_method"] = method
        info["apex"] = [float(v) for v in p]
    return p


def lv_apex_point(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: LVBoundaries,
    long_axis: np.ndarray,
    point: np.ndarray | None = None,
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """The apex of an LV-only mesh, a point (3,) on the epicardium: ``point`` snapped to the
    nearest EPI vertex (exact coordinates; ties to the lowest canonical id), else the EPI vertex
    farthest along ``long_axis`` (base to apex, `bridges.lv_long_axis`) from the base centre, the
    mean of the MV and AV vertices (of the BASE vertices on a flat base; the set the long axis
    is oriented from); ties to the lowest canonical id. The vertices are gathered in canonical
    order, so the result is the vertex's exact coordinates and the same on every rank.

    ``info`` (if given) gets ``"apex_method"`` (``"user"`` or ``"lv_axis"``) and ``"apex"``
    (``[x, y, z]``). A ``point`` more than `APEX_FAR` mean edge lengths from the epicardium gets
    one warning and ``info["apex_far_from_surface"]`` (its distance), as in `z`. Collective.

    Raises
    ------
    ValueError
        For a ``point`` that is not three finite numbers (on every rank).
    """
    from .bridges import canonical_surface_getter, orientation_tags

    if point is not None:
        p = np.asarray(point, dtype=float).ravel()
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"apex point must be three finite numbers, got {point!r}")
    surface = canonical_surface_getter(V, ffun)
    epi, _ = surface([b.epi])
    if point is not None:
        # argmin returns the first minimum: the lowest canonical id
        given = p
        p = epi[np.argmin(np.linalg.norm(epi - given, axis=1))]
        method = "user"
        # as on a BiV mesh (`z`): a point far from the surface is likely in the wrong units or
        # the wrong place; it is still snapped. Every rank has the same p and given.
        to_surface = float(np.linalg.norm(p - given))
        h = mean_edge_length(V.mesh)
        if to_surface > APEX_FAR * h:
            if V.mesh.comm.rank == 0:
                logger.warning(
                    "UVC apicobasal: the apex point is %.3g mean edge lengths from the "
                    "epicardium; snapped to its nearest epicardial vertex",
                    to_surface / h,
                )
            if info is not None:
                info["apex_far_from_surface"] = to_surface
    else:
        centre = surface(orientation_tags(b))[0].mean(axis=0)
        axis = np.asarray(long_axis, dtype=float).ravel()
        p = epi[np.argmax((epi - centre) @ axis)]
        method = "lv_axis"
    p = np.array(p, dtype=float)
    if info is not None:
        info["apex_method"] = method
        info["apex"] = [float(v) for v in p]
    return p


def _global_by_canon(V: dolfinx.fem.FunctionSpace, canon: np.ndarray, values: np.ndarray):
    """Owned ``values`` of all ranks as one array indexed by canonical id (every rank)."""
    n = V.dofmap.index_map.size_local
    c = gather(V.mesh.comm, canon[:n])
    v = gather(V.mesh.comm, np.asarray(values)[:n])
    out = np.empty((V.dofmap.index_map.size_global,) + v.shape[1:], dtype=v.dtype)
    out[c] = v
    return out


@dataclass(frozen=True)
class _Surface:
    """The exterior facets of the mesh, gathered: ``canon`` (n,) the canonical ids of the
    vertices (sorted), ``points`` (n, 3), ``triangles`` (m, 3) indexing them (rows sorted)."""

    canon: np.ndarray
    points: np.ndarray
    triangles: np.ndarray


def _surface(V: dolfinx.fem.FunctionSpace, canon: np.ndarray) -> _Surface:
    mesh = V.mesh
    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_connectivity(fdim, tdim)
    mesh.topology.create_connectivity(fdim, 0)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    facets = facets[facets < mesh.topology.index_map(fdim).size_local]
    f2v = mesh.topology.connectivity(fdim, 0)
    v2d = vertex_to_dof(V)
    if facets.size:
        dofs = v2d[np.vstack([f2v.links(f) for f in facets])]
    else:
        dofs = np.empty((0, 3), dtype=np.int32)
    keys = gather(mesh.comm, np.sort(canon[dofs], axis=1).reshape(-1, 3))
    keys = keys[np.lexsort(keys.T[::-1])]
    local = np.unique(dofs)
    c = gather(mesh.comm, canon[local])
    x = gather(mesh.comm, dof_coordinates(V)[local].reshape(-1, 3))
    c, first = np.unique(c, return_index=True)
    return _Surface(canon=c, points=x[first], triangles=np.searchsorted(c, keys))


def _nearest_of(
    V: dolfinx.fem.FunctionSpace, canon: np.ndarray, mask: np.ndarray, point: np.ndarray, what: str
) -> np.ndarray:
    """The vertex of ``mask`` (per local dof, consistent) nearest ``point``, ties to the lowest
    canonical id: its coordinates (3,), the same on every rank. Collective."""
    n = V.dofmap.index_map.size_local
    own = np.flatnonzero(mask[:n])
    c = gather(V.mesh.comm, canon[own])
    x = gather(V.mesh.comm, dof_coordinates(V)[own].reshape(-1, 3))
    if c.size == 0:
        raise ValueError(f"UVC apex: no vertex on the {what}")
    o = np.argsort(c)
    return x[o][nearest(x[o], point.reshape(1, 3))[0]]


def _apex_vertices(
    V: dolfinx.fem.FunctionSpace,
    canon: np.ndarray,
    epi: np.ndarray,
    lv_endo: np.ndarray,
    fw: np.ndarray,
    split: Split,
    apex: np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Step 1 of the module docstring: the epicardial LV-RV apex point (RV epicardial vertex
    nearest ``apex``, other than a vertex at ``apex``), the LV endocardial (``lv_endo``) and RV
    free-wall (``fw``) vertices nearest it, and whether a vertex at ``apex`` was skipped.
    ``epi``, ``lv_endo``, ``fw``: bool per local dof. Collective; the same on every rank."""
    x = dof_coordinates(V)
    at_apex = np.linalg.norm(x - apex, axis=1) < APEX_VERTEX_TOL * h
    excluded = bool(V.mesh.comm.allreduce(int(np.any(at_apex & epi & (split.side == 1)))))
    epi_apex = _nearest_of(V, canon, epi & (split.side == 1) & ~at_apex, apex, "RV epicardium")
    lv_apex = _nearest_of(V, canon, lv_endo, epi_apex, "LV endocardium")
    rv_apex = _nearest_of(V, canon, fw, epi_apex, "RV endocardium")
    return epi_apex, lv_apex, rv_apex, excluded


def _apex_nodes(x: np.ndarray, epi: np.ndarray, endo: np.ndarray, h: float) -> np.ndarray:
    """Bool per row of ``x``: within `APEX_BAND` * h of the line epi -> endo, from h before
    ``epi`` to h beyond ``endo`` (``@uvc``'s d1 < 1.5 h, -h < d2 < d3 + h)."""
    vec = endo - epi
    length = float(np.linalg.norm(vec))
    r = x - epi
    d1 = np.linalg.norm(np.cross(r, vec), axis=1) / length
    d2 = r @ vec / length
    return (d1 < APEX_BAND * h) & (d2 > -h) & (d2 < length + h)


def _table(laplace_path: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Laplace-to-distance table: the distinct sampled values (sorted) with the distance
    where each first occurs, padded at both ends (``@uvc``: ``unique``, then ``PAD``)."""
    ab, first = np.unique(laplace_path, return_index=True)
    return (
        np.concatenate([[-PAD], ab, [1.0 + PAD]]),
        np.concatenate([[-PAD], dist[first], [1.0 + PAD]]),
    )


@dataclass(frozen=True)
class _Apicobasal:
    """Everything `z` computes (the tests check the intermediate steps)."""

    z: dolfinx.fem.Function
    laplace: dolfinx.fem.Function
    apex_dofs: np.ndarray
    base_dofs: np.ndarray
    epi_apex: np.ndarray
    lv_apex: np.ndarray
    rv_apex: np.ndarray | None
    path_points: np.ndarray
    path_laplace: np.ndarray
    path_distance: np.ndarray
    table: tuple[np.ndarray, np.ndarray]


def _apicobasal_with(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries | LVBoundaries,
    apex: np.ndarray,
    vertices: Callable[..., tuple[np.ndarray, list[np.ndarray], bool | None]],
    petsc_options: dict | None,
    info: dict[str, Any] | None,
    fronts: str = "single",
    base_mask: np.ndarray | None = None,
) -> _Apicobasal:
    """The steps of the module docstring. ``vertices(canon, epi, h)`` (collective, the same on
    every rank) gives step 1: the epicardial apex point, the endocardial vertices whose lines
    from it make the apex nodes, and whether a vertex at the apex was skipped (``None``: no
    such notion); ``epi``: bool per local dof, the EPI vertices off the base."""
    mesh = V.mesh
    comm = mesh.comm
    canon = canonical_ids(V)
    x = dof_coordinates(V)
    if base_mask is None:
        base_tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
        base = _facet_mask(V, _owned_facets(mesh, ffun, base_tags))
    else:
        base = np.asarray(base_mask, dtype=bool)
    epi = _facet_mask(V, _owned_facets(mesh, ffun, [b.epi])) & ~base
    if comm.allreduce(int(np.sum(base[: V.dofmap.index_map.size_local]))) == 0:
        raise ValueError("UVC apicobasal: no vertex on the base")

    # 1. the epicardial LV-RV apex point and the nearest endocardial vertices
    apex = np.asarray(apex, dtype=float).reshape(3)
    h = mean_edge_length(mesh)
    surf = _surface(V, canon)
    to_surface = float(np.min(np.linalg.norm(surf.points - apex, axis=1)))
    if to_surface > APEX_FAR * h:
        if comm.rank == 0:
            logger.warning(
                "UVC apicobasal: the apex point is %.3g mean edge lengths from the surface",
                to_surface / h,
            )
        if info is not None:
            info["apex_far_from_surface"] = to_surface
    epi_apex, endo, excluded = vertices(canon, epi, h)

    # 2. apex nodes, 3. Laplace 0 on them, 1 on the base
    band = np.zeros(x.shape[0], bool)
    for e in endo:
        band |= _apex_nodes(x, epi_apex, e, h)
    overlap = comm.allreduce(int(np.sum((band & base)[: V.dofmap.index_map.size_local])))
    if overlap:
        msg = f"{overlap} base vertices lie in the apex band; they stay on the base (z = 1)"
        if comm.rank == 0:
            logger.warning("UVC apicobasal: %s", msg)
        if info is not None:
            info["apex_band_on_base"] = overlap
    apex_dofs = np.flatnonzero(band & ~base).astype(np.int32)
    base_dofs = np.flatnonzero(base).astype(np.int32)
    lap = _laplace(V, [(apex_dofs, 0.0), (base_dofs, 1.0)], petsc_options, name="z_laplace")

    # 4. the geodesic on the gathered surface (rank 0, broadcast)
    base_all = _global_by_canon(V, canon, base)[surf.canon]
    target = int(np.flatnonzero(np.all(surf.points == epi_apex, axis=1))[0])
    path = None
    error = None
    incomplete = None
    if comm.rank == 0:
        try:  # an error here must reach every rank (they wait in the broadcast)
            d = geodesic.fast_marching(
                surf.points, surf.triangles, np.flatnonzero(base_all), fronts=fronts
            )
            if not np.isfinite(d[target]):
                error = "the apex point is not connected to the base on the surface"
            else:
                path = geodesic.trace_geodesic(surf.points, surf.triangles, d, target)
                left = float(path.interpolate(d)[-1])
                if left > 0.0:
                    n_traced = len(path.edges)
                    path = geodesic.descend_on_vertices(surf.triangles, d, path)
                    incomplete = {
                        "stop": path.stop,
                        "distance_left": left,
                        "relative_distance_left": left / float(d[target]),
                        "vertex_steps": len(path.edges) - n_traced,
                    }
                    if float(path.interpolate(d)[-1]) > 0.0:
                        error = "the geodesic does not reach the base"
        except Exception as e:  # pragma: no cover - a defect, reported on every rank
            error = f"the geodesic failed: {type(e).__name__}: {e}"
    path, error, incomplete = comm.bcast((path, error, incomplete), root=0)
    if error is not None:
        raise ValueError(f"UVC apicobasal: {error}")
    assert path is not None
    if incomplete is not None:
        if comm.rank == 0:
            logger.warning(
                "UVC apicobasal: the geodesic trace stopped (%s) at %.3g of the apex's distance "
                "to the base; continued along vertices to the base",
                incomplete["stop"],
                incomplete["relative_distance_left"],
            )
        if info is not None:
            info["geodesic_incomplete"] = incomplete

    # 5. the Laplace solution along it against the normalised distance
    lap_surf = _global_by_canon(V, canon, lap.x.array)[surf.canon]
    pts = path.interpolate(surf.points)
    lap_path = path.interpolate(lap_surf)
    seg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    length = float(seg[-1])
    dist = seg / length
    table = _table(lap_path, dist)
    out = dolfinx.fem.Function(V, name="z")
    out.x.array[:] = np.interp(lap.x.array, *table)
    if info is not None:
        info["apex_epi"] = [float(v) for v in epi_apex]
        if excluded is not None:
            info["apex_vertex_excluded"] = excluded
        info["apex_nodes"] = int(comm.allreduce(int(np.sum(band[: V.dofmap.index_map.size_local]))))
        info["geodesic_length"] = length
        info["geodesic_points"] = int(pts.shape[0])
    return _Apicobasal(
        z=out,
        laplace=lap,
        apex_dofs=apex_dofs,
        base_dofs=base_dofs,
        epi_apex=epi_apex,
        lv_apex=endo[0],
        rv_apex=endo[1] if len(endo) > 1 else None,
        path_points=pts,
        path_laplace=lap_path,
        path_distance=dist,
        table=table,
    )


def _apicobasal(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    split: Split,
    apex: np.ndarray,
    septum_facets: np.ndarray | None,
    petsc_options: dict | None,
    info: dict[str, Any] | None,
    fronts: str = "single",
    base_mask: np.ndarray | None = None,
) -> _Apicobasal:
    """`_apicobasal_with` for the BiV mesh: the apex vertices of `_apex_vertices`."""
    sept = np.empty(0, np.int32) if septum_facets is None else septum_facets
    nd = num_dofs(V)

    def vertices(canon, epi, h):
        lv_d, _, fw_d = _dirichlet_dofs(V, ffun, b, sept)
        lv_endo = np.zeros(nd, bool)
        lv_endo[lv_d] = True
        fw = np.zeros(nd, bool)
        fw[fw_d] = True
        epi_apex, lv_apex, rv_apex, excluded = _apex_vertices(
            V, canon, epi, lv_endo, fw, split, np.asarray(apex, dtype=float).reshape(3), h
        )
        return epi_apex, [lv_apex, rv_apex], excluded

    return _apicobasal_with(V, ffun, b, apex, vertices, petsc_options, info, fronts, base_mask)


def z(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    split: Split,
    apex: np.ndarray,
    petsc_options: dict | None = None,
    info: dict[str, Any] | None = None,
    *,
    septum_facets: np.ndarray | None = None,
    fronts: str = "single",
    base: np.ndarray | None = None,
) -> tuple[dolfinx.fem.Function, dolfinx.fem.Function]:
    """z and its Laplace solution (0 on the apex nodes, 1 on the base) as P1 functions on ``V``
    (owned and ghost values), see the module docstring. Collective.

    ``apex``: the apex point (3,), from `apex_point`. ``septum_facets``: the owned local facets of
    the RV septum (`septum.rv_septum`); the RV endocardial apex vertex is taken from the RV
    endocardium without them, as ``@uvc`` (class 4). Without them, from the whole RV
    endocardium. ``fronts``: ``"single"`` (default), the distance to the base is one fast-marching
    front from all base vertices (the shortest distance, Bayer 2018 §2.4); ``"per_source"``,
    ``@uvc``'s one front per base vertex (`geodesic.fast_marching`; z differs by at most 0.0086
    on the reference meshes). ``base``: bool per local dof (owned and ghost, the same on every rank
    that holds the dof), the base vertices (z = 1); default the BASE and valve facets. With the LV
    valve bridge (`bridges`) it is the cut surface and the valve rims outside the bridge.

    ``info`` (if given) gets ``"apex_epi"`` (the epicardial LV-RV apex vertex, ``[x, y, z]``),
    ``"apex_vertex_excluded"`` (whether a vertex at ``apex`` was skipped),
    ``"apex_nodes"`` (their number), ``"geodesic_length"``, ``"geodesic_points"`` and, if base
    vertices fall in the apex band, ``"apex_band_on_base"`` (their number); with the fallbacks of
    the module docstring, ``"geodesic_incomplete"`` (``stop``, ``distance_left``,
    ``relative_distance_left``, ``vertex_steps``) and ``"apex_far_from_surface"``.

    Raises
    ------
    ValueError
        When the base, the RV epicardium, the LV endocardium or the RV endocardium has no
        vertex, or the apex point cannot be reached from the base on the surface (on every
        rank).
    """
    r = _apicobasal(V, ffun, b, split, apex, septum_facets, petsc_options, info, fronts, base)
    return r.z, r.laplace


def z_lv(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: LVBoundaries,
    apex: np.ndarray,
    petsc_options: dict | None = None,
    info: dict[str, Any] | None = None,
    *,
    fronts: str = "single",
    base: np.ndarray | None = None,
) -> tuple[dolfinx.fem.Function, dolfinx.fem.Function]:
    """z of an LV-only mesh and its Laplace solution, as `z` (module docstring) with one
    endocardium: the epicardial apex point is the EPI vertex nearest ``apex`` (`lv_apex_point`
    gives a vertex, so itself; no exclusion, no RV), the apex nodes are the band around the one
    line from it to the nearest LV_ENDO vertex. The geodesic and the reparametrisation are those
    of `z`. ``V``: the P1 space of the whole mesh. ``base``: as in `z`, default the BASE and
    valve facets. Collective.

    ``info`` (if given) gets the keys of `z` except ``"apex_vertex_excluded"``: ``"apex_epi"``,
    ``"apex_nodes"``, ``"geodesic_length"``, ``"geodesic_points"`` and the fallbacks.

    Raises
    ------
    ValueError
        When the base, the epicardium or the LV endocardium has no vertex, or the apex point
        cannot be reached from the base on the surface (on every rank).
    """

    def vertices(canon, epi, h):
        lv_endo = _facet_mask(V, _owned_facets(V.mesh, ffun, [b.lv_endo]))
        epi_apex = _nearest_of(
            V, canon, epi, np.asarray(apex, dtype=float).reshape(3), "epicardium"
        )
        return epi_apex, [_nearest_of(V, canon, lv_endo, epi_apex, "LV endocardium")], None

    r = _apicobasal_with(V, ffun, b, apex, vertices, petsc_options, info, fronts, base)
    return r.z, r.laplace
