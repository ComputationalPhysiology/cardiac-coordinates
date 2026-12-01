"""The RV septum: the septal part of the RV endocardium, from a marker or by region growing.

Without an ``RV_SEPTUM`` marker the septum is grown as in Bayer et al. 2018 (§2.2): from a seed
vertex on the RV endocardium, its facets start the region, and a neighbouring RV endocardial facet
(sharing an edge) joins when the unit normals of the two facets differ by less than
`T_SEPT`: ``1 - n·n' < T_SEPT``. The seed is the RV endocardial vertex nearest the LV endocardium
unless the user gives a point (then the RV endocardial vertex nearest that point).

A region is implausible when it reaches the base (shares a vertex with a BASE or valve facet) or
covers less than `MIN_AREA_FRACTION` or more than `MAX_AREA_FRACTION` of the RV endocardial
area. Then a warning is logged once (rank 0, logger ``cardiac_coordinates``), ``info``
gets ``"septum_fallback"``, and the septum is the RV endocardial facets whose Cobiveco ridge
Laplace value (0 epicardium, 1 septum; the mean of the facet's vertices) is above 0.5.

The growing runs on the gathered RV endocardium in a canonical order (facets keyed by the
canonical ids of their vertices, `parallel.canonical_ids`; normals and areas from the exact input
coordinates), identically on every rank, so the facets found do not depend on the number of
ranks.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import dolfinx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree

from ..parallel import TIE_RTOL, canonical_ids, dof_coordinates, gather, nearest
from ..surfaces import vertex_to_dof
from .inputs import UVCBoundaries

__all__ = ["MAX_AREA_FRACTION", "MIN_AREA_FRACTION", "T_SEPT", "rv_septum"]

logger = logging.getLogger("cardiac_coordinates")

#: tolerance on neighbouring facet normals, read as ``1 - n·n' < T_SEPT`` (Bayer 2018: 0.05)
T_SEPT = 0.05
#: a plausible septum covers at least this fraction of the RV endocardial area
MIN_AREA_FRACTION = 0.10
#: a plausible septum covers at most this fraction of the RV endocardial area
MAX_AREA_FRACTION = 0.70


@dataclass(frozen=True)
class _Surface:
    """Owned facets of some tags, and the same facets gathered in canonical order.

    ``local``: this rank's owned facets (local indices); ``keys`` (m, 3): canonical vertex ids of
    every facet of all ranks, each row sorted, the rows sorted; ``points`` (m, 3, 3): the vertex
    coordinates in the order of ``keys``; ``inside`` (m, 3): the facet's cell vertex opposite to
    it; ``mine``: the row of ``keys`` of each of ``local``.
    """

    local: np.ndarray
    keys: np.ndarray
    points: np.ndarray
    inside: np.ndarray
    mine: np.ndarray


def _owned_facets(mesh: dolfinx.mesh.Mesh, ffun: dolfinx.mesh.MeshTags, tags: list[int]):
    n_owned = mesh.topology.index_map(mesh.topology.dim - 1).size_local
    f = np.unique(np.concatenate([ffun.find(int(t)) for t in tags] + [np.empty(0, np.int32)]))
    return f[f < n_owned].astype(np.int32)


def _gather_surface(
    mesh: dolfinx.mesh.Mesh, V: dolfinx.fem.FunctionSpace, canon: np.ndarray, facets: np.ndarray
) -> _Surface:
    """Gather the owned ``facets`` of all ranks in canonical order (collective)."""
    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_connectivity(fdim, 0)
    mesh.topology.create_connectivity(fdim, tdim)
    mesh.topology.create_connectivity(tdim, 0)
    f2v = mesh.topology.connectivity(fdim, 0)
    f2c = mesh.topology.connectivity(fdim, tdim)
    c2v = mesh.topology.connectivity(tdim, 0)
    v2d = vertex_to_dof(V)
    x = dof_coordinates(V)
    n = facets.size
    keys = np.empty((n, 3), dtype=np.int64)
    pts = np.empty((n, 3, 3))
    inside = np.empty((n, 3))
    for i, f in enumerate(facets):
        dofs = v2d[f2v.links(f)]
        o = np.argsort(canon[dofs])
        keys[i] = canon[dofs][o]
        pts[i] = x[dofs][o]
        cell = f2c.links(f)[0]  # a boundary facet has one cell
        opp = np.setdiff1d(v2d[c2v.links(cell)], dofs)
        inside[i] = x[opp[0]]
    comm = mesh.comm
    all_keys = gather(comm, keys.reshape(-1, 3))
    all_pts = gather(comm, pts.reshape(-1, 3, 3))
    all_inside = gather(comm, inside.reshape(-1, 3))
    offset = int(np.sum(comm.allgather(n)[: comm.rank]))
    order = np.lexsort(all_keys.T[::-1])
    rank_of = np.empty_like(order)
    rank_of[order] = np.arange(order.size)
    return _Surface(
        local=facets,
        keys=all_keys[order],
        points=all_pts[order],
        inside=all_inside[order],
        mine=rank_of[offset : offset + n],
    )


def _normals_areas(s: _Surface) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals pointing out of the tissue (away from the opposite cell vertex), and areas."""
    p = s.points
    c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    norm = np.linalg.norm(c, axis=1)
    sign = np.where(np.einsum("ij,ij->i", c, p[:, 0] - s.inside) < 0.0, -1.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        n = c * (sign / norm)[:, None]
    return np.nan_to_num(n), 0.5 * norm


def _edge_neighbours(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (i, j), i < j, of facets that share an edge (all pairs at a non-manifold edge)."""
    m = keys.shape[0]
    edges = np.concatenate([keys[:, [0, 1]], keys[:, [0, 2]], keys[:, [1, 2]]])
    owner = np.tile(np.arange(m), 3)
    o = np.lexsort((owner, edges[:, 1], edges[:, 0]))
    edges, owner = edges[o], owner[o]
    same = np.all(edges[1:] == edges[:-1], axis=1)
    starts = np.flatnonzero(np.concatenate([[True], ~same]))
    ends = np.append(starts[1:], edges.shape[0])
    ii, jj = [], []
    for a, b in zip(starts, ends, strict=True):
        if b - a == 2:
            ii.append(owner[a])
            jj.append(owner[a + 1])
        elif b - a > 2:
            for k in range(a, b):
                for q in range(k + 1, b):
                    ii.append(owner[k])
                    jj.append(owner[q])
    return np.asarray(ii, dtype=np.int64), np.asarray(jj, dtype=np.int64)


def _grow(keys: np.ndarray, normals: np.ndarray, seed_vertex: int) -> np.ndarray:
    """Facets reached from those of ``seed_vertex`` over neighbours with ``1 - n·n' < T_SEPT``.

    The connected component of the seed facets in that graph: it does not depend on the order in
    which the facets are visited.
    """
    m = keys.shape[0]
    i, j = _edge_neighbours(keys)
    smooth = 1.0 - np.einsum("ij,ij->i", normals[i], normals[j]) < T_SEPT
    i, j = i[smooth], j[smooth]
    seeds = np.flatnonzero(np.any(keys == seed_vertex, axis=1))
    # one extra node joined to every seed facet, so one search covers them all
    root = m
    rows = np.concatenate([i, j, np.full(seeds.size, root)])
    cols = np.concatenate([j, i, seeds])
    graph = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(m + 1, m + 1)).tocsr()
    reached = breadth_first_order(graph, root, directed=True, return_predecessors=False)
    region = np.zeros(m + 1, dtype=bool)
    region[reached] = True
    return region[:m]


def _seed_vertex(
    s: _Surface,
    lv_points: np.ndarray,
    seed: np.ndarray | None,
) -> int:
    """Canonical id of the seed: the RV endocardial vertex nearest ``seed`` or, by default,
    nearest the LV endocardium; ties to the lowest canonical id."""
    ids, first = np.unique(s.keys.ravel(), return_index=True)  # sorted by canonical id
    pts = s.points.reshape(-1, 3)[first]
    if seed is not None:
        return int(ids[nearest(pts, np.asarray(seed, dtype=float).reshape(1, 3))[0]])
    d, _ = cKDTree(lv_points).query(pts)
    tied = d <= d.min() * (1.0 + TIE_RTOL) + 1e-300
    return int(ids[np.flatnonzero(tied)[0]])


@dataclass(frozen=True)
class _Region:
    """The grown region: per row of ``rv.keys``, ``region``; its ``area_fraction`` of the RV
    endocardium; whether it ``reaches_base``; and the ``seed`` vertex, (3,)."""

    rv: _Surface
    region: np.ndarray
    area_fraction: float
    reaches_base: bool
    seed: np.ndarray

    @property
    def facets(self) -> np.ndarray:
        """This rank's owned facets of the region (local indices), sorted."""
        return np.sort(self.rv.local[self.region[self.rv.mine]]).astype(np.int32)


def _grow_region(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    seed: np.ndarray | None,
    V: dolfinx.fem.FunctionSpace,
) -> _Region:
    """Region growing on the gathered RV endocardium (collective, the same on every rank)."""
    canon = canonical_ids(V)
    rv = _gather_surface(mesh, V, canon, _owned_facets(mesh, ffun, [b.rv_endo]))
    lv = _gather_surface(mesh, V, canon, _owned_facets(mesh, ffun, [b.lv_endo]))
    base_tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
    base = _gather_surface(mesh, V, canon, _owned_facets(mesh, ffun, base_tags))
    # the same on every rank from here on, so a raise is not rank-local
    if rv.keys.shape[0] == 0 or lv.keys.shape[0] == 0:
        raise ValueError("the RV septum needs RV_ENDO and LV_ENDO facets")
    normals, areas = _normals_areas(rv)
    sv = _seed_vertex(rv, lv.points.reshape(-1, 3), seed)
    region = _grow(rv.keys, normals, sv)
    # gathered values in canonical order: fsum is exact, so the same bits on every rank
    fraction = math.fsum(areas[region]) / math.fsum(areas)
    return _Region(
        rv=rv,
        region=region,
        area_fraction=float(fraction),
        reaches_base=bool(np.isin(rv.keys[region], base.keys).any()),
        seed=rv.points.reshape(-1, 3)[np.flatnonzero(rv.keys.ravel() == sv)[0]].copy(),
    )


def rv_septum(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    seed: np.ndarray | None = None,
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """The RV septum: local indices of the owned facets of ``mesh`` on it, sorted.

    The facets tagged ``b.rv_septum`` when that marker is given; else the region grown on the RV
    endocardium (see the module docstring) from the RV endocardial vertex nearest ``seed`` (a
    point, (3,)) or, by default, nearest the LV endocardium. ``info`` (if given) then gets
    ``"septum_seed"``, the seed vertex used as ``[x, y, z]`` in plain floats. An implausible
    region is replaced by the ridge-Laplace septum, with one warning and
    ``info["septum_fallback"]``: ``{"reason": str, "area_fraction": float, "reaches_base":
    bool}`` (of the grown region). Collective; the same facets on any number of ranks (up to the
    Krylov solves of the fallback).
    """
    if b.rv_septum is not None:
        return _owned_facets(mesh, ffun, [b.rv_septum])

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    g = _grow_region(mesh, ffun, b, seed, V)
    if info is not None:
        info["septum_seed"] = [float(v) for v in g.seed]
    reason = None
    if g.reaches_base:
        reason = "the region grown from the seed reaches the base"
    elif not MIN_AREA_FRACTION <= g.area_fraction <= MAX_AREA_FRACTION:
        reason = (
            f"the region grown from the seed covers {g.area_fraction:.1%} of the RV endocardial "
            f"area (plausible: {MIN_AREA_FRACTION:.0%} to {MAX_AREA_FRACTION:.0%})"
        )
    if reason is None:
        return g.facets
    if mesh.comm.rank == 0:
        logger.warning(
            "RV septum: %s; using the RV endocardial facets with ridge Laplace > 0.5 instead "
            "(an RV_SEPTUM marker or a seed point can override)",
            reason,
        )
    if info is not None:
        info["septum_fallback"] = {
            "reason": reason,
            "area_fraction": g.area_fraction,
            "reaches_base": g.reaches_base,
        }
    region = _ridge_septum(V, ffun, b, g.rv)
    return np.sort(g.rv.local[region[g.rv.mine]]).astype(np.int32)


def _ridge_septum(
    V: dolfinx.fem.FunctionSpace, ffun: dolfinx.mesh.MeshTags, b: UVCBoundaries, rv: _Surface
) -> np.ndarray:
    """Per gathered RV facet: the mean ridge Laplace value of its vertices is above 0.5."""
    from ..transmural import ridge_laplace
    from ..transventricular import transventricular

    septum = transventricular(V, ffun, b)
    r = ridge_laplace(V, ffun, b, septum, "cobiveco")
    mesh = V.mesh
    fdim = mesh.topology.dim - 1
    f2v = mesh.topology.connectivity(fdim, 0)
    v2d = vertex_to_dof(V)
    vals = np.array([r.x.array[v2d[f2v.links(f)]].mean() for f in rv.local], dtype=float)
    out = np.zeros(rv.keys.shape[0], dtype=bool)
    out[rv.mine] = vals > 0.5
    # each facet is owned by one rank: OR over the ranks gives the gathered flags
    return gather(mesh.comm, out.astype(np.int8)).reshape(mesh.comm.size, -1).max(axis=0) > 0
