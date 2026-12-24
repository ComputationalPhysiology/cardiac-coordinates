"""The RV septum: the septal part of the RV endocardium, from a marker, the ridge Laplace or
region growing.

- With an ``RV_SEPTUM`` marker (`UVCBoundaries.rv_septum`), its facets.
- Default (``septum_method="laplace"``): the RV endocardial facets whose Cobiveco ridge Laplace
  value (0 epicardium, 1 septum, `transmural.ridge_laplace`; the mean of the facet's vertices) is
  above 0.5.
- Opt-in (``septum_method="normals"``): Bayer et al. 2018's region growing (§2.2). From a seed
  vertex on the RV endocardium, its facets start the region, and a neighbouring RV endocardial
  facet (sharing an edge) joins when the unit normals of the two facets satisfy
  ``1 - n·n' < t_sept``. The seed is the RV endocardial vertex nearest the LV endocardium unless
  the user gives a point (then the RV endocardial vertex nearest that point). A region covering
  less than `MIN_AREA_FRACTION` or more than `MAX_AREA_FRACTION` of the RV endocardial area is
  implausible: a warning is logged once (rank 0, logger ``cardiac_coordinates``), ``info`` gets
  ``"septum_fallback"`` and the Laplace default is used.

Why the paper's method is not the default: on Cobiveco's example ``geo1`` the ridge Laplace septum
matches the RV septum of ``@uvc``'s input (surface class 6) with a Jaccard index of 0.952 by area.
The region growing with the paper's T_SEPT = 0.05 (read as ``1 - n·n'``; the paper says "0.05 for
the dot product of neighbouring normals", which leaves the reading open) leaks over 99% of geo1's
RV endocardium from any seed (Jaccard 0.28), and the default seed lies on the basal rim there.
From a seed inside the septum, ``t_sept = 0.005`` gives Jaccard 0.957, so the opt-in's default
`T_SEPT` is 0.005, measured on geo1, not the paper's 0.05. A region reaching the base is not
rejected: the septum runs up to the basal rim.

The growing runs on the gathered RV endocardium in a canonical order (facets keyed by the
canonical ids of their vertices, `parallel.canonical_ids`; normals and areas from the exact input
coordinates), identically on every rank, so the region does not depend on the number of ranks.
The Laplace septum is the same up to the Krylov solves.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Literal

import dolfinx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree

from ..cells import is_hex
from ..parallel import TIE_RTOL, canonical_ids, dof_coordinates, gather, nearest
from ..surfaces import vertex_to_dof
from .inputs import UVCBoundaries, cobiveco_tags

__all__ = ["MAX_AREA_FRACTION", "MIN_AREA_FRACTION", "T_SEPT", "SeptumMethod", "rv_septum"]

logger = logging.getLogger("cardiac_coordinates")

SeptumMethod = Literal["laplace", "normals"]

#: default ``t_sept`` of the region growing, read as ``1 - n·n' < t_sept``: measured on geo1
#: (Bayer 2018 uses 0.05, which leaks there; see the module docstring)
T_SEPT = 0.005
#: a plausible grown septum covers at least this fraction of the RV endocardial area
MIN_AREA_FRACTION = 0.10
#: a plausible grown septum covers at most this fraction of the RV endocardial area
MAX_AREA_FRACTION = 0.70


@dataclass(frozen=True)
class _Surface:
    """Owned facets of some tags, and the same facets gathered in canonical order.

    ``local``: this rank's owned facets (local indices); ``keys`` (m, k): canonical vertex ids of
    every facet of all ranks, each row sorted (k = 3) or a quad in canonical cyclic form (k = 4,
    hexahedra), the rows sorted; ``points`` (m, k, 3): the vertex coordinates in the order of
    ``keys``; ``inside`` (m, 3): the facet's cell vertex opposite to it (hexahedra: the mean of the
    opposite face); ``mine``: the row of ``keys`` of each of ``local``.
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
    k = 4 if is_hex(mesh) else 3
    keys = np.empty((n, k), dtype=np.int64)
    pts = np.empty((n, k, 3))
    inside = np.empty((n, 3))
    for i, f in enumerate(facets):
        dofs = v2d[f2v.links(f)]
        if k == 3:
            o = np.argsort(canon[dofs])
        else:  # a quad (tensor order) in canonical cyclic form: smallest id first, then the
            # smaller of its two neighbours (`rotational._canonical_quads`)
            cyc = dofs[[0, 1, 3, 2]]
            r = int(np.argmin(canon[cyc]))
            o4 = (r + np.arange(4)) % 4
            if canon[cyc[o4[1]]] > canon[cyc[o4[3]]]:
                o4 = o4[[0, 3, 2, 1]]
            o = np.array([0, 1, 3, 2])[o4]
        keys[i] = canon[dofs][o]
        pts[i] = x[dofs][o]
        cell = f2c.links(f)[0]  # a boundary facet has one cell
        opp = np.setdiff1d(v2d[c2v.links(cell)], dofs)
        # tetrahedra: the opposite vertex; hexahedra: the mean of the opposite face (sorted ids)
        opp = opp[np.argsort(canon[opp])]
        inside[i] = x[opp].sum(axis=0) / len(opp) if k == 4 else x[opp[0]]
    comm = mesh.comm
    all_keys = gather(comm, keys.reshape(-1, k))
    all_pts = gather(comm, pts.reshape(-1, k, 3))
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
    """Unit normals pointing out of the tissue (away from the opposite cell vertex), and areas.
    A quad (cyclic order) has the vector area of its diagonals, half their cross product."""
    p = s.points
    if p.shape[1] == 4:
        c = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    else:
        c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    norm = np.linalg.norm(c, axis=1)
    sign = np.where(np.einsum("ij,ij->i", c, p[:, 0] - s.inside) < 0.0, -1.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        n = c * (sign / norm)[:, None]
    return np.nan_to_num(n), 0.5 * norm


def _edge_neighbours(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (i, j), i < j, of facets that share an edge (all pairs at a non-manifold edge)."""
    m, k = keys.shape
    if k == 4:  # quads in cyclic order: their sides
        edges = np.sort(np.concatenate([keys[:, [j, (j + 1) % 4]] for j in range(4)]), axis=1)
    else:
        edges = np.concatenate([keys[:, [0, 1]], keys[:, [0, 2]], keys[:, [1, 2]]])
    owner = np.tile(np.arange(m), k)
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


def _grow(keys: np.ndarray, normals: np.ndarray, seed_vertex: int, t_sept: float) -> np.ndarray:
    """Facets reached from those of ``seed_vertex`` over neighbours with ``1 - n·n' < t_sept``.

    The connected component of the seed facets in that graph: it does not depend on the order in
    which the facets are visited.
    """
    m = keys.shape[0]
    i, j = _edge_neighbours(keys)
    smooth = 1.0 - np.einsum("ij,ij->i", normals[i], normals[j]) < t_sept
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
    endocardium; and the ``seed`` vertex, (3,)."""

    rv: _Surface
    region: np.ndarray
    area_fraction: float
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
    t_sept: float = T_SEPT,
) -> _Region:
    """Region growing on the gathered RV endocardium (collective, the same on every rank)."""
    canon = canonical_ids(V)
    rv = _gather_surface(mesh, V, canon, _owned_facets(mesh, ffun, [b.rv_endo]))
    lv = _gather_surface(mesh, V, canon, _owned_facets(mesh, ffun, [b.lv_endo]))
    # the same on every rank from here on, so a raise is not rank-local
    if rv.keys.shape[0] == 0 or lv.keys.shape[0] == 0:
        raise ValueError("the RV septum needs RV_ENDO and LV_ENDO facets")
    normals, areas = _normals_areas(rv)
    sv = _seed_vertex(rv, lv.points.reshape(-1, 3), seed)
    region = _grow(rv.keys, normals, sv, t_sept)
    # gathered values in canonical order: fsum is exact, so the same bits on every rank
    fraction = math.fsum(areas[region]) / math.fsum(areas)
    return _Region(
        rv=rv,
        region=region,
        area_fraction=float(fraction),
        seed=rv.points.reshape(-1, 3)[np.flatnonzero(rv.keys.ravel() == sv)[0]].copy(),
    )


def _ridge_values(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    facets: np.ndarray,
    petsc_options: dict | None = None,
) -> np.ndarray:
    """The Cobiveco ridge Laplace value (mean of the vertices) of each of the local ``facets``
    (on `inputs.cobiveco_tags`). Collective (two Laplace solves, with ``petsc_options``)."""
    from ..transmural import ridge_laplace
    from ..transventricular import transventricular

    tags = cobiveco_tags(V.mesh, ffun, b)
    r = ridge_laplace(
        V, tags, b, transventricular(V, tags, b, petsc_options), "cobiveco", petsc_options
    )
    mesh = V.mesh
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, 0)
    f2v = mesh.topology.connectivity(fdim, 0)
    v2d = vertex_to_dof(V)
    return np.array([r.x.array[v2d[f2v.links(f)]].mean() for f in facets], dtype=float)


def _laplace_septum(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    petsc_options: dict | None = None,
) -> np.ndarray:
    rv = _owned_facets(V.mesh, ffun, [b.rv_endo])
    return np.sort(rv[_ridge_values(V, ffun, b, rv, petsc_options) > 0.5]).astype(np.int32)


def rv_septum(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    septum_method: SeptumMethod = "laplace",
    t_sept: float = T_SEPT,
    seed: np.ndarray | None = None,
    info: dict[str, Any] | None = None,
    petsc_options: dict | None = None,
) -> np.ndarray:
    """The RV septum: local indices of the owned facets of ``mesh`` on it, sorted.

    The facets tagged ``b.rv_septum`` when that marker is given (``septum_method``, ``t_sept``
    and ``seed`` are then unused). Else, by ``septum_method`` (see the module docstring for why
    ``"laplace"`` is the default and not the paper's method):

    - ``"laplace"``: the RV endocardial facets with a Cobiveco ridge Laplace value above 0.5.
    - ``"normals"``: Bayer 2018's region growing with ``1 - n·n' < t_sept`` (default 0.005,
      measured on Cobiveco's geo1; the paper's value is 0.05) from the RV endocardial vertex
      nearest ``seed`` (a point, (3,)) or, by default, nearest the LV endocardium. A region
      covering less than 10% or more than 70% of the RV endocardial area is replaced by the
      Laplace septum, with one warning (rank 0) and ``info["septum_fallback"]``:
      ``{"reason": str, "area_fraction": float}``.

    ``info`` (if given) gets ``"septum_method"``, the method that made the result (``"marker"``,
    ``"laplace"`` or ``"normals"``), and with ``"normals"`` requested also ``"septum_seed"`` (the
    seed vertex, ``[x, y, z]``), ``"septum_t_sept"`` and ``"septum_area_fraction"`` (of the
    grown region), all plain Python values. ``petsc_options``: of the two Laplace solves of the
    Laplace septum (default `solvers.default_petsc_options`). Collective; the same facets on any
    number of ranks (the Laplace septum up to its Krylov solves).

    Raises
    ------
    ValueError
        For an unknown ``septum_method`` or a ``t_sept`` that is not positive (on every rank).
    """
    if septum_method not in ("laplace", "normals"):
        raise ValueError(f"septum_method must be 'laplace' or 'normals', got {septum_method!r}")
    if not t_sept > 0.0:
        raise ValueError(f"t_sept must be positive, got {t_sept}")
    out: dict[str, Any] = {}
    if b.rv_septum is not None:
        out["septum_method"] = "marker"
        facets = _owned_facets(mesh, ffun, [b.rv_septum])
    else:
        V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
        facets = None
        if septum_method == "normals":
            g = _grow_region(mesh, ffun, b, seed, V, t_sept)
            out["septum_seed"] = [float(v) for v in g.seed]
            out["septum_t_sept"] = float(t_sept)
            out["septum_area_fraction"] = g.area_fraction
            if MIN_AREA_FRACTION <= g.area_fraction <= MAX_AREA_FRACTION:
                out["septum_method"] = "normals"
                facets = g.facets
            else:
                reason = (
                    f"the region grown with t_sept={t_sept:g} covers {g.area_fraction:.1%} of "
                    f"the RV endocardial area (plausible: {MIN_AREA_FRACTION:.0%} to "
                    f"{MAX_AREA_FRACTION:.0%})"
                )
                if mesh.comm.rank == 0:
                    logger.warning(
                        "RV septum: %s; using the RV endocardial facets with ridge Laplace > "
                        "0.5 instead (another t_sept or seed point, or an RV_SEPTUM marker, "
                        "can override)",
                        reason,
                    )
                out["septum_fallback"] = {"reason": reason, "area_fraction": g.area_fraction}
        if facets is None:
            out["septum_method"] = "laplace"
            facets = _laplace_septum(V, ffun, b, petsc_options)
    if info is not None:
        info.update(out)
    return facets
