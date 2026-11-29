"""Isosurfaces of P1 fields on tetrahedra and isolines on triangle surfaces (pure numpy).

Replaces VTK's contour and connectivity filters. Values equal to the level count as "above", so
edges shared by neighbouring cells always give the same vertex and no degenerate triangles.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as _cc

__all__ = ["Isosurface", "connected_components", "isolines", "isosurface", "merge"]


@dataclass(frozen=True)
class Isosurface:
    """Triangle mesh of a level set. Vertex i lies on the edge ``edges[i] = (k0, k1)`` of parent
    vertex keys (k0 < k1) at ``(1 - t[i]) * p(k0) + t[i] * p(k1)``; a nodal field f interpolates
    as ``(1 - t) * f[k0] + t * f[k1]``. Triangle orientation is not defined."""

    points: np.ndarray
    triangles: np.ndarray
    edges: np.ndarray
    t: np.ndarray


# (local vertex a, b) of the six tet edges
_TET_EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])


def _case_table() -> tuple[np.ndarray, np.ndarray]:
    """For each of the 16 above/below masks: triangles as indices into the 6 tet edges (padded
    with -1), shape (16, 2, 3)."""
    eid = {tuple(e): i for i, e in enumerate(_TET_EDGES)}

    def edge(a, b):
        return eid[(min(a, b), max(a, b))]

    table = -np.ones((16, 2, 3), dtype=np.int64)
    for mask in range(16):
        above = [v for v in range(4) if mask >> v & 1]
        below = [v for v in range(4) if not mask >> v & 1]
        if len(above) in (1, 3):
            lone = above[0] if len(above) == 1 else below[0]
            others = [v for v in range(4) if v != lone]
            table[mask, 0] = [edge(lone, o) for o in others]
        elif len(above) == 2:
            a, b = above
            c, d = below
            q = [edge(a, c), edge(a, d), edge(b, d), edge(b, c)]
            table[mask, 0] = q[0], q[1], q[2]
            table[mask, 1] = q[0], q[2], q[3]
    return table, np.array([(t[:, 0] >= 0).sum() for t in table])


_TABLE, _NTRI = _case_table()


def _empty() -> Isosurface:
    return Isosurface(
        np.zeros((0, 3)),
        np.zeros((0, 3), dtype=np.int64),
        np.zeros((0, 2), dtype=np.int64),
        np.zeros(0),
    )


def isosurface(
    points: np.ndarray,
    tets: np.ndarray,
    values: np.ndarray,
    level: float,
    keys: np.ndarray | None = None,
) -> Isosurface:
    """Marching tetrahedra on P1 ``values`` (n,) at ``level``.

    ``keys`` (n,) are the parent vertex ids (default ``arange(n)``) used to identify cut edges, so
    pieces computed on different ranks merge with :func:`merge`.
    """
    points = np.asarray(points, dtype=float)
    tets = np.asarray(tets)
    values = np.asarray(values, dtype=float)
    keys = np.arange(len(points)) if keys is None else np.asarray(keys)
    above = values[tets] >= level
    mask = (above * (1 << np.arange(4))).sum(axis=1)
    ntri = _NTRI[mask]
    sel = np.flatnonzero(ntri > 0)
    if sel.size == 0:
        return _empty()
    # one row per triangle: (tet, edge ids of its three corners)
    tri_tet = np.repeat(sel, ntri[sel])
    first = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(ntri[sel])[:-1]])
    which = np.arange(len(tri_tet)) - np.repeat(first, ntri[sel])
    tri_edges = _TABLE[mask[tri_tet], which]  # (m, 3)
    a_loc = _TET_EDGES[tri_edges, 0]
    b_loc = _TET_EDGES[tri_edges, 1]
    va = tets[tri_tet[:, None], a_loc]
    vb = tets[tri_tet[:, None], b_loc]
    swap = keys[va] > keys[vb]
    v0 = np.where(swap, vb, va).ravel()
    v1 = np.where(swap, va, vb).ravel()
    return _build(points, values, keys, v0, v1, level, len(tri_tet))


def _build(points, values, keys, v0, v1, level, ntri) -> Isosurface:
    """Unique cut edges (v0, v1 vertex indices, keys[v0] < keys[v1]) -> Isosurface."""
    ekeys = np.stack([keys[v0], keys[v1]], axis=1)
    uniq, first, inv = np.unique(ekeys, axis=0, return_index=True, return_inverse=True)
    v0u, v1u = v0[first], v1[first]
    f0, f1 = values[v0u], values[v1u]
    t = (level - f0) / (f1 - f0)
    pts = (1 - t)[:, None] * points[v0u] + t[:, None] * points[v1u]
    return Isosurface(pts, inv.reshape(ntri, 3), uniq, t)


def merge(pieces: Sequence[Isosurface]) -> Isosurface:
    """Concatenate pieces, identifying vertices that lie on the same parent edge."""
    pieces = [p for p in pieces if len(p.points)]
    if not pieces:
        return _empty()
    edges = np.concatenate([p.edges for p in pieces])
    pts = np.concatenate([p.points for p in pieces])
    t = np.concatenate([p.t for p in pieces])
    offsets = np.cumsum([0] + [len(p.points) for p in pieces[:-1]])
    tris = np.concatenate([p.triangles + o for p, o in zip(pieces, offsets)])
    uniq, first, inv = np.unique(edges, axis=0, return_index=True, return_inverse=True)
    return Isosurface(pts[first], inv.reshape(-1)[tris], uniq, t[first])


def connected_components(triangles: np.ndarray) -> np.ndarray:
    """Component id (0..k-1) of each triangle; triangles are connected through shared vertices."""
    triangles = np.asarray(triangles)
    if len(triangles) == 0:
        return np.zeros(0, dtype=np.int64)
    n = triangles.max() + 1
    rows = np.repeat(triangles[:, 0], 2)
    cols = triangles[:, 1:].ravel()
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, label = _cc(g, directed=False)
    _, ids = np.unique(label[triangles[:, 0]], return_inverse=True)
    return ids.astype(np.int64)


_TRI_EDGES = np.array([(0, 1), (1, 2), (0, 2)])


def isolines(
    points: np.ndarray, triangles: np.ndarray, values: np.ndarray, level: float
) -> list[np.ndarray]:
    """Marching triangles on P1 ``values``; returns one ordered polyline (k, 3) per connected
    component of the level set. A closed loop repeats its first point at the end; open lines
    (ending on a surface boundary) do not."""
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(triangles)
    values = np.asarray(values, dtype=float)
    above = values[triangles] >= level
    cut = above[:, _TRI_EDGES[:, 0]] != above[:, _TRI_EDGES[:, 1]]  # (m, 3)
    sel = np.flatnonzero(cut.sum(axis=1) == 2)
    if sel.size == 0:
        return []
    ce = cut[sel]
    # the two cut edges of every selected triangle, in increasing edge order
    e_idx = np.argsort(~ce, axis=1, kind="stable")[:, :2]
    va = triangles[sel[:, None], _TRI_EDGES[e_idx, 0]]
    vb = triangles[sel[:, None], _TRI_EDGES[e_idx, 1]]
    lo, hi = np.minimum(va, vb), np.maximum(va, vb)
    uniq, inv = np.unique(np.stack([lo.ravel(), hi.ravel()], axis=1), axis=0, return_inverse=True)
    seg = inv.reshape(-1, 2)
    f0, f1 = values[uniq[:, 0]], values[uniq[:, 1]]
    t = (level - f0) / (f1 - f0)
    pts = (1 - t)[:, None] * points[uniq[:, 0]] + t[:, None] * points[uniq[:, 1]]

    nv = len(uniq)
    nbr = -np.ones((nv, 2), dtype=np.int64)  # at most two neighbours on a manifold surface
    deg = np.zeros(nv, dtype=np.int64)
    for a, b in ((0, 1), (1, 0)):
        for s_a, s_b in zip(seg[:, a], seg[:, b]):
            if deg[s_a] < 2:
                nbr[s_a, deg[s_a]] = s_b
            deg[s_a] += 1
    # components of the segment graph
    g = coo_matrix((np.ones(len(seg)), (seg[:, 0], seg[:, 1])), shape=(nv, nv))
    ncomp, label = _cc(g, directed=False)
    lines = []
    for c in range(ncomp):
        members = np.flatnonzero(label == c)
        ends = members[deg[members] == 1]
        start = ends[0] if len(ends) else members[0]
        order = [start]
        prev, cur = -1, start
        while True:
            nxt = next((n for n in nbr[cur] if n >= 0 and n != prev), -1)
            if nxt < 0 or nxt == start:
                break
            order.append(nxt)
            prev, cur = cur, nxt
        if len(ends) == 0:
            order.append(start)
        lines.append(pts[order])
    return lines
