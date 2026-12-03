"""Geodesic distance and shortest geodesic paths on a triangle surface (numpy only).

The same method as ``@uvc``'s ``computeApicobasal.m``, which calls numerical-tours'
``perform_fast_marching_mesh`` and ``compute_geodesic_mesh(..., 'continuous')`` (G. Peyré). This
module is an independent implementation of the published algorithms, not a translation of that
code (numerical-tours has no licence file):

- `fast_marching`: first-order fast marching on triangle meshes (Kimmel & Sethian 1998, PNAS 95,
  8431). A vertex's tentative distance is the smallest update over its triangles from the two
  other vertices of the triangle (the planar wave front through them, if it comes from inside the
  triangle, else the edge lengths, Dijkstra-like). In a triangle with an obtuse angle at the
  updated vertex the update is split: the mesh is unfolded across the opposite edge until a
  vertex lands in the region from which both partial angles are acute (at most `MAX_UNFOLD`
  triangles; Kimmel & Sethian §4), and the two acute virtual triangles give the update. As in
  ``perform_fast_marching_mesh``, the updates use every vertex that has a value (tentative or
  final), and every source starts its own front: a triangle update from two vertices needs both
  to be reached from the same source (otherwise the edge updates are used). See
  ``fronts`` of `fast_marching`. The vertex found by unfolding is used whatever its front, as
  in the reference (deliberate, for parity). Degenerate triangles (a zero-length edge) give edge
  updates only; a right angle (cos = 0) counts as acute, as in the reference.
- `trace_geodesic`: the path of steepest descent of the distance, from a vertex down to a source,
  through the triangles: in each triangle the gradient of the linear interpolant of the
  distance is followed from the current point on an edge to the edge where it leaves the
  triangle; when it leaves through a vertex or the triangle's far side cannot be reached, the
  path jumps to the lower vertex of the edge and steps to its neighbour of smallest distance
  (``compute_geodesic_mesh``'s ``'continuous'`` method). It stops at a point of distance 0 or
  when the distance stops decreasing. One change: where that fallback vertex is no lower than
  the current point (``compute_geodesic_mesh`` stops there, above the source, e.g. when the
  level sets run along edges), the path goes on from its lowest neighbour if that is lower. Where
  the reference reaches the source the path is unchanged. `Path.stop` says why a trace ended,
  and `descend_on_vertices` finishes a trace that did not reach a source.

Everything is deterministic for given arrays (ties go to the lower vertex index), so callers can
run it on surface data gathered in a canonical order and get the same result on any number of
ranks.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "MAX_UNFOLD",
    "Path",
    "descend_on_vertices",
    "fast_marching",
    "surface_geodesic",
    "trace_geodesic",
]

#: the unfolding of an obtuse triangle crosses at most this many triangles (then the obtuse
#: triangle is used as it is)
MAX_UNFOLD = 50

_FAR, _TRIAL, _DEAD = 0, 1, 2


@dataclass(frozen=True)
class Path:
    """A path on a triangle surface as points on edges.

    Point ``k`` is ``weights[k] * points[edges[k, 0]] + (1 - weights[k]) * points[edges[k, 1]]``,
    so a value given at the vertices is interpolated along the path the same way.

    ``stop``: why the trace ended: ``"source"`` (a point of distance 0), ``"stalled"`` (the
    distance stopped decreasing before reaching 0) or ``"max_steps"``.
    """

    edges: np.ndarray
    weights: np.ndarray
    stop: str = "source"

    def interpolate(self, values: np.ndarray) -> np.ndarray:
        """Values at the path points of a field given per vertex ((n,) or (n, k))."""
        values = np.asarray(values, dtype=float)
        w = self.weights.reshape((-1,) + (1,) * (values.ndim - 1))
        return w * values[self.edges[:, 0]] + (1.0 - w) * values[self.edges[:, 1]]


class _Topology:
    """Vertex neighbours, the triangles of each vertex and the triangles of each edge."""

    def __init__(self, n: int, triangles: np.ndarray) -> None:
        t = np.asarray(triangles, dtype=np.int64)
        self.triangles = t
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        e.sort(axis=1)
        tri_of = np.tile(np.arange(t.shape[0]), 3)
        key = e[:, 0] * n + e[:, 1]
        o = np.argsort(key, kind="stable")
        key, tri_of = key[o], tri_of[o]
        # edge -> its triangles: the first two (a manifold surface has at most two; at a
        # non-manifold edge the others are ignored)
        self.edge_tris: dict[int, tuple[int, int]] = {}
        start = 0
        for i in range(1, key.size + 1):
            if i == key.size or key[i] != key[start]:
                tris = tri_of[start:i]
                self.edge_tris[int(key[start])] = (
                    int(tris[0]),
                    int(tris[1]) if tris.size > 1 else -1,
                )
                start = i
        self.n = n
        und = np.unique(e, axis=0)
        both = np.concatenate([und, und[:, ::-1]])
        both = both[np.lexsort((both[:, 1], both[:, 0]))]
        ptr = np.searchsorted(both[:, 0], np.arange(n + 1))
        self.nbrs = [both[ptr[i] : ptr[i + 1], 1].tolist() for i in range(n)]
        vt = np.argsort(t.ravel(), kind="stable")
        vptr = np.searchsorted(t.ravel()[vt], np.arange(n + 1))
        self.vtris = [(vt[vptr[i] : vptr[i + 1]] // 3).tolist() for i in range(n)]
        self.tlist = t.tolist()

    def other_triangle(self, tri: int, i: int, j: int) -> int:
        """The triangle across edge (i, j) from ``tri``, or -1."""
        a, b = (i, j) if i < j else (j, i)
        t0, t1 = self.edge_tris[a * self.n + b]
        return t1 if t0 == tri else t0

    def third(self, tri: int, i: int, j: int) -> int:
        a, b, c = self.tlist[tri]
        return a if (a != i and a != j) else (b if (b != i and b != j) else c)


def _two_point_update(d1: float, d2: float, a: float, b: float, cos: float) -> float:
    """Distance at a vertex C from vertices A (distance ``d1``, edge length ``b`` = |CA|) and B
    (``d2``, ``a`` = |CB|) with angle arccos(``cos``) at C: the planar front through A and B when
    it reaches C from inside the triangle (Kimmel & Sethian 1998, eq. for the acute triangle),
    else the smaller edge update."""
    u = d2 - d1

    def below_upper(r: float) -> bool:
        # r < a / cos without dividing by cos (a / 0 = +inf, as in the C++ of the reference)
        if cos > 0.0:
            return r * cos < a
        return cos == 0.0 or r * cos > a

    sin2 = max(1.0 - cos * cos, 0.0)
    f2 = a * a + b * b - 2.0 * a * b * cos
    f1 = b * u * (a * cos - b)
    f0 = b * b * (u * u - a * a * sin2)
    disc = f1 * f1 - f0 * f2
    t = -math.inf
    if disc >= 0.0:
        if abs(f2) > 1e-9:
            r = math.sqrt(disc)
            t = (-f1 - r) / f2
            if t < u or (
                t != 0.0 and (b * (t - u) / t < a * cos or not below_upper(b * (t - u) / t))
            ):
                t = (-f1 + r) / f2
        elif f1 != 0.0:
            t = -f0 / f1
    # upwind: the front comes from inside the triangle
    if t > u and t != 0.0 and a * cos < b * (t - u) / t and below_upper(b * (t - u) / t):
        return t + d1
    return min(b + d1, a + d2)


def _unfold(
    top: _Topology, x3: np.ndarray, tri: int, c: int, v1: int, v2: int
) -> tuple[int, float, float, float] | None:
    """For the triangle ``tri`` with an obtuse angle at ``c``: unfold the triangles across the
    edge (v1, v2) into the plane of ``tri`` until a vertex lies where it makes acute angles with
    both edges c-v1 and c-v2. Returns (vertex, its distance to c in the unfolding, cos of the
    angle to c-v1, cos of the angle to c-v2), or None (no such vertex within `MAX_UNFOLD`
    triangles, or the surface ends)."""
    e1 = x3[v1] - x3[c]
    e2 = x3[v2] - x3[c]
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    cos = float(e1 @ e2) / (l1 * l2)
    sin = math.sqrt(max(1.0 - cos * cos, 0.0))
    # 2D: c at the origin, v1 on the x axis, v2 above it
    d1 = np.array([1.0, 0.0])
    d2 = np.array([cos, sin])
    p1, p2 = l1 * d1, l2 * d2
    prev = np.zeros(2)  # the vertex on this side of the current edge (c, at first)
    a, b = v1, v2
    cur = top.other_triangle(tri, v1, v2)
    for _ in range(MAX_UNFOLD):
        if cur < 0:
            return None
        v = top.third(cur, a, b)
        # place v across the edge (a, b) from prev, with its exact lengths to a and b
        la = float(np.linalg.norm(x3[v] - x3[a]))
        lb = float(np.linalg.norm(x3[v] - x3[b]))
        ab = p2 - p1
        lab = float(np.linalg.norm(ab))
        if lab == 0.0:  # coincident vertices: no unfolding
            return None
        ex = ab / lab
        ey = np.array([-ex[1], ex[0]])
        if ey @ (prev - p1) > 0.0:
            ey = -ey
        s = (la * la - lb * lb + lab * lab) / (2.0 * lab)
        h = math.sqrt(max(la * la - s * s, 0.0))
        p = p1 + s * ex + h * ey
        # acute with both edges: p . d1 > 0 and p . d2 > 0
        if p @ d1 > 0.0 and p @ d2 > 0.0:
            r = float(np.linalg.norm(p))
            if r == 0.0:
                return None
            return v, r, float(p @ d1) / r, float(p @ d2) / r
        if p @ d1 <= 0.0:
            # beyond the normal of c-v1 on the v2 side: continue across (a, v)
            nxt = top.other_triangle(cur, a, v)
            prev, b, p2 = p2, v, p
        else:
            nxt = top.other_triangle(cur, b, v)
            prev, a, p1 = p1, v, p
        cur = nxt
    return None


def fast_marching(
    points: np.ndarray, triangles: np.ndarray, sources: np.ndarray, fronts: str = "per_source"
) -> np.ndarray:
    """Geodesic distance from the ``sources`` (vertex indices) to every vertex of the surface
    (``points`` (n, 3), ``triangles`` (m, 3)); ``inf`` where no source can be reached.

    ``fronts``: ``"per_source"`` (as ``perform_fast_marching_mesh``): every source starts its own
    front and a two-vertex update needs both vertices from the same front; ``"single"``: all
    sources form one front (the distance to the source set).
    """
    if fronts not in ("per_source", "single"):
        raise ValueError(f"fronts must be 'per_source' or 'single', got {fronts!r}")
    x3 = np.asarray(points, dtype=float).reshape(-1, 3)
    n = x3.shape[0]
    top = _Topology(n, triangles)
    xs = x3.tolist()
    dist = [math.inf] * n
    state = [_FAR] * n
    front = [-1] * n
    heap: list[tuple[float, int]] = []
    for s in sorted({int(v) for v in np.asarray(sources).ravel()}):
        dist[s] = 0.0
        state[s] = _TRIAL
        front[s] = s if fronts == "per_source" else 0
        heap.append((0.0, s))
    heapq.heapify(heap)

    def length(i: int, j: int) -> float:
        p, q = xs[i], xs[j]
        return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2)

    def update(tri: int, c: int, f: int) -> float:
        a_, b_, c_ = top.tlist[tri]
        v1, v2 = (b_, c_) if a_ == c else ((a_, c_) if b_ == c else (a_, b_))
        if dist[v1] > dist[v2]:
            v1, v2 = v2, v1
        if state[v1] == _FAR and state[v2] == _FAR:
            return math.inf
        ok1 = state[v1] != _FAR and front[v1] == f
        ok2 = state[v2] != _FAR and front[v2] == f
        b = length(c, v1)
        a = length(c, v2)
        d1, d2 = dist[v1], dist[v2]
        if ok1 and not ok2:
            return d1 + b
        if ok2 and not ok1:
            return d2 + a
        if not (ok1 and ok2):
            return math.inf
        if a == 0.0 or b == 0.0:  # a degenerate triangle: edge updates only
            return min(d1 + b, d2 + a)
        p, q, r = xs[c], xs[v1], xs[v2]
        cos = (
            (q[0] - p[0]) * (r[0] - p[0])
            + (q[1] - p[1]) * (r[1] - p[1])
            + (q[2] - p[2]) * (r[2] - p[2])
        ) / (a * b)
        if cos < 0.0:
            u = _unfold(top, x3, tri, c, v1, v2)
            if u is not None and state[u[0]] != _FAR:
                v3, cc, cos1, cos2 = u
                d3 = dist[v3]
                return min(
                    _two_point_update(d1, d3, cc, b, cos1),
                    _two_point_update(d3, d2, a, cc, cos2),
                )
        return _two_point_update(d1, d2, a, b, cos)

    while heap:
        d, cur = heapq.heappop(heap)
        if state[cur] == _DEAD or d > dist[cur]:
            continue
        state[cur] = _DEAD
        f = front[cur]
        for nb in top.nbrs[cur]:
            if state[nb] == _DEAD:
                continue
            new = min(update(t, nb, f) for t in top.vtris[nb])
            if state[nb] == _FAR or new <= dist[nb]:
                state[nb] = _TRIAL
                dist[nb] = new
                front[nb] = f
                heapq.heappush(heap, (new, nb))
    return np.array(dist)


def _step_from_vertex(top: _Topology, d: np.ndarray, v: int) -> tuple[int, int]:
    """The neighbour w of ``v`` with the smallest distance (ties: the lowest index) and the
    triangle of edge (v, w) whose third vertex has the smaller distance."""
    nb = top.nbrs[v]
    w = nb[int(np.argmin(d[nb]))]
    a, b = v, w
    t0, t1 = top.edge_tris[min(a, b) * top.n + max(a, b)]
    if t1 < 0:
        return w, t0
    return w, (t0 if d[top.third(t0, v, w)] < d[top.third(t1, v, w)] else t1)


def trace_geodesic(
    points: np.ndarray,
    triangles: np.ndarray,
    distance: np.ndarray,
    start: int,
    max_steps: int | None = None,
) -> Path:
    """The path of steepest descent of ``distance`` (per vertex, e.g. from `fast_marching`) from
    vertex ``start`` down to a point of distance 0, as a `Path` whose first point is ``start``
    (see the module docstring). Stops after ``max_steps`` points (default 10 times the number of
    vertices); `Path.stop` says why it stopped."""
    x3 = np.asarray(points, dtype=float).reshape(-1, 3)
    d = np.asarray(distance, dtype=float)
    n = x3.shape[0]
    top = _Topology(n, triangles)
    if max_steps is None:
        max_steps = 10 * n
    start = int(start)
    w, tri = _step_from_vertex(top, d, start)
    edges = [(start, w)]
    weights = [1.0]
    d_prev = d[start]
    if d_prev == 0.0:
        return Path(np.array(edges, dtype=np.int64), np.array(weights))
    stop = "max_steps"
    while len(edges) < max_steps:
        i, j = edges[-1]
        k = top.third(tri, i, j)
        a, b, c = d[i], d[j], d[k]
        t_ik = top.other_triangle(tri, i, k)
        t_jk = top.other_triangle(tri, j, k)
        s0 = weights[-1]
        t0 = 1.0 - s0
        # the gradient of the linear interpolant in the basis (x_i - x_k, x_j - x_k)
        u = x3[i] - x3[k]
        v = x3[j] - x3[k]
        g = np.array([[u @ u, u @ v], [u @ v, v @ v]])
        with np.errstate(divide="ignore", invalid="ignore"):
            try:
                gx, gy = np.linalg.solve(g, np.array([a - c, b - c]))
            except np.linalg.LinAlgError:  # a degenerate triangle: step from a vertex
                gx = gy = math.nan
            # the descent line s0 + eta*gx, t0 + eta*gy (eta < 0) meets t = 0 (edge i-k) or
            # s = 0 (edge j-k)
            eta_s = -t0 / gy
            eta_t = -s0 / gx
        s = s0 + eta_s * gx
        t = t0 + eta_t * gy
        if eta_s < 0.0 and 0.0 <= s <= 1.0 and t_ik >= 0:
            edges.append((i, k))
            weights.append(float(s))
            tri = t_ik
        elif eta_t < 0.0 and 0.0 <= t <= 1.0 and t_jk >= 0:
            edges.append((j, k))
            weights.append(float(t))
            tri = t_jk
        else:
            z = i if a <= b else j
            if d[z] >= d_prev:
                # z is no lower than the current point (it is the point, or an edge of equal
                # distance): ``compute_geodesic_mesh`` stops here, above the source; continue
                # from the lowest neighbour of z instead, if it is lower
                w, _ = _step_from_vertex(top, d, z)
                if d[w] < d_prev:
                    z = w
            w, tri = _step_from_vertex(top, d, z)
            edges.append((z, w))
            weights.append(1.0)
        p = weights[-1]
        e0, e1 = edges[-1]
        d_new = d[e0] * p + d[e1] * (1.0 - p)
        if d_new == 0.0:
            stop = "source"
            break
        if d_new == d_prev:
            stop = "stalled"
            break
        d_prev = d_new
    return Path(np.array(edges, dtype=np.int64), np.array(weights), stop)


def descend_on_vertices(triangles: np.ndarray, distance: np.ndarray, path: Path) -> Path:
    """``path`` continued to a source along vertices: from its last point to the lower vertex of
    its edge, then to the neighbour of smallest distance (ties: the lowest index) while that
    lowers the distance, until the distance is 0. The ``stop`` of ``path`` is kept. Unchanged
    when ``path`` ends at distance 0."""
    d = np.asarray(distance, dtype=float)
    edges = [tuple(int(v) for v in e) for e in path.edges]
    weights = [float(w) for w in path.weights]
    if path.interpolate(d)[-1] == 0.0:
        return path
    top = _Topology(d.size, triangles)
    i, j = edges[-1]
    v = i if d[i] <= d[j] else j
    while True:
        edges.append((v, v))
        weights.append(1.0)
        if d[v] == 0.0:
            break
        nb = top.nbrs[v]
        w = nb[int(np.argmin(d[nb]))]
        if not d[w] < d[v]:  # no lower neighbour (not a fast-marching distance)
            break
        v = w
    return Path(np.array(edges, dtype=np.int64), np.array(weights), path.stop)


def surface_geodesic(
    points: np.ndarray, triangles: np.ndarray, sources: np.ndarray, target: int
) -> np.ndarray:
    """The shortest geodesic between the vertex set ``sources`` and the vertex ``target`` of a
    triangle surface, as a polyline (k, 3) that starts at ``target`` and ends on the source set:
    `fast_marching` from the sources, then `trace_geodesic` from the target."""
    x3 = np.asarray(points, dtype=float).reshape(-1, 3)
    d = fast_marching(x3, triangles, sources)
    return trace_geodesic(x3, triangles, d, target).interpolate(x3)
