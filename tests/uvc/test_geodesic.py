import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from cardiac_coordinates.uvc.geodesic import (
    Path,
    fast_marching,
    surface_geodesic,
    trace_geodesic,
)


def _grid(nx, ny, shear=0.0, hx=1.0, hy=1.0):
    """A flat triangulated grid in the plane z = 0: points (i hx + shear j hy, j hy), each
    quad split along the same diagonal."""
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    pts = np.stack([i * hx + shear * j * hy, j * hy, 0.0 * i], axis=-1).reshape(-1, 3)
    v = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = v[:-1, :-1].ravel(), v[1:, :-1].ravel(), v[1:, 1:].ravel(), v[:-1, 1:].ravel()
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return pts.astype(float), tri


def _angles(pts, tri):
    p = pts[tri]
    out = []
    for k in range(3):
        u = p[:, (k + 1) % 3] - p[:, k]
        w = p[:, (k + 2) % 3] - p[:, k]
        out.append(
            np.einsum("ij,ij->i", u, w) / np.linalg.norm(u, axis=1) / np.linalg.norm(w, axis=1)
        )
    return np.arccos(np.clip(np.array(out), -1, 1))


def _graph_distance(pts, tri, sources):
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    w = np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)
    g = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(pts),) * 2).tocsr()
    return dijkstra(g, directed=False, indices=sources, min_only=True)


def test_plane_front_is_exact_with_one_front():
    """A line of sources on a right-angled grid: the planar front is captured exactly (no
    obtuse triangle), the distance is x."""
    pts, tri = _grid(12, 9, hx=0.5, hy=0.7)
    src = np.flatnonzero(pts[:, 0] == 0.0)
    d = fast_marching(pts, tri, src, fronts="single")
    assert np.abs(d - pts[:, 0]).max() < 1e-12


def test_point_source_with_obtuse_triangles():
    """A point source on a sheared grid (angles up to 117 degrees): first-order accurate, and
    much closer to the Euclidean distance than the shortest path along edges."""
    pts, tri = _grid(41, 41, shear=0.5, hx=0.05, hy=0.05)
    assert _angles(pts, tri).max() > np.deg2rad(110)
    src = [int(np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))]
    exact = np.linalg.norm(pts - pts[src[0]], axis=1)
    d = fast_marching(pts, tri, src)
    err = np.abs(d - exact).max() / exact.max()
    graph = np.abs(_graph_distance(pts, tri, src) - exact).max() / exact.max()
    assert err < 0.03, err
    assert err < 0.5 * graph, (err, graph)


def test_per_source_fronts_overestimate_a_plane_front():
    """With one front per source (``perform_fast_marching_mesh``) two neighbouring sources do
    not combine, so a planar front is overestimated (never underestimated)."""
    pts, tri = _grid(12, 9, hx=0.5, hy=0.7)
    src = np.flatnonzero(pts[:, 0] == 0.0)
    d = fast_marching(pts, tri, src)
    assert np.all(d >= pts[:, 0] - 1e-12)
    assert np.all(d <= _graph_distance(pts, tri, src) + 1e-12)


def test_unreachable_is_inf_and_bad_fronts_raise():
    pts, tri = _grid(3, 3)
    extra = np.array([[10.0, 10.0, 0.0], [11.0, 10.0, 0.0], [10.0, 11.0, 0.0]])
    pts2 = np.concatenate([pts, extra])
    tri2 = np.concatenate([tri, [[9, 10, 11]]])
    d = fast_marching(pts2, tri2, [0])
    assert np.all(np.isfinite(d[:9])) and np.all(np.isinf(d[9:]))
    with pytest.raises(ValueError, match="fronts"):
        fast_marching(pts, tri, [0], fronts="many")


def test_trace_follows_the_gradient_of_a_linear_distance():
    """For a linear distance whose gradient is not along an edge, the steepest descent from a
    vertex is a straight line through the triangles, until it meets the edge of the grid; the
    distance decreases along the whole path and the first point is the start vertex."""
    pts, tri = _grid(12, 9, hx=0.5, hy=0.7)
    n = np.array([np.cos(np.deg2rad(20.0)), np.sin(np.deg2rad(20.0)), 0.0])
    d = pts @ n
    start = len(pts) - 1  # the corner (5.5, 5.6)
    path = trace_geodesic(pts, tri, d, start)
    assert isinstance(path, Path)
    p = path.interpolate(pts)
    assert np.array_equal(p[0], pts[start])
    assert len(p) > 10
    inner = p[:, 0] > 1e-9
    off = np.linalg.norm(np.cross(p[inner] - pts[start], n), axis=1)
    assert off.max() < 1e-9, off.max()
    assert abs(p[np.argmin(inner)][0]) < 1e-9  # it reaches x = 0
    assert np.all(np.diff(path.interpolate(d)) < 0.0)


def test_surface_geodesic_on_a_sheared_grid():
    """The polyline from a corner to a point source on a sheared grid: it starts at the target,
    ends at the source, and is at most 2% longer than the straight segment (the plane's
    geodesic)."""
    pts, tri = _grid(31, 31, shear=0.5, hx=0.05, hy=0.05)
    src = int(np.flatnonzero((pts[:, 0] == 0.0) & (pts[:, 1] == 0.0))[0])
    target = len(pts) - 1
    line = surface_geodesic(pts, tri, np.array([src]), target)
    assert line.shape[1] == 3
    assert np.array_equal(line[0], pts[target])
    assert np.linalg.norm(line[-1] - pts[src]) < 1e-9
    length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    straight = np.linalg.norm(pts[target] - pts[src])
    assert straight - 1e-12 <= length < 1.02 * straight, (length, straight)
