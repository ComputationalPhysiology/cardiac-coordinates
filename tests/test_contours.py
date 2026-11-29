import numpy as np
import pytest
from scipy.spatial import Delaunay

from cardiac_coordinates.contours import (
    Isosurface,
    connected_components,
    isolines,
    isosurface,
    merge,
)


def grid_tets(n, lo=0.0, hi=1.0):
    g = np.linspace(lo, hi, n + 1)
    pts = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    return pts, Delaunay(pts).simplices


def surface_area(s: Isosurface) -> float:
    p = s.points[s.triangles]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()


def test_isosurface_plane():
    pts, tets = grid_tets(6)
    s = isosurface(pts, tets, pts[:, 2], 0.3)
    assert np.allclose(s.points[:, 2], 0.3, atol=1e-14)
    assert abs(surface_area(s) - 1.0) < 1e-12
    # interpolation of a nodal field along the edges reproduces the geometry
    z = (1 - s.t) * pts[s.edges[:, 0], 2] + s.t * pts[s.edges[:, 1], 2]
    assert np.allclose(z, 0.3)
    assert np.all(s.edges[:, 0] < s.edges[:, 1])


def test_isosurface_level_on_nodes():
    # level exactly on mesh nodes: no degenerate triangles, area still 1
    pts, tets = grid_tets(5)
    s = isosurface(pts, tets, pts[:, 2], 0.4)
    assert abs(surface_area(s) - 1.0) < 1e-12
    assert len(np.unique(s.edges, axis=0)) == len(s.edges)


def test_isosurface_empty():
    pts, tets = grid_tets(2)
    s = isosurface(pts, tets, pts[:, 2], 5.0)
    assert s.points.shape == (0, 3) and s.triangles.shape == (0, 3)


def test_isosurface_sphere_area():
    pts, tets = grid_tets(24, -1.0, 1.0)
    s = isosurface(pts, tets, np.linalg.norm(pts, axis=1), 0.5)
    assert surface_area(s) == pytest.approx(4 * np.pi * 0.25, rel=0.02)


def test_merge_pieces():
    pts, tets = grid_tets(5)
    vals = np.linalg.norm(pts - 0.5, axis=1)
    keys = np.arange(len(pts)) + 100
    full = isosurface(pts, tets, vals, 0.3, keys=keys)
    h = len(tets) // 2
    a = isosurface(pts, tets[:h], vals, 0.3, keys=keys)
    b = isosurface(pts, tets[h:], vals, 0.3, keys=keys)
    m = merge([a, b])
    assert len(m.points) == len(full.points)
    assert len(m.triangles) == len(full.triangles)
    assert surface_area(m) == pytest.approx(surface_area(full), rel=1e-12)
    assert {tuple(e) for e in m.edges} == {tuple(e) for e in full.edges}
    assert len(connected_components(m.triangles)) == len(m.triangles)
    assert connected_components(m.triangles).max() == 0  # closed, single piece


def test_isolines_circle():
    g = np.linspace(-1, 1, 41)
    xy = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    pts = np.c_[xy, np.zeros(len(xy))]
    tris = Delaunay(xy).simplices
    lines = isolines(pts, tris, np.linalg.norm(pts, axis=1), 0.5)
    assert len(lines) == 1
    line = lines[0]
    assert np.allclose(line[0], line[-1])  # closed loops repeat the first point
    length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    assert length == pytest.approx(2 * np.pi * 0.5, rel=0.01)


def test_isolines_open_and_two():
    g = np.linspace(-1, 1, 21)
    xy = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    pts = np.c_[xy, np.zeros(len(xy))]
    tris = Delaunay(xy).simplices
    # two parallel lines x = +-0.33 (open polylines)
    lines = isolines(pts, tris, np.abs(pts[:, 0]), 0.33)
    assert len(lines) == 2
    for ln in lines:
        assert not np.allclose(ln[0], ln[-1])
        assert np.allclose(np.abs(ln[:, 0]), 0.33)
        assert np.isclose(np.abs(np.diff(ln[:, 1])).sum(), 2.0)


def test_components():
    pts, tets = grid_tets(4)
    s = isosurface(pts, tets, pts[:, 2], 0.3)
    s2 = isosurface(pts, tets, pts[:, 2], 0.7)
    off = len(s.points)
    tris = np.vstack([s.triangles, s2.triangles + off])
    cid = connected_components(tris)
    assert len(cid) == len(tris)
    assert set(cid) == {0, 1}
    assert np.all(cid[: len(s.triangles)] == cid[0])
    assert np.all(cid[len(s.triangles) :] == cid[-1])
    assert cid[0] != cid[-1]


def test_isolines_many_components():
    n = 350
    g = np.arange(n + 1.0)
    xy = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    pts = np.c_[xy, np.zeros(len(xy))]
    tris = Delaunay(xy).simplices
    vals = (xy[:, 0] + xy[:, 1]) % 2  # checkerboard: a small loop around every other node
    lines = isolines(pts, tris, vals, 0.5)
    assert sum(len(ln) - 1 for ln in lines) >= 2e5
    assert len(lines) > 10000
    assert sum(np.allclose(ln[0], ln[-1]) for ln in lines) > 10000  # rest end on the boundary


def test_isolines_non_manifold():
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1.0]])
    tris = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])  # three triangles share edge 0-1
    vals = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="more than two segments"):
        isolines(pts, tris, vals, 0.5)
