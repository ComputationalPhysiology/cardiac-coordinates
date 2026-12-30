import os
from pathlib import Path

from mpi4py import MPI

import dolfinx
import fenicsx_compat
import numpy as np
import pytest

from cardiac_coordinates.bridges import (
    ROTATIONS,
    BridgePathError,
    axel_rot,
    connected_endpoints,
    cut_off,
    find_points_in_graph,
    fit_surface,
    shortest_path,
    valve_geometry,
)
from cardiac_coordinates.datasets import COBIVECOX_CASES


def _annulus(centre, normal, radius, n=360, offset_deg=0.0):
    """Flat annulus (outer radius ``radius``, inner ``radius / 2``) around ``centre`` with normal
    ``normal``; outer points at integer degrees from ``e1``, inner ones shifted by half a degree.
    Returns (points, triangles, e1, e2)."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    e1 = np.cross(normal, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.cross(normal, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    a = np.deg2rad(np.arange(n) * 360.0 / n + offset_deg)
    b = a + np.deg2rad(180.0 / n)
    outer = centre + radius * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
    inner = centre + 0.5 * radius * (np.cos(b)[:, None] * e1 + np.sin(b)[:, None] * e2)
    pts = np.vstack([outer, inner])
    i = np.arange(n)
    j = (i + 1) % n
    tri = np.vstack([np.c_[i, j, n + i], np.c_[j, n + j, n + i]])
    return pts, tri, e1, e2


def test_axel_rot_right_handed():
    # AxelRot.m: R(:, k) = v cos + cross(u, v) sin + (u.v)(1 - cos) u
    v = axel_rot(np.array([1.0, 0.0, 0.0]), 90.0, np.array([0.0, 0.0, 2.0]))
    assert np.allclose(v, [0.0, 1.0, 0.0], atol=1e-14)
    v = axel_rot(np.array([1.0, 0.0, 0.0]), 90.0, np.array([0.0, 0.0, -1.0]))
    assert np.allclose(v, [0.0, -1.0, 0.0], atol=1e-14)


def test_valve_reference_vectors():
    """Known annuli: centres and normals exact; start points at the rotated angles."""
    long_axis = np.array([0.0, 0.0, -1.0])  # base to apex
    up = np.array([0.0, 0.0, 1.0])  # valve normals as given (any sign)
    centres = {
        "mv": np.array([0.0, 0.0, 0.0]),
        "av": np.array([30.0, 0.0, 0.0]),
        "tv": np.array([0.0, 40.0, 0.0]),
        "pv": np.array([0.0, 80.0, 0.0]),
    }
    valves, frames = {}, {}
    for k, c in centres.items():
        pts, tri, e1, e2 = _annulus(c, up, 10.0)
        valves[k] = (pts, tri)
        frames[k] = (e1, e2)

    out_c, out_n, starts = valve_geometry(valves, long_axis)

    for k in centres:
        assert np.allclose(out_c[k], centres[k], atol=1e-10)
        assert np.allclose(out_n[k], long_axis, atol=1e-10)  # oriented along the long axis

    partner = {"mv": "av", "av": "mv", "tv": "pv", "pv": "tv"}
    assert ROTATIONS == {"mv": (70.0, -70.0), "av": (70.0, -70.0), "tv": (75.0, -20.0),
                         "pv": (70.0, -70.0)}  # fmt: skip
    for k, (plus, minus) in starts.items():
        # the reference point is the rim point towards the partner valve's centre
        ref = centres[partner[k]] - centres[k]
        ref /= np.linalg.norm(ref)
        for deg, got in zip(ROTATIONS[k], (plus, minus)):
            # rotation about the normal (= long axis, -z): +deg turns clockwise seen from +z
            want = centres[k] + 10.0 * axel_rot(ref, deg, long_axis)
            assert np.allclose(got, want, atol=1e-10), (k, deg, got, want)


def test_valve_reference_vectors_tilted():
    """Same answer for a rigidly rotated and translated configuration."""
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    shift = np.array([5.0, -3.0, 7.0])
    long_axis = q @ np.array([0.0, 0.0, -1.0])
    centres = {"mv": [0, 0, 0], "av": [30, 0, 0], "tv": [0, 40, 0], "pv": [0, 80, 0]}
    valves0 = {k: _annulus(np.array(c, float), [0, 0, 1], 10.0)[:2] for k, c in centres.items()}
    valves = {k: (p @ q.T + shift, t) for k, (p, t) in valves0.items()}
    out_c, out_n, starts = valve_geometry(valves, long_axis)
    _, _, starts0 = valve_geometry(valves0, np.array([0.0, 0.0, -1.0]))
    for k in centres:
        assert np.allclose(out_c[k], q @ np.array(centres[k], float) + shift, atol=1e-10)
        assert np.allclose(out_n[k], long_axis, atol=1e-10)
        for got, ref in zip(starts[k], starts0[k]):
            assert np.allclose(got, q @ ref + shift, atol=1e-9)


def test_find_points_in_graph_tolerance_grows():
    pts = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.25, 0, 0], [2.0, 0, 0]])
    excluded = np.array([True, False, False, False])
    # point 1 sits on an excluded vertex: the box grows 0.1 -> 0.3 and finds vertex 2 (0.25 away)
    i1, i2 = find_points_in_graph(pts, pts[0], pts[3], excluded, tol=0.1, step=0.2)
    assert (i1, i2) == (2, 3)
    # nothing within 0.1 + 6 * 0.2 = 1.3: error
    assert issubclass(BridgePathError, ValueError)
    with pytest.raises(BridgePathError, match="no graph vertex"):
        find_points_in_graph(pts, np.array([10.0, 0, 0]), pts[3], excluded, tol=0.1, step=0.2)


def test_find_points_in_graph_nearest_in_box():
    pts = np.array([[0.0, 0, 0], [0.2, 0, 0], [-0.15, 0, 0], [5.0, 0, 0]])
    excluded = np.array([True, False, False, False])
    i1, _ = find_points_in_graph(pts, pts[0], pts[3], excluded, tol=0.1, step=0.2)
    assert i1 == 2  # both 1 and 2 lie in the 0.3 box; the nearer one


def test_shortest_path():
    # a square with a diagonal: 0-1-2 along the edges is longer than 0-2 directly
    pts = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0], [0.0, 1, 0]])
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    nodes = np.ones(4, dtype=bool)
    assert list(shortest_path(pts, tri, nodes, 0, 2)) == [0, 2]
    nodes[2] = False  # removing a vertex removes its edges
    assert list(shortest_path(pts, tri, nodes, 1, 3)) == [1, 0, 3]
    with pytest.raises(BridgePathError, match="no path"):
        shortest_path(pts, np.array([[0, 1, 3]]), np.ones(4, bool), 0, 2)


def _strip(n=11):
    """A strip of triangles along x, vertices (i, j, 0) for i < n, j in (0, 1), numbered i * 2 + j;
    the "valves" are the vertices at x = 0 and x = n - 1. Returns (points, triangles, at_0,
    at_end)."""
    i, j = np.meshgrid(np.arange(n), np.arange(2), indexing="ij")
    pts = np.c_[i.ravel(), j.ravel(), np.zeros(2 * n)].astype(float)
    k = np.arange(n - 1) * 2
    tri = np.vstack([np.c_[k, k + 2, k + 1], np.c_[k + 1, k + 2, k + 3]])
    return pts, tri, pts[:, 0] == 0, pts[:, 0] == n - 1


def test_connected_endpoints_no_vertex_in_box():
    """MATLAB's search fails (nothing within its largest box); the fallback takes the nearest
    allowed vertex to each point, ties to the lowest index, and a path joins them."""
    pts, tri, at_0, at_end = _strip()
    nodes = np.ones(len(pts), dtype=bool)
    p1, p2 = np.array([-2.0, 0.5, 0.0]), np.array([10.0, 0.0, 3.0])
    with pytest.raises(BridgePathError, match="no graph vertex"):
        find_points_in_graph(pts, p1, p2, ~nodes, tol=0.1, step=0.2)
    i1, i2 = connected_endpoints(pts, tri, nodes, p1, p2, at_0, at_end)
    assert (i1, i2) == (0, 20)  # (0, 0, 0) and (0, 1, 0) are equally near p1: the lower index
    assert len(shortest_path(pts, tri, nodes, i1, i2)) > 1


def test_connected_endpoints_isolated_vertex():
    """MATLAB's search finds a vertex with no path to the other end (an allowed vertex whose
    neighbours are all excluded); the fallback takes the component joining both valves."""
    pts, tri, at_0, at_end = _strip()
    m = len(pts)
    pts = np.vstack([pts, [[-0.5, 0.8, 1.0], [-1.0, 0.8, 1.0], [-0.5, 1.8, 1.0]]])
    tri = np.vstack([tri, [[m, m + 1, m + 2]]])
    nodes = np.ones(len(pts), dtype=bool)
    nodes[[m + 1, m + 2]] = False  # vertex m: allowed, but every edge leads to an excluded one
    at_0, at_end = np.r_[at_0, True, False, False], np.r_[at_end, False, False, False]
    p1, p2 = pts[m], pts[20]
    i1, i2 = find_points_in_graph(pts, p1, p2, ~nodes, tol=0.1, step=0.2)
    assert (i1, i2) == (m, 20)
    with pytest.raises(BridgePathError, match="no path"):
        shortest_path(pts, tri, nodes, i1, i2)
    i1, i2 = connected_endpoints(pts, tri, nodes, p1, p2, at_0, at_end)
    assert (i1, i2) == (1, 20)  # (0, 1, 0): nearest to p1 in the strip
    assert len(shortest_path(pts, tri, nodes, i1, i2)) > 1


def test_connected_endpoints_component_choice():
    """Of two components joining both valves, the one whose farther endpoint is nearer wins."""
    pts, tri, at_0, at_end = _strip()
    far = pts + [0.0, 0.0, 5.0]
    pts2 = np.vstack([far, pts])  # the far strip first: lower indices
    tri2 = np.vstack([tri, tri + len(pts)])
    nodes = np.ones(len(pts2), dtype=bool)
    p1, p2 = np.array([-2.0, 0.0, 1.0]), np.array([12.0, 1.0, 1.0])
    i1, i2 = connected_endpoints(
        pts2, tri2, nodes, p1, p2, np.r_[at_0, at_0], np.r_[at_end, at_end]
    )
    assert (i1, i2) == (len(pts) + 0, len(pts) + 21)


def test_connected_endpoints_keeps_found_end():
    """A found end is kept when its part reaches the other valve; the failed end is the nearest
    vertex of that part. If its part does not reach the other valve, both ends are re-chosen."""
    pts, tri, at_0, at_end = _strip()
    nodes = np.ones(len(pts), dtype=bool)
    p1, p2 = np.array([-2.0, 0.5, 0.0]), np.array([10.0, 0.0, 3.0])
    # keep vertex 3 (1, 1, 0) for p1, although 0 is nearer: MATLAB found it
    assert connected_endpoints(pts, tri, nodes, p1, p2, at_0, at_end, keep1=3) == (3, 20)
    assert connected_endpoints(pts, tri, nodes, p1, p2, at_0, at_end, keep2=21) == (0, 21)
    # an isolated kept vertex: its part does not reach the other valve
    m = len(pts)
    pts = np.vstack([pts, [[-0.5, 0.8, 1.0], [-1.0, 0.8, 1.0], [-0.5, 1.8, 1.0]]])
    tri = np.vstack([tri, [[m, m + 1, m + 2]]])
    nodes = np.r_[nodes, True, False, False]
    at_0, at_end = np.r_[at_0, True, False, False], np.r_[at_end, False, False, False]
    assert connected_endpoints(pts, tri, nodes, pts[m], p2, at_0, at_end, keep1=m) == (1, 20)


def test_find_point_results_per_point():
    """Per point: the found vertex or None, with the tolerance after the search (not reset
    between the points, as MATLAB); the same vertices as `find_points_in_graph`."""
    from cardiac_coordinates.bridges import find_point_results

    pts = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.25, 0, 0], [2.0, 0, 0]])
    excluded = np.array([True, False, False, False])
    res = find_point_results(pts, pts[0], pts[3], excluded, tol=0.1, step=0.2)
    assert [r[0] for r in res] == [2, 3]
    assert np.isclose(res[0][1], 0.3) and np.isclose(res[1][1], 0.3)
    res = find_point_results(pts, np.array([10.0, 0, 0]), pts[3], excluded, tol=0.1, step=0.2)
    assert res[0][0] is None and np.isclose(res[0][1], 1.3)
    assert res[1][0] == 3  # the second point is still searched


def test_connected_endpoints_no_component_raises():
    """No component of the allowed subgraph touches both valves: `BridgePathError`."""
    pts, tri, at_0, at_end = _strip()
    nodes = np.ones(len(pts), dtype=bool)
    nodes[[10, 11]] = False  # cut the strip at x = 5
    with pytest.raises(BridgePathError, match="no connected part"):
        connected_endpoints(pts, tri, nodes, pts[0], pts[20], at_0, at_end)


def test_fit_surface_interpolates_and_averages_duplicates():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, size=(60, 2))
    z = 0.5 * xy[:, 0] - 0.25 * xy[:, 1] + 2.0
    pts = np.c_[xy, z]
    dup = pts[:1].copy()
    dup[0, 2] += 1.0  # same (x, y), z differs by 1: averaged
    f = fit_surface(np.vstack([pts, dup]))
    assert np.isclose(f(pts[0, 0], pts[0, 1]), pts[0, 2] + 0.5)
    assert np.allclose(f(pts[1:, 0], pts[1:, 1]), pts[1:, 2], atol=1e-12)
    assert np.isnan(f(5.0, 5.0))  # outside the convex hull


def test_fit_surface_local_gradients():
    """Vertex gradients are the area-weighted mean triangle normals (local, as MATLAB's
    triangle-based cubic), not scipy's global minimum-curvature estimate."""
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(3)
    xy = rng.uniform(-1, 1, size=(40, 2))
    z = np.exp(xy[:, 0]) + xy[:, 1] ** 3
    f = fit_surface(np.c_[xy, z])
    tri = Delaunay(xy).simplices
    p = np.c_[xy, z]
    nrm = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    nrm *= np.sign(nrm[:, 2:3])
    i = int(np.argmin(np.linalg.norm(xy, axis=1)))  # an interior vertex
    acc = nrm[np.any(tri == i, axis=1)].sum(axis=0)
    want = -acc[:2] / acc[2]
    eps = 1e-6
    got = [
        (f(xy[i, 0] + eps, xy[i, 1]) - f(xy[i, 0] - eps, xy[i, 1])) / (2 * eps),
        (f(xy[i, 0], xy[i, 1] + eps) - f(xy[i, 0], xy[i, 1] - eps)) / (2 * eps),
    ]
    assert np.allclose(got, want, atol=1e-5)


def _box(n=6):
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_SELF, n, n, n)
    x = mesh.geometry.x
    cells = fenicsx_compat.dofmap(mesh)
    return x, cells


def test_cut_off_smaller_piece_is_bridge():
    x, cells = _box()
    band = np.abs(x[:, 0] - 2 / 6) < 0.1  # a slab of vertices cuts the cube into two parts
    out = cut_off(x, cells, band)
    assert np.all(out[band])  # the band itself belongs to the bridge
    assert np.all(out[x[:, 0] < 0.3])  # the smaller side
    assert not np.any(out[x[:, 0] > 0.4])  # the larger side is the ventricle


def test_cut_off_requires_a_split():
    x, cells = _box()
    band = (x[:, 0] < 0.01) & (x[:, 1] < 0.01)  # one edge: nothing is cut off
    with pytest.raises(ValueError, match="does not cut"):
        cut_off(x, cells, band)


# --- reference cases ---------------------------------------------------------------------------


def _pipeline(mesh, ffun, markers):
    from cardiac_coordinates.axes import heart_axes
    from cardiac_coordinates.bridges import split_bridges
    from cardiac_coordinates.markers import boundaries_from_markers
    from cardiac_coordinates.transventricular import transventricular

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = boundaries_from_markers(markers)
    s = transventricular(V, ffun, b)
    ax = heart_axes(V, ffun, b, s, "cobivecox")
    return V, b, s, ax, split_bridges(V, ffun, b, s, ax)


@pytest.fixture(scope="module")
def _reference_root(reference_zip, tmp_path_factory):
    comm = MPI.COMM_WORLD
    root = comm.bcast(str(tmp_path_factory.mktemp("br")) if comm.rank == 0 else None, root=0)
    return reference_zip, root


def _case(_reference_root, case, comm):
    from cardiac_coordinates import datasets, inputs

    zip_path, root = _reference_root
    if comm.rank == 0 and not os.path.isdir(os.path.join(root, case)):
        datasets.extract_case(zip_path, case, root)
    comm.barrier()
    case_dir = os.path.join(root, case)
    return case_dir, inputs.from_cobiveco_folder(case_dir, comm, case=case)


def _owned_mask(V, dofs):
    n = V.dofmap.index_map.size_local
    m = np.zeros(n, dtype=bool)
    m[dofs[dofs < n]] = True
    return m


def _jaccard(a, b):
    union = np.sum(a | b)
    return float(np.sum(a & b) / union) if union else 1.0


@pytest.mark.slow
@pytest.mark.parametrize("case", COBIVECOX_CASES)
def test_bridge_cells_match_reference(_reference_root, case):
    """Our bridge vertices against the reference's (``ab > 1``), Jaccard >= 0.9.

    The reference takes the bridge values on MATLAB's point labels (``pointData.RegionIdVentricle``,
    `Bridges.boundary_dofs` ``lv_bridge``/``rv_bridge``) and the ventricle values elsewhere, so the
    other vertices of bridge cells (``*_interface``) carry ``ab <= 1``. The assertion is on the
    point labels; the Jaccard of all vertices of bridge cells (``*_cells``) is printed too.
    """
    from cardiac_coordinates.compare import reference_values
    from cardiac_coordinates.parallel import gather

    comm = MPI.COMM_WORLD
    case_dir, (mesh, ffun, markers) = _case(_reference_root, case, comm)
    V, b, s, ax, br = _pipeline(mesh, ffun, markers)
    n = V.dofmap.index_map.size_local
    ncells = mesh.topology.index_map(3).size_local + mesh.topology.index_map(3).num_ghosts
    assert br.cell_label.shape == (ncells,) and br.cell_label.dtype == np.int8
    assert set(np.unique(br.cell_label)) <= {0, 1, 2}

    x = gather(comm, V.tabulate_dof_coordinates()[:n])
    m = {k: gather(comm, _owned_mask(V, v)) for k, v in br.boundary_dofs.items()}
    if comm.rank != 0:
        return
    ref = reference_values(x, os.path.join(case_dir, "result.vtu"), ["ab", "tv"])
    theirs = ref["ab"] > 1.0
    lv_ref, rv_ref = theirs & (ref["tv"] == 0), theirs & (ref["tv"] == 1)
    ours = m["lv_bridge"] | m["rv_bridge"]
    jac = _jaccard(ours, theirs)
    jac_lv = _jaccard(m["lv_bridge"], lv_ref)
    jac_rv = _jaccard(m["rv_bridge"], rv_ref)
    cells_lv, cells_rv = m["lv_cells"], m["rv_cells"] & ~m["lv_cells"]
    print(
        f"\nBRIDGES {case} points: ours={ours.sum()} theirs={theirs.sum()} J={jac:.3f} "
        f"J_LV={jac_lv:.3f} ({m['lv_bridge'].sum()}/{lv_ref.sum()}) "
        f"J_RV={jac_rv:.3f} ({m['rv_bridge'].sum()}/{rv_ref.sum()}) | cell vertices: "
        f"J={_jaccard(cells_lv | cells_rv, theirs):.3f} J_LV={_jaccard(cells_lv, lv_ref):.3f} "
        f"J_RV={_jaccard(cells_rv, rv_ref):.3f}"
    )
    assert jac >= 0.9


@pytest.mark.slow
@pytest.mark.mpi
def test_bridges_mpi(_reference_root):
    """Cell labels on any number of ranks equal the serial ones (matched by cell midpoint).
    Only the reference meshes have valves, so this is a slow test too."""
    from scipy.spatial import cKDTree

    from cardiac_coordinates import inputs

    comm = MPI.COMM_WORLD
    case = COBIVECOX_CASES[0]
    case_dir, (mesh, ffun, markers) = _case(_reference_root, case, comm)
    V, *_, br = _pipeline(mesh, ffun, markers)
    nc = mesh.topology.index_map(3).size_local
    mid = mesh.geometry.x[fenicsx_compat.dofmap(mesh)[:nc]].mean(axis=1)
    mids = comm.gather(mid, root=0)
    labs = comm.gather(br.cell_label[:nc], root=0)

    mesh1, ffun1, markers1 = inputs.from_cobiveco_folder(case_dir, MPI.COMM_SELF, case=case)
    *_, br1 = _pipeline(mesh1, ffun1, markers1)
    if comm.rank != 0:
        return
    mid1 = mesh1.geometry.x[fenicsx_compat.dofmap(mesh1)].mean(axis=1)
    dist, idx = cKDTree(mid1).query(np.vstack(mids))
    assert dist.max() < 1e-8
    assert np.array_equal(np.concatenate(labs), br1.cell_label[idx])


@pytest.mark.slow
@pytest.mark.mpi
def test_bridge_path_error_on_all_ranks(_reference_root, monkeypatch):
    """A failed start search whose fallback fails too raises `BridgePathError` on every rank (no
    rank is left waiting in a collective), naming the bridge, the valve, h and what to do."""
    import cardiac_coordinates
    from cardiac_coordinates import bridges

    comm = MPI.COMM_WORLD
    case = COBIVECOX_CASES[0]
    _, (mesh, ffun, markers) = _case(_reference_root, case, comm)
    monkeypatch.setattr(bridges, "FIND_TOL_MM", -1.0)  # an empty box: no vertex ever matches
    monkeypatch.setattr(bridges, "FIND_STEP_MM", 0.0)

    def no_part(*args, **kwargs):
        raise BridgePathError("no connected part of the path graph touches both valves")

    monkeypatch.setattr(bridges, "connected_endpoints", no_part)
    assert cardiac_coordinates.BridgePathError is BridgePathError
    with pytest.raises(BridgePathError) as e:
        _pipeline(mesh, ffun, markers)
    msg = str(e.value)
    assert "LV bridge" in msg and "MV" in msg, msg
    assert "no allowed vertex" in msg and "no connected part" in msg, msg
    assert "mean edge length h = " in msg, msg
    assert "too coarse or irregular near the valves; refine or re-mesh" in msg, msg
    assert comm.allreduce(1) == comm.size  # every rank got here


@pytest.mark.slow
@pytest.mark.mpi
def test_bridges_scale_invariance(_reference_root):
    """The bridges of a mesh scaled by 1e-3 (millimetres to metres) are the same cells and
    vertices, with the valve geometry and cut planes scaled (Review Focus 3)."""
    comm = MPI.COMM_WORLD
    case = COBIVECOX_CASES[0]
    _, (mesh, ffun, markers) = _case(_reference_root, case, comm)
    *_, br = _pipeline(mesh, ffun, markers)
    mesh.geometry.x[:] *= 1e-3  # the same mesh and partition, scaled
    *_, br_s = _pipeline(mesh, ffun, markers)

    assert np.array_equal(br.cell_label, br_s.cell_label)
    assert set(br.boundary_dofs) == set(br_s.boundary_dofs)
    for k, dofs in br.boundary_dofs.items():
        assert np.array_equal(dofs, br_s.boundary_dofs[k]), k
    for k in br.valve_centres:
        scale = np.linalg.norm(br.valve_centres[k])
        assert np.allclose(br_s.valve_centres[k] * 1e3, br.valve_centres[k], atol=1e-9 * scale), k
        assert np.allclose(br_s.valve_normals[k], br.valve_normals[k], atol=1e-9), k
    for k, (point, normal) in br.planes.items():
        point_s, normal_s = br_s.planes[k]
        assert np.allclose(point_s * 1e3, point, atol=1e-9 * np.linalg.norm(point)), k
        assert np.allclose(abs(normal_s @ normal), 1.0, atol=1e-9), k


@pytest.mark.slow
@pytest.mark.mpi
def test_split_bridge_per_ventricle(_reference_root):
    """`split_bridge` cuts one ventricle as `split_bridges` does: the LV parts equal, and the RV
    bridge cells are the RV cut's cells that the LV cut does not overwrite."""
    from cardiac_coordinates.bridges import split_bridge
    from cardiac_coordinates.transmural import ridge_laplace

    comm = MPI.COMM_WORLD
    case = COBIVECOX_CASES[0]
    _, (mesh, ffun, markers) = _case(_reference_root, case, comm)
    V, b, s, ax, br = _pipeline(mesh, ffun, markers)
    sept = ridge_laplace(V, ffun, b, s, "cobivecox").x.array > 0.5
    one = {
        k: split_bridge(V, ffun, b, k, ax.long_axis, tv=s.tv.x.array, septal=sept)
        for k in ("lv", "rv")
    }
    lv, rv = one["lv"], one["rv"]
    assert np.array_equal(lv.cells, br.cell_label == 1)
    assert np.array_equal(lv.boundary_dofs["bridge"], br.boundary_dofs["lv_bridge"])
    assert np.array_equal(lv.boundary_dofs["cells"], br.boundary_dofs["lv_cells"])
    assert np.array_equal(rv.cells & ~lv.cells, br.cell_label == 2)
    assert np.array_equal(
        np.setdiff1d(rv.boundary_dofs["bridge"], lv.boundary_dofs["bridge"]),
        br.boundary_dofs["rv_bridge"],
    )
    for k in ("mv", "av"):
        assert np.array_equal(lv.valve_centres[k], br.valve_centres[k])
        assert np.array_equal(lv.valve_normals[k], br.valve_normals[k])
    for k in ("lv_1", "lv_2"):
        assert all(np.array_equal(a, c) for a, c in zip(lv.planes[k], br.planes[k], strict=True))
    with pytest.raises(ValueError, match="ventricle must be"):
        split_bridge(V, ffun, b, "la", ax.long_axis)


# --- fallback start search on the UKB mean shape -----------------------------------------------


def _force_fallback(monkeypatch):
    """An empty box: ``findPointInGraph`` never matches, so every path takes the fallback."""
    from cardiac_coordinates import bridges

    monkeypatch.setattr(bridges, "FIND_TOL_MM", -1.0)
    monkeypatch.setattr(bridges, "FIND_STEP_MM", 0.0)


def _bridge_fractions(c):
    """Fraction of the vertices on the LV and the RV bridge (all ranks)."""
    comm = c.mesh.comm
    n = c.bridge.function_space.dofmap.index_map.size_local
    counts = comm.allreduce(np.bincount(np.rint(c.bridge.x.array[:n]).astype(int), minlength=3))
    return counts[1:] / counts.sum()


@pytest.mark.slow
@pytest.mark.mpi
@pytest.mark.filterwarnings("ignore:Optimization of lambda failed")  # see docs/differences.md
def test_bridge_fallback_ukb(ukb_mean, monkeypatch, caplog, tmp_path_factory):
    """Where ``findPointInGraph`` fails, `compute` falls back instead of raising: the result is
    sane (bridge ``rt``, ``ab`` in range, bridge sizes as with the authors' rule on the same mesh),
    each fallback is logged once on rank 0 and recorded in ``options["bridge_fallbacks"]``, which
    save and load carry."""
    import logging

    from cardiac_coordinates import compute, load, save

    mesh, ffun, markers = ukb_mean
    comm = mesh.comm
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        plain = compute(mesh, ffun, markers)
    assert plain.options["bridge_fallbacks"] == []
    assert not [r for r in caplog.records if "fallback" in r.getMessage()]

    _force_fallback(monkeypatch)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        c = compute(mesh, ffun, markers)
    logged = [r.getMessage() for r in caplog.records if "fallback" in r.getMessage()]
    assert len(logged) == (4 if comm.rank == 0 else 0)  # one per path, rank 0 only
    for msg in logged:
        assert "bridge path" in msg and " h" in msg and "tries" in msg, msg

    rec = c.options["bridge_fallbacks"]
    assert [r["path"] for r in rec] == ["lv_1", "lv_2", "rv_1", "rv_2"]
    for r in rec:
        assert "no allowed vertex" in r["reason"] and "[" not in r["reason"], r
        assert len(r["fell_back"]) == 2, r
        assert r["tries"] == 7
        assert len(r["points"]) == 2 and all(len(p) == 3 for p in r["points"])
        assert len(r["distance_h"]) == 2 and all(0 <= d < 2 for d in r["distance_h"]), r

    n = c.bridge.function_space.dofmap.index_map.size_local
    bridge = c.bridge.x.array[:n]
    on = bridge > 0
    for k in ("rt", "ab"):
        a = getattr(c, k).x.array[:n][on]
        assert np.all((a >= 1.0) & (a <= 1.5)), k  # clipped (cobivecox)
    frac, frac0 = _bridge_fractions(c), _bridge_fractions(plain)
    assert np.all(frac > 0) and np.allclose(frac, frac0, rtol=0.5), (frac, frac0)

    folder = comm.bcast(str(tmp_path_factory.mktemp("fallback")) if comm.rank == 0 else None)
    save(c, f"{folder}/c.vtkhdf")
    assert load(f"{folder}/c.vtkhdf", comm=comm).options["bridge_fallbacks"] == rec


@pytest.mark.slow
@pytest.mark.mpi
def test_bridge_fallback_one_point(ukb_mean, monkeypatch):
    """Only the MV(-70) start point fails (its search result patched to no vertex): only its
    path (lv_1) falls back and is recorded, with its AV end kept; the other path from the MV
    (lv_2) and the RV paths are the authors' rule, bit for bit."""
    from cardiac_coordinates import bridges

    mesh, ffun, markers = ukb_mean
    *_, plain = _pipeline(mesh, ffun, markers)
    search = bridges.find_point_results
    calls = []

    def mv_minus_fails(*args, **kwargs):
        out = search(*args, **kwargs)
        calls.append(1)
        if len(calls) == 1:  # the MV, searched first: MV(+70) found, MV(-70) not
            out[1] = (None, out[1][1])
        return out

    monkeypatch.setattr(bridges, "find_point_results", mv_minus_fails)
    *_, br = _pipeline(mesh, ffun, markers)
    assert len(calls) == 4
    assert [r["path"] for r in br.fallbacks] == ["lv_1"]
    rec = br.fallbacks[0]
    assert rec["fell_back"] == ["MV(-70)"], rec
    assert "MV(-70)" in rec["reason"] and "[" not in rec["reason"], rec
    for key in ("lv_2", "rv_1", "rv_2"):
        for a, b in zip(br.planes[key], plain.planes[key]):
            assert np.array_equal(a, b), key


@pytest.mark.slow
@pytest.mark.mpi
def test_bridge_fallback_distance_cap(ukb_mean, monkeypatch):
    """MV(-70) moved 3.5 h along the valve normal: no vertex in the box, and the fallback's
    nearest vertex is farther than `FALLBACK_MAX_H` from it, so `BridgePathError` is raised on
    every rank, naming the path, the distance in h and what to do (instead of the cut failing
    later with a plain ValueError, as it did at about 5 h)."""
    from cardiac_coordinates import bridges
    from cardiac_coordinates.parallel import mean_edge_length

    mesh, ffun, markers = ukb_mean
    h = mean_edge_length(mesh)
    geometry = bridges.valve_geometry

    def moved(valves, long_axis):
        centres, normals, starts = geometry(valves, long_axis)
        p, m = starts["mv"]
        starts["mv"] = (p, m - 3.5 * h * normals["mv"])
        return centres, normals, starts

    monkeypatch.setattr(bridges, "valve_geometry", moved)
    assert bridges.FALLBACK_MAX_H == 3.0
    with pytest.raises(BridgePathError) as e:
        _pipeline(mesh, ffun, markers)
    msg = str(e.value)
    assert "LV bridge path MV(-70) -> AV(+70)" in msg, msg
    assert "MV(-70)" in msg and " h from its start point" in msg and "> 3 h" in msg, msg
    assert "refine or re-mesh" in msg, msg
    assert mesh.comm.allreduce(1) == mesh.comm.size  # every rank got here


def _same_records(a, b):
    """Fallback records equal, ``distance_h`` (3 digits) up to its last digit (h varies in its
    last bits with the partition)."""

    def rest(recs):
        return [{k: v for k, v in r.items() if k != "distance_h"} for r in recs]

    return rest(a) == rest(b) and all(
        np.allclose(r["distance_h"], s["distance_h"], rtol=1e-2) for r, s in zip(a, b)
    )


@pytest.mark.slow
@pytest.mark.mpi
def test_bridge_fallback_mpi(ukb_mean_geo, monkeypatch):
    """The fallback gives the same bridge cells on any number of ranks as serially."""
    Geometry = pytest.importorskip("cardiac_geometries.geometry", exc_type=ImportError).Geometry
    from scipy.spatial import cKDTree

    _force_fallback(monkeypatch)
    comm = MPI.COMM_WORLD
    geo, folder = ukb_mean_geo
    markers = {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}
    *_, br = _pipeline(geo.mesh, geo.ffun, markers)
    mesh = geo.mesh
    nc = mesh.topology.index_map(3).size_local
    mid = mesh.geometry.x[fenicsx_compat.dofmap(mesh)[:nc]].mean(axis=1)
    mids = comm.gather(mid, root=0)
    labs = comm.gather(br.cell_label[:nc], root=0)
    recs = comm.allgather(br.fallbacks)
    assert len(recs[0]) == 4 and all(_same_records(r, recs[0]) for r in recs)

    geo1 = Geometry.from_file(
        MPI.COMM_SELF,
        next(p for p in (Path(folder) / "geometry.h5", Path(folder) / "geometry.bp") if p.exists()),
    )
    *_, br1 = _pipeline(geo1.mesh, geo1.ffun, markers)
    assert _same_records(br1.fallbacks, br.fallbacks)
    if comm.rank != 0:
        return
    mid1 = geo1.mesh.geometry.x[fenicsx_compat.dofmap(geo1.mesh)].mean(axis=1)
    dist, idx = cKDTree(mid1).query(np.vstack(mids))
    assert dist.max() < 1e-8
    assert np.array_equal(np.concatenate(labs), br1.cell_label[idx])
