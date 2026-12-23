import os

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.axes import (
    HeartAxes,
    axes_from_surfaces,
    compute_long_axis,
    curve_base_point,
    epicardial_septal_curve,
    heart_axes,
    pca_surface_normal,
    septal_surface,
    split_septal_curve,
)
from cardiac_coordinates.datasets import COBIVECOX_CASES
from cardiac_coordinates.markers import boundaries_from_markers
from cardiac_coordinates.parallel import mean_edge_length
from cardiac_coordinates.surfaces import boundary_surface
from cardiac_coordinates.transventricular import transventricular


def _setup(geo):
    mesh, ffun, markers = geo
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = boundaries_from_markers(markers)
    return mesh, ffun, V, b


def _run(geo, variant="cobiveco"):
    mesh, ffun, V, b = _setup(geo)
    s = transventricular(V, ffun, b)
    if variant == "cobiveco":
        return heart_axes(V, ffun, b, s, variant), (mesh, ffun, V, b, s)
    # the BiV ellipsoid has no valves: run the CobivecoX branch with BASE as the base points
    lv = boundary_surface(V, ffun, [b.lv_endo])
    rv = boundary_surface(V, ffun, [b.rv_endo])
    sept = septal_surface(V, s)
    ax = axes_from_surfaces(
        (lv.points, lv.triangles),
        (rv.points, rv.triangles),
        boundary_surface(V, ffun, [b.base]).points,
        (sept.points, sept.triangles),
        epicardial_septal_curve(V, ffun, b, s),
        variant,
        mean_edge_length=mean_edge_length(mesh),
    )
    return ax, (mesh, ffun, V, b, s)


def _center(ax: HeartAxes) -> np.ndarray:
    # R = R3 R2 R1 maps the centre to the origin
    return np.linalg.solve(ax.R, [0.0, 0.0, 0.0, 1.0])[:3]


# --- pure geometry ---------------------------------------------------------------------------


def _tube(axis, n_theta=24, n_z=12, radius=1.0, length=4.0):
    """Open cylinder along ``axis`` (triangulated, inconsistent orientation on purpose)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(axis, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(axis, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    z = np.linspace(0, length, n_z)
    T, Z = np.meshgrid(th, z, indexing="ij")
    pts = (
        radius * np.cos(T).ravel()[:, None] * u
        + radius * np.sin(T).ravel()[:, None] * w
        + Z.ravel()[:, None] * axis
    )
    idx = np.arange(n_theta * n_z).reshape(n_theta, n_z)
    tris = []
    for i in range(n_theta):
        j = (i + 1) % n_theta
        for k in range(n_z - 1):
            tris.append((idx[i, k], idx[j, k], idx[j, k + 1]))
            tris.append((idx[i, k + 1], idx[i, k], idx[j, k + 1]))  # flipped on purpose
    return pts, np.array(tris)


def test_compute_long_axis_tube():
    axis = np.array([1.0, 2.0, -0.5])
    axis /= np.linalg.norm(axis)
    pts, tris = _tube(axis)
    long_ax = compute_long_axis(pts, tris, -axis)
    assert np.isclose(np.linalg.norm(long_ax), 1.0)
    assert long_ax @ -axis > 0.999
    # scale-free
    assert np.allclose(compute_long_axis(pts * 1e-3, tris, -axis), long_ax, atol=1e-6)


def test_pca_surface_normal_disk():
    rng = np.random.default_rng(1)
    th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    pts = np.vstack([[0, 0, 0], np.c_[np.cos(th), np.sin(th), 0.01 * rng.standard_normal(16)]])
    tris = np.array([(0, i + 1, (i + 1) % 16 + 1) for i in range(16)])
    n = pca_surface_normal(pts, tris, ref=np.array([0.1, 0.0, -1.0]))
    assert np.isclose(np.linalg.norm(n), 1.0)
    assert n[2] < -0.99


def _band(n=21, width=3):
    """A U-shaped band ``width`` vertices wide (a triangulated strip), apex at the bottom."""
    t = np.linspace(-1, 1, n)
    pts, idx = [], np.arange(n * width).reshape(n, width)
    for i, ti in enumerate(t):
        for j in range(width):
            r = 1.0 + 0.05 * j
            pts.append((r * np.sin(np.pi / 2 * ti), 0.0, -r * np.cos(np.pi / 2 * ti)))
    edges = []
    for i in range(n):
        for j in range(width):
            if j + 1 < width:
                edges.append((idx[i, j], idx[i, j + 1]))
            if i + 1 < n:
                edges.append((idx[i, j], idx[i + 1, j]))
                if j + 1 < width:
                    edges.append((idx[i, j], idx[i + 1, j + 1]))
    return np.array(pts), np.array(edges), int(idx[n // 2, 0])


def test_split_septal_curve_band():
    pts, edges, apex = _band()
    h = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1).mean()
    ant, post, k = split_septal_curve(pts, edges, apex, np.zeros(3), np.array([1.0, 0, 0]), h)
    assert k == 1.0  # the smallest radius tried
    assert np.array_equal(np.union1d(ant, post), np.arange(len(pts)))
    assert np.intersect1d(ant, post).size == 0
    assert np.all(pts[post, 0] >= -1e-12) and np.all(pts[ant, 0] <= 1e-12)
    # removing the apex alone (MATLAB's rule) does not cut a band
    with pytest.raises(ValueError, match="does not split"):
        split_septal_curve(pts, edges, apex, np.zeros(3), np.array([1.0, 0, 0]), h, radii=(0.0,))


def _ring(n=40, width=3):
    """A closed band (a ring) ``width`` vertices wide in the x-z plane: the epicardial septal curve
    of a mesh without BASE, which closes over the base. Apex at the bottom (-z), base at the top."""
    th = 2 * np.pi * np.arange(n) / n
    idx = np.arange(n * width).reshape(n, width)
    pts = [
        ((1.0 + 0.05 * j) * np.sin(t), 0.0, -(1.0 + 0.05 * j) * np.cos(t))
        for t in th
        for j in range(width)
    ]
    edges = []
    for i in range(n):
        k = (i + 1) % n
        for j in range(width):
            if j + 1 < width:
                edges.append((idx[i, j], idx[i, j + 1]))
                edges.append((idx[i, j], idx[k, j + 1]))
            edges.append((idx[i, j], idx[k, j]))
    return np.array(pts), np.array(edges), int(idx[0, 0]), int(idx[n // 2, 0])


def test_split_septal_curve_closed_loop():
    """Without BASE the curve closes over the base: a ball at the apex leaves one arc, so it is cut
    at the base point too (the same ball), and each side becomes one part."""
    pts, edges, apex, base = _ring()
    h = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1).mean()
    ap = np.array([1.0, 0, 0])
    with pytest.raises(ValueError, match="does not split"):
        split_septal_curve(pts, edges, apex, np.zeros(3), ap, h)
    ant, post, k = split_septal_curve(pts, edges, apex, np.zeros(3), ap, h, base=base)
    assert k == 1.0
    assert np.array_equal(np.union1d(ant, post), np.arange(len(pts)))
    assert np.intersect1d(ant, post).size == 0
    assert np.all(pts[post, 0] >= -1e-12) and np.all(pts[ant, 0] <= 1e-12)
    # scale-free
    ant2, post2, _ = split_septal_curve(
        pts * 1e-3, edges, apex, np.zeros(3), ap, h * 1e-3, base=base
    )
    assert np.array_equal(ant, ant2) and np.array_equal(post, post2)


def test_curve_base_point_farthest_along_the_curve():
    """The base point of a septal curve closed over the base is the curve point farthest from the
    apex along the curve (so the two parts get equal halves of the base crossing), not the point
    nearest the long axis: on the hexahedral UKB mesh that one lay at one end of the crossing and
    the whole crossing became anterior."""
    n = 60
    th = 2 * np.pi * np.arange(n) / n
    # a loop stretched on one side: arc lengths from the apex (index 0) differ on the two sides
    pts = np.column_stack([np.where(np.sin(th) > 0, 3.0, 1.0) * np.sin(th), 0 * th, -np.cos(th)])
    edges = np.column_stack([np.arange(n), (np.arange(n) + 1) % n])
    seg = np.linalg.norm(pts[edges[:, 1]] - pts[edges[:, 0]], axis=1)
    fwd = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    geo = np.minimum(fwd, seg.sum() - fwd)
    assert curve_base_point(pts, edges, 0) == int(np.argmax(geo))
    # a band two vertices wide (the staircase): the far end of the band
    pts2, edges2, apex2, base2 = _ring()
    far = curve_base_point(pts2, edges2, apex2)
    assert np.linalg.norm(pts2[far] - pts2[base2]) < 0.2


def test_axes_closed_curve_cut_at_base(biv_flat):
    """`axes_from_surfaces(cut_at_base=True)` on a septal curve closed over the base (EPI and BASE
    triangles of the BiV ellipsoid): the parts lie on either side (the base point is
    `curve_base_point`)."""
    mesh, ffun, V, b = _setup(biv_flat)
    s = transventricular(V, ffun, b)
    lv = boundary_surface(V, ffun, [b.lv_endo])
    rv = boundary_surface(V, ffun, [b.rv_endo])
    sept = septal_surface(V, s)
    base_pts = boundary_surface(V, ffun, [b.base]).points
    # the curve on EPI and BASE together: closed over the flat base
    closed = epicardial_septal_curve(V, ffun, b, s, tags=[b.epi, b.base])
    args = ((lv.points, lv.triangles), (rv.points, rv.triangles), base_pts)
    args += ((sept.points, sept.triangles), closed, "cobivecox")
    h = mean_edge_length(mesh)
    with pytest.raises(ValueError, match="does not split"):
        axes_from_surfaces(*args, mean_edge_length=h)
    ax = axes_from_surfaces(*args, mean_edge_length=h, cut_at_base=True)
    c = _center(ax)
    assert len(ax.septal_curve_ant) + len(ax.septal_curve_post) == len(closed[0])
    assert np.all((ax.septal_curve_post - c) @ ax.ant_post > -2 * h)
    assert np.all((ax.septal_curve_ant - c) @ ax.ant_post < 2 * h)


# --- BiV ellipsoid -----------------------------------------------------------------------------


def test_long_axis_direction(biv_flat):
    ax, (mesh, ffun, V, b, s) = _run(biv_flat)
    base = boundary_surface(V, ffun, [b.base]).points.mean(axis=0)
    assert abs(ax.long_axis @ np.array([0.0, 0.0, -1.0])) > 0.99
    # base -> apex
    assert (ax.apex - base) @ ax.long_axis > 0


@pytest.mark.parametrize("variant", ["cobiveco", "cobivecox"])
def test_axes_orthonormal(biv_flat, variant):
    ax, _ = _run(biv_flat, variant)
    A = np.vstack([ax.long_axis, ax.left_right, ax.ant_post])
    assert np.allclose(A @ A.T, np.eye(3), atol=1e-12)
    assert np.allclose(np.cross(ax.long_axis, ax.left_right), ax.ant_post, atol=1e-12)
    # left-right points from the LV to the RV
    _, (mesh, ffun, V, b, s) = _run(biv_flat)
    lv = boundary_surface(V, ffun, [b.lv_endo]).points.mean(axis=0)
    rv = boundary_surface(V, ffun, [b.rv_endo]).points.mean(axis=0)
    assert (rv - lv) @ ax.left_right > 0
    # R: a rigid transform taking the centre to the origin and -long_axis to +z
    Q = ax.R[:3, :3]
    assert np.allclose(Q @ Q.T, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(Q), 1.0)
    assert np.allclose(np.array(ax.R[3]), [0, 0, 0, 1])
    assert np.allclose(Q @ -ax.long_axis, [0, 0, 1], atol=1e-6)


def test_apex_on_septal_curve(biv_flat):
    ax, (mesh, ffun, V, b, s) = _run(biv_flat)
    points, edges = epicardial_septal_curve(V, ffun, b, s)
    # the apex is a vertex of the epicardial septal curve
    assert np.min(np.linalg.norm(points - ax.apex, axis=1)) < 1e-12
    # ... at its bottom: within one edge length of the lowest curve point
    edge_len = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1).max()
    assert ax.apex[2] - points[:, 2].min() <= edge_len
    # and below the centre
    assert (ax.apex - _center(ax)) @ ax.long_axis > 0


def test_septal_curve_split(biv_flat):
    ax, (mesh, ffun, V, b, s) = _run(biv_flat)
    points, _ = epicardial_septal_curve(V, ffun, b, s)
    ant, post = ax.septal_curve_ant, ax.septal_curve_post
    assert len(ant) > 0 and len(post) > 0
    key = {tuple(p) for p in points}
    assert all(tuple(p) in key for p in ant) and all(tuple(p) in key for p in post)
    # a partition of the whole curve (the apex included)
    assert not ({tuple(p) for p in ant} & {tuple(p) for p in post})
    assert len(ant) + len(post) == len(points)
    # the posterior part lies on the posterior side (MATLAB's swap rule)
    c = _center(ax)
    assert (post.mean(axis=0) - c) @ ax.ant_post >= 0
    assert (ant.mean(axis=0) - c) @ ax.ant_post < 0


def test_septal_surface_is_lv_rv_interface(biv_flat):
    mesh, ffun, V, b = _setup(biv_flat)
    s = transventricular(V, ffun, b)
    sur = septal_surface(V, s)
    assert len(sur.triangles) > 0
    # each triangle once, every vertex septal
    t = np.sort(sur.triangles, axis=1)
    assert len(np.unique(t, axis=0)) == len(t)
    from cardiac_coordinates.parallel import gather, global_dofs

    g = global_dofs(V)
    sept_g = np.unique(gather(mesh.comm, g[s.septal_dofs]))
    assert np.all(np.isin(sur.dofs_global, sept_g))


@pytest.mark.mpi
def test_axes_mpi(biv_fine, biv_fine_serial):
    ax, (mesh, *_) = _run(biv_fine)
    ax1, _ = _run(biv_fine_serial)
    names = (
        "long_axis",
        "left_right",
        "ant_post",
        "apex",
        "R",
        "septal_curve_ant",
        "septal_curve_post",
    )
    # bitwise the same on every rank of one run
    others = mesh.comm.allgather(ax)
    for name in names:
        assert all(np.array_equal(getattr(o, name), getattr(ax, name)) for o in others), name
    # and the same as in serial, up to the round-off of the distributed mesh coordinates
    for name in names:
        a, a1 = getattr(ax, name), getattr(ax1, name)
        assert a.shape == a1.shape and np.allclose(a, a1, atol=1e-10), name


@pytest.fixture(scope="module")
def _reference_cases(reference_zip, tmp_path_factory):
    from mpi4py import MPI

    from cardiac_coordinates import datasets, inputs

    comm = MPI.COMM_WORLD
    root = comm.bcast(str(tmp_path_factory.mktemp("axes")) if comm.rank == 0 else None, root=0)
    cache: dict = {}

    def get(case):
        if case not in cache:
            if comm.rank == 0:
                datasets.extract_case(reference_zip, case, root)
            comm.barrier()
            case_dir = os.path.join(root, case)
            mesh, ffun, markers = inputs.from_cobiveco_folder(case_dir, comm, case=case)
            V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
            b = boundaries_from_markers(markers)
            cache[case] = (case_dir, mesh, ffun, V, b, transventricular(V, ffun, b))
        return cache[case]

    return get


def _reference_apex(case_dir, mesh):
    """The vertex where the authors' ``ab`` (``result.vtu``, read with io4dolfinx's pyvista
    backend onto ``mesh``, which was read from that file) is smallest, and the mean edge length."""
    import io4dolfinx

    from cardiac_coordinates.parallel import gather

    ab = io4dolfinx.read_point_data(
        os.path.join(case_dir, "result.vtu"), "ab", mesh, backend="pyvista"
    )
    V = ab.function_space
    n = V.dofmap.index_map.size_local
    values = gather(mesh.comm, ab.x.array[:n])
    x = gather(mesh.comm, V.tabulate_dof_coordinates()[:n]).reshape(-1, 3)
    return x[np.argmin(values)], mean_edge_length(mesh)


def _orthonormal(ax):
    A = np.vstack([ax.long_axis, ax.left_right, ax.ant_post])
    return np.allclose(A @ A.T, np.eye(3), atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("variant", ["cobivecox", "cobiveco"])
@pytest.mark.parametrize("case", COBIVECOX_CASES)
def test_axes_reference_cases(_reference_cases, case, variant):
    case_dir, mesh, ffun, V, b, s = _reference_cases(case)
    ax = heart_axes(V, ffun, b, s, variant)
    points, _ = epicardial_septal_curve(V, ffun, b, s)
    assert _orthonormal(ax)
    assert len(ax.septal_curve_ant) + len(ax.septal_curve_post) == len(points)
    if variant == "cobiveco":
        return
    valves = boundary_surface(V, ffun, [b.mv, b.tv, b.av, b.pv]).points.mean(axis=0)
    cos = (ax.apex - valves) @ ax.long_axis / np.linalg.norm(ax.apex - valves)
    ref_apex, h = _reference_apex(case_dir, mesh)
    dist = np.linalg.norm(ax.apex - ref_apex) / h
    print(f"{case} long {ax.long_axis} cos(valves->apex) {cos:.4f} apex-to-ref-ab-min {dist:.2f} h")
    # Sanity proxies, not reference values (result.vtu stores no axes): the long axis runs roughly
    # from the valve centre to the apex, and the apex lies near where the authors' ab is smallest.
    # CHD3667101 is the tightest (cos 0.979, 5.6 h), with the long axis at the global optimum of
    # computeLongAxis's objective.
    assert cos > 0.975
    assert dist < 6
