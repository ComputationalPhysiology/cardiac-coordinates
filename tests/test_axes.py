import os

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.axes import (
    HeartAxes,
    axes_from_surfaces,
    compute_long_axis,
    epicardial_septal_curve,
    heart_axes,
    pca_surface_normal,
    septal_surface,
)
from cardiac_coordinates.markers import boundaries_from_markers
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
    assert not ({tuple(p) for p in ant} & {tuple(p) for p in post})
    assert tuple(ax.apex) not in {tuple(p) for p in ant} | {tuple(p) for p in post}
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


@pytest.mark.slow
def test_axes_reference_case(reference_zip, tmp_path):
    from mpi4py import MPI

    from cardiac_coordinates import datasets, inputs

    comm = MPI.COMM_WORLD
    root = comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0)
    if comm.rank == 0:
        datasets.extract_case(reference_zip, "CHD0017001", root)
    comm.barrier()
    case_dir = os.path.join(root, "CHD0017001")
    mesh, ffun, markers = inputs.from_cobiveco_folder(case_dir, comm, case="CHD0017001")
    ax, (mesh, ffun, V, b, s) = _run((mesh, ffun, markers), "cobivecox")
    valves = boundary_surface(V, ffun, [b.mv, b.tv, b.av, b.pv]).points.mean(axis=0)
    print("long", ax.long_axis, "left-right", ax.left_right, "ant-post", ax.ant_post)
    print("apex", ax.apex, "valves", valves)
    print("R", ax.R)
    # long axis points from the valves towards the apex
    assert (ax.apex - valves) @ ax.long_axis > 0.5 * np.linalg.norm(ax.apex - valves)
    # the authors' apex is where their ab is smallest (no axes are stored in result.vtu)
    import meshio

    ref = meshio.read(os.path.join(case_dir, "result.vtu"))
    ref_apex = ref.points[np.argmin(ref.point_data["ab"])]
    tets = ref.cells_dict["tetra"]
    h = np.linalg.norm(ref.points[tets[:, 0]] - ref.points[tets[:, 1]], axis=1).mean()
    print("distance to the reference ab minimum", np.linalg.norm(ax.apex - ref_apex), "h", h)
    assert np.linalg.norm(ax.apex - ref_apex) < 5 * h
