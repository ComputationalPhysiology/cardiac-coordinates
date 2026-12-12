import os
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.axes import heart_axes
from cardiac_coordinates.datasets import COBIVECOX_CASES
from cardiac_coordinates.markers import boundaries_from_markers
from cardiac_coordinates.parallel import gather, num_dofs, or_reduce
from cardiac_coordinates.rotational import Rotational, rotational
from cardiac_coordinates.transmural import transmural
from cardiac_coordinates.transventricular import boundary_dofs, transventricular


def _run(mesh, ffun, markers, variant="cobiveco", petsc_options=None):
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = boundaries_from_markers(markers)
    s = transventricular(V, ffun, b, petsc_options)
    t = transmural(V, ffun, b, s, variant, petsc_options)
    ax = heart_axes(V, ffun, b, s, variant)
    r = rotational(V, ffun, b, s, t, ax, petsc_options)
    return V, b, s, t, ax, r


@pytest.fixture(scope="module")
def flat(biv_flat):
    mesh, ffun, markers = biv_flat
    return (mesh, ffun, *_run(mesh, ffun, markers))


_RENAME = {"LV": "LV_ENDO", "RV": "RV_ENDO"}


def _circ(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b)) % 1.0
    return np.minimum(d, 1.0 - d)


def _cell_dof_flags(V, cells):
    flags = np.zeros(num_dofs(V), dtype=bool)
    flags[V.dofmap.list[cells]] = True
    return or_reduce(V, flags)


def test_returns_rotational(flat):
    mesh, ffun, V, b, s, t, ax, r = flat
    assert isinstance(r, Rotational)
    for f in (r.rt, r.rt_sin, r.rt_cos, r.ab_laplace):
        assert f.function_space is V
    assert r.septal_volume_cells.dtype == bool
    assert r.septal_volume_cells.shape == (V.dofmap.list.shape[0],)


def test_septal_volume_cells(flat):
    mesh, ffun, V, b, s, t, ax, r = flat
    mean = t.ridge_laplace.x.array[V.dofmap.list].mean(axis=1)
    assert np.array_equal(r.septal_volume_cells, mean >= 0.5)
    n_owned = mesh.topology.index_map(3).size_local
    n_sept = mesh.comm.allreduce(int(r.septal_volume_cells[:n_owned].sum()))
    assert 0 < n_sept < mesh.comm.allreduce(n_owned)


@pytest.mark.mpi
def test_reached_cells_and_islands():
    from cardiac_coordinates.rotational import ANT, POST, _islands, _reached_cells

    mesh = dolfinx.mesh.create_box(
        MPI.COMM_WORLD, [[0, 0, 0], [3, 1, 1]], [12, 4, 4], dolfinx.mesh.CellType.tetrahedron
    )
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    x = V.tabulate_dof_coordinates()[: num_dofs(V)]
    mid = dolfinx.mesh.compute_midpoints(mesh, 3, np.arange(V.dofmap.list.shape[0], dtype=np.int32))
    # two slabs separated by a layer of excluded cells
    cells = (mid[:, 0] < 1.0) | (mid[:, 0] > 1.5)
    hit = _reached_cells(V, cells, np.isclose(x[:, 0], 0.0))
    assert np.array_equal(hit, mid[:, 0] < 1.0)
    # the left slab has both labels, the right one only ANT: it is an island
    labels = np.zeros(num_dofs(V), dtype=np.int8)
    labels[np.isclose(x[:, 0], 0.0)] = ANT
    labels[np.isclose(x[:, 0], 0.5)] = POST
    labels[np.isclose(x[:, 0], 3.0)] = ANT
    assert np.array_equal(_islands(V, cells, labels), mid[:, 0] > 1.5)


def test_ridge_dofs(flat):
    mesh, ffun, V, b, s, t, ax, r = flat
    in_sept = _cell_dof_flags(V, r.septal_volume_cells)
    in_free = _cell_dof_flags(V, ~r.septal_volume_cells)
    ridge = np.flatnonzero(in_sept & in_free)
    assert np.array_equal(np.union1d(r.ridge_ant_dofs, r.ridge_post_dofs), ridge)
    assert np.intersect1d(r.ridge_ant_dofs, r.ridge_post_dofs).size == 0
    for dofs in (r.ridge_ant_dofs, r.ridge_post_dofs):
        assert mesh.comm.allreduce(int(dofs.size)) > 0
    # anterior ridge on the anterior side (-ant_post), posterior on the posterior side
    x = V.tabulate_dof_coordinates()
    n = V.dofmap.index_map.size_local
    ant = gather(mesh.comm, x[r.ridge_ant_dofs[r.ridge_ant_dofs < n]])
    post = gather(mesh.comm, x[r.ridge_post_dofs[r.ridge_post_dofs < n]])
    assert (ant.mean(axis=0) - post.mean(axis=0)) @ ax.ant_post < 0


def test_ab_laplace(flat):
    mesh, ffun, V, b, s, t, ax, r = flat
    ab = r.ab_laplace.x.array
    assert np.all(np.isfinite(ab))
    base = boundary_dofs(V, ffun, [b.base])
    assert np.all(ab[base] == 1.0)
    assert mesh.comm.allreduce(int(np.sum(ab == 0.0))) > 0
    assert ab.min() >= -1e-6 and ab.max() <= 1 + 1e-6
    # zero at (anterior) ridge vertices next to the apex
    zero = np.flatnonzero(ab == 0.0)
    assert np.all(np.isin(zero, r.ridge_ant_dofs))
    x = V.tabulate_dof_coordinates()
    d = gather(mesh.comm, np.linalg.norm(x[zero] - ax.apex, axis=1))
    h = np.linalg.norm(np.ptp(gather(mesh.comm, x), axis=0))
    assert d.max() < 0.2 * h


def test_rt_junction_values(flat):
    mesh, ffun, V, b, s, t, ax, r = flat
    rt = r.rt.x.array
    assert np.all(_circ(rt[r.ridge_post_dofs], 0.0) < 1e-8)
    assert np.all(np.abs(rt[r.ridge_ant_dofs] - 2.0 / 3.0) < 1e-8)


def test_rt_ranges(flat):
    mesh, ffun, V, b, s, t, ax, r = flat
    rt = r.rt.x.array
    for f in (r.rt, r.rt_sin, r.rt_cos, r.ab_laplace):
        assert np.all(np.isfinite(f.x.array))
    assert rt.min() >= 0.0 and rt.max() <= 1.0
    in_sept = _cell_dof_flags(V, r.septal_volume_cells)
    free = ~in_sept
    assert np.all(rt[free] <= 2.0 / 3.0 + 1e-12)
    assert np.all(rt[in_sept] >= 2.0 / 3.0 - 1e-12)
    # the free wall covers its whole range
    lo = mesh.comm.allreduce(float(rt[free].min(initial=1.0)), op=MPI.MIN)
    hi = mesh.comm.allreduce(float(rt[free].max(initial=0.0)), op=MPI.MAX)
    assert lo < 0.05 and hi > 2.0 / 3.0 - 0.05


def test_rt_sin_cos_consistent(flat):
    mesh, ffun, V, b, s, t, ax, r = flat
    rt = r.rt.x.array
    assert np.allclose(r.rt_sin.x.array, np.sin(2 * np.pi * rt), atol=1e-14)
    assert np.allclose(r.rt_cos.x.array, np.cos(2 * np.pi * rt), atol=1e-14)
    back = np.arctan2(r.rt_sin.x.array, r.rt_cos.x.array) / (2 * np.pi) % 1.0
    assert np.all(_circ(back, rt) < 1e-12)


def _gathered(V, *fields, scale=1.0):
    n = V.dofmap.index_map.size_local
    x = gather(V.mesh.comm, V.tabulate_dof_coordinates()[:n]) / scale
    vals = [gather(V.mesh.comm, f.x.array[:n]) for f in fields]
    o = np.lexsort(np.round(x, 8).T)
    return x[o], [v[o] for v in vals]


_LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


def _scaled_runs(outdir, petsc_options):
    Geometry = pytest.importorskip("cardiac_geometries.geometry", exc_type=ImportError).Geometry

    path = next(
        p for p in (Path(outdir) / "geometry.h5", Path(outdir) / "geometry.bp") if p.exists()
    )
    out = []
    for scale in (1.0, 1e-3):
        # both loaded the same way, so that only the scale differs (not the dof order)
        geo = Geometry.from_file(MPI.COMM_WORLD, path)
        geo.mesh.geometry.x[:] *= scale
        markers = {_RENAME.get(k, k): v for k, v in geo.markers.items() if v[1] == 2}
        V, b, s, t, ax, r = _run(geo.mesh, geo.ffun, markers, petsc_options=petsc_options)
        out.append(_gathered(V, s.tv, t.tm, r.rt, scale=scale))
    (x, (tv, tm, rt)), (x2, (tv2, tm2, rt2)) = out
    assert np.allclose(x2, x, atol=1e-8 * np.abs(x).max())
    assert np.array_equal(tv2, tv)
    return np.abs(tm2 - tm).max(), _circ(rt2, rt).max()


def test_scale_invariance(_biv_flat_geo):
    # The method is scale-free: with a direct solver everything agrees to round-off.
    tm_err, rt_err = _scaled_runs(_biv_flat_geo[1], _LU)
    assert tm_err < 1e-8 and rt_err < 1e-8


def test_scale_invariance_default_solver(_biv_fine_geo):
    # With the default CG/GAMG (rtol 1e-10) the scaled system converges along a different path;
    # tm and rt then agree to ~5e-8 on biv_fine. (On biv_flat, one cell across the wall, the
    # transmural least squares is nearly singular and tm differs by ~1e-5.)
    tm_err, rt_err = _scaled_runs(_biv_fine_geo[1], None)
    assert tm_err < 1e-6 and rt_err < 1e-6


@pytest.mark.mpi
def test_rt_mpi(biv_fine, biv_fine_serial):
    # biv_fine: on biv_flat (one cell across the wall) tm itself differs by ~1e-4 between two
    # dof orderings of the same mesh (solver tolerance in the transmural distances)
    V, *_, r = _run(*biv_fine)
    V1, *_, r1 = _run(*biv_fine_serial)
    x, (rt, ab) = _gathered(V, r.rt, r.ab_laplace)
    x1, (rt1, ab1) = _gathered(V1, r1.rt, r1.ab_laplace)
    assert x.shape == x1.shape and np.allclose(x, x1, atol=1e-8)
    assert np.allclose(ab, ab1, atol=1e-6)
    assert np.all(_circ(rt, rt1) < 1e-6)


# --- reference cases (CobivecoX data, run as Cobiveco: they have BASE) --------------------------


@pytest.fixture(scope="module")
def _reference_root(reference_zip, tmp_path_factory):
    comm = MPI.COMM_WORLD
    root = comm.bcast(str(tmp_path_factory.mktemp("rt")) if comm.rank == 0 else None, root=0)
    return reference_zip, root


@pytest.mark.slow
@pytest.mark.parametrize("case", COBIVECOX_CASES)
def test_rt_reference_cases(_reference_root, case):
    from scipy.spatial import cKDTree

    from cardiac_coordinates import datasets, inputs
    from cardiac_coordinates.compare import error_stats, reference_values
    from cardiac_coordinates.parallel import mean_edge_length

    comm = MPI.COMM_WORLD
    zip_path, root = _reference_root
    if comm.rank == 0:
        datasets.extract_case(zip_path, case, root)
    comm.barrier()
    case_dir = os.path.join(root, case)
    mesh, ffun, markers = inputs.from_cobiveco_folder(case_dir, comm, case=case)
    V, b, s, t, ax, r = _run(mesh, ffun, markers, variant="cobiveco")
    h = mean_edge_length(mesh)

    for f in (r.rt, r.rt_sin, r.rt_cos, r.ab_laplace):
        assert np.all(np.isfinite(f.x.array))
    assert r.rt.x.array.min() >= 0.0 and r.rt.x.array.max() <= 1.0

    n = V.dofmap.index_map.size_local
    xl = V.tabulate_dof_coordinates()[:n]
    x = gather(comm, xl)
    rt = gather(comm, r.rt.x.array[:n])
    internal = np.union1d(np.union1d(r.ridge_ant_dofs, r.ridge_post_dofs), s.septal_dofs)
    internal_x = gather(comm, xl[internal[internal < n]])
    if comm.rank != 0:
        return
    ref = reference_values(x, os.path.join(case_dir, "result.vtu"), ["rt", "ab"])
    vent = ref["ab"] <= 1.0
    distance = cKDTree(internal_x).query(x)[0]
    st = error_stats(rt[vent], ref["rt"][vent], circular=True, distance=distance[vent], h=h)
    line = " ".join(
        f"{k}:{v['median']:.4f}/{v['p95']:.4f}" if v["n"] else f"{k}:-"
        for k, v in st["bands"].items()
    )
    a = st["all"]
    print(
        f"\nRT {case} n={a['n']} median={a['median']:.4f} p95={a['p95']:.4f} "
        f"p99={a['p99']:.4f} max={a['max']:.4f} | bands median/p95 {line}"
    )
    assert a["median"] < 0.05


@pytest.mark.mpi
def test_apex_dofs_near_apex(biv_fine):
    # the apex vertices of the apicobasal Laplace problem form one cluster at the apex
    from cardiac_coordinates.parallel import mean_edge_length

    mesh, ffun, markers = biv_fine
    V, b, s, t, ax, r = _run(mesh, ffun, markers)
    h = mean_edge_length(mesh)
    x = V.tabulate_dof_coordinates()
    zero = np.flatnonzero(r.ab_laplace.x.array == 0.0)
    assert mesh.comm.allreduce(int(zero.size)) > 0
    d = gather(mesh.comm, np.linalg.norm(x[zero] - ax.apex, axis=1))
    assert d.max() <= 3 * h
    base = boundary_dofs(V, ffun, [b.base])
    assert np.all(r.ab_laplace.x.array[base] == 1.0)
