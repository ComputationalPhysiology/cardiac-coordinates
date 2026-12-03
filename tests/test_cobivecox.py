import logging
import os

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.bridges import LV_BRIDGE, RV_BRIDGE, Bridges
from cardiac_coordinates.datasets import COBIVECOX_CASES
from cardiac_coordinates.parallel import num_dofs, or_reduce

# --- fast tests on synthetic labels ------------------------------------------------------------


def _cube(n=8):
    ghost = dolfinx.mesh.GhostMode.shared_facet
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, ghost_mode=ghost)
    return mesh, dolfinx.fem.functionspace(mesh, ("Lagrange", 1))


def _synthetic_bridges(V):
    """CHD0017001-like layout on a unit cube: an LV bridge slab (x < 0.25) and an RV bridge slab
    (x > 0.75). The RV point labels also claim a line of LV points: the LV overwrites (as
    MATLAB's ``RegionIdVentricle``)."""
    mesh = V.mesh
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(ncells, dtype=np.int32))
    x = V.tabulate_dof_coordinates()[: num_dofs(V)]
    label = np.zeros(ncells, dtype=np.int8)
    label[mid[:, 0] > 0.75] = RV_BRIDGE
    label[mid[:, 0] < 0.25] = LV_BRIDGE
    lv_point = x[:, 0] < 0.25 - 1e-9
    rv_claim = (x[:, 0] > 0.75 + 1e-9) | (np.abs(x[:, 1] - 0.5) < 1e-9) & (x[:, 0] < 0.2)
    bdofs = {
        "lv_bridge": np.flatnonzero(lv_point).astype(np.int32),
        "rv_bridge": np.flatnonzero(rv_claim).astype(np.int32),
    }
    br = Bridges(
        cell_label=label, valve_centres={}, valve_normals={}, planes={}, boundary_dofs=bdofs
    )
    return br, lv_point, rv_claim & ~lv_point


@pytest.mark.mpi
def test_bridge_field_values():
    from cardiac_coordinates.cobivecox import bridge_field

    _, V = _cube()
    br, lv_point, rv_point = _synthetic_bridges(V)
    f = bridge_field(V, br)
    assert f.function_space is V
    assert f.name == "bridge"
    v = f.x.array
    assert set(np.unique(v)) <= {0.0, 1.0, 2.0}
    assert np.array_equal(v == 1.0, lv_point)
    assert np.array_equal(v == 2.0, rv_point)
    # every rank holding a dof agrees (ghosts carry the owner's value)
    assert np.array_equal(or_reduce(V, v == 1.0), v == 1.0)
    assert np.array_equal(or_reduce(V, v == 2.0), v == 2.0)


@pytest.mark.mpi
def test_flag_components_partition_independent():
    """Two slabs of flagged vertices: two components, numbered by size (larger first)."""
    from cardiac_coordinates.cobivecox import flag_components

    mesh, V = _cube()
    x = V.tabulate_dof_coordinates()[: num_dofs(V)]
    flags = (x[:, 0] < 0.2) | (x[:, 0] > 0.6)  # 2 layers vs 4 layers of vertices (n = 8)
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    comp = flag_components(V, flags, np.ones(ncells, dtype=bool))
    assert np.array_equal(comp >= 0, flags)
    assert np.all(comp[x[:, 0] > 0.6] == 0)  # the larger slab first
    assert np.all(comp[x[:, 0] < 0.2] == 1)


@pytest.mark.mpi
def test_extrapolate_from_submesh():
    """Values of a linear function on a submesh, evaluated at parent vertices outside it, are
    exact (baryInterpMat extrapolates linearly from the cell with the nearest centroid)."""
    from cardiac_coordinates.cobivecox import extrapolate_from
    from cardiac_coordinates.parallel import submesh

    mesh, V = _cube(6)
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(ncells, dtype=np.int32))
    sm = submesh(mesh, np.flatnonzero(mid[:, 0] < 0.5).astype(np.int32))
    xs = sm.V.tabulate_dof_coordinates()[: num_dofs(sm.V)]
    vals = 1.0 + 2.0 * xs[:, 0] - xs[:, 1] + 0.5 * xs[:, 2]
    x = V.tabulate_dof_coordinates()[: num_dofs(V)]
    target = x[:, 0] > 0.5 + 1e-9
    (out,) = extrapolate_from(V, sm, [vals], target)
    want = 1.0 + 2.0 * x[:, 0] - x[:, 1] + 0.5 * x[:, 2]
    assert np.allclose(out[target], want[target], atol=1e-10)
    assert np.all(np.isnan(out[~target]))


def test_nearest_ties_to_lowest_index():
    from cardiac_coordinates.parallel import nearest

    pts = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, 0, 5.0]])
    # the origin is equally near to the first three points, also with last-bit noise
    q = np.array([[0.0, 0, 0], [1e-17, -1e-17, 0], [0, 0, 4.0]])
    assert list(nearest(pts, q)) == [0, 0, 3]
    assert list(nearest(pts[::-1], q)) == [1, 1, 0]  # the order of the points decides
    many = np.c_[np.cos(np.linspace(0, 2 * np.pi, 40, endpoint=False)),
                 np.sin(np.linspace(0, 2 * np.pi, 40, endpoint=False)), np.zeros(40)]  # fmt: skip
    assert nearest(many[::-1], np.zeros((1, 3)), k=4)[0] == 0  # more ties than k


@pytest.mark.mpi
def test_owned_to_ghosts():
    from cardiac_coordinates.parallel import global_dofs, owned_to_ghosts

    _, V = _cube(4)
    n = V.dofmap.index_map.size_local
    g = global_dofs(V).astype(float)
    out = owned_to_ghosts(V, np.r_[g[:n], np.full(num_dofs(V) - n, -1.0)])
    assert np.array_equal(out, g)


@pytest.mark.mpi
def test_dof_coordinates_exact():
    """Exact input coordinates: equal to the pushed-forward ones up to round-off, and the ghosts
    carry the owner's coordinates bit for bit (tabulate_dof_coordinates does not guarantee that)."""
    from cardiac_coordinates.parallel import dof_coordinates, owned_to_ghosts

    _, V = _cube(5)
    x = dof_coordinates(V)
    assert np.allclose(x, V.tabulate_dof_coordinates()[: num_dofs(V)], atol=1e-14)
    for j in range(3):
        assert np.array_equal(owned_to_ghosts(V, x[:, j]), x[:, j])


@pytest.mark.mpi
def test_exact_sum_partition_independent():
    """The correctly rounded sum (math.fsum of all values), whatever the split over the ranks;
    a plain sum of the same values in another order differs."""
    import math

    from cardiac_coordinates.parallel import exact_sum

    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(3)
    v = rng.standard_normal((1000, 2)) * 10.0 ** rng.integers(-12, 12, size=(1000, 2))
    want = [math.fsum(v[:, j]) for j in range(2)]
    assert np.cumsum(v[::-1, 0])[-1] != np.cumsum(v[:, 0])[-1]  # the order matters for a plain sum
    for cuts in ([0, 1000], [0, 0, 7, 1000], [0, 500, 999, 1000]):
        # this rank's part of the split (rank r takes part r; the last rank also takes the rest)
        parts = np.split(v, cuts[1:-1])
        mine = parts[comm.rank] if comm.rank < len(parts) else v[:0]
        if comm.rank == comm.size - 1:
            mine = np.vstack([mine, *parts[comm.size :]])
        assert np.array_equal(exact_sum(comm, mine), want)
        assert exact_sum(comm, mine[:, 0]) == want[0]
    assert exact_sum(comm, np.zeros(0)) == 0.0


@pytest.mark.mpi
@pytest.mark.parametrize(
    "bad, want",
    [([np.nan], np.nan), ([np.inf], np.inf), ([-np.inf, np.inf], np.nan), ([1e308, 1e308], np.inf)],
)
def test_exact_sum_non_finite_on_one_rank(bad, want):
    """A NaN, an inf or an overflowing sum on the last rank only: every rank returns the same
    non-finite total (as a plain sum would), instead of one rank looping or raising while the
    others wait in the gather."""
    from cardiac_coordinates.parallel import exact_sum

    comm = MPI.COMM_WORLD
    mine = np.array(bad if comm.rank == comm.size - 1 else [1.0, 2.0])
    out = exact_sum(comm, mine)
    assert np.isnan(out) if np.isnan(want) else out == want
    two = exact_sum(comm, np.column_stack([mine, np.ones_like(mine)]))
    assert (np.isnan(two[0]) if np.isnan(want) else two[0] == want) and np.isfinite(two[1])
    assert comm.allreduce(1) == comm.size  # every rank got here


@pytest.mark.mpi
def test_canonical_ids():
    """The ids number all vertices in the order of their exact coordinates, ghosts included."""
    from cardiac_coordinates.parallel import canonical_ids, dof_coordinates, gather, owned_to_ghosts

    _, V = _cube(4)
    n = V.dofmap.index_map.size_local
    ids = canonical_ids(V)
    x = dof_coordinates(V)
    g = gather(MPI.COMM_WORLD, ids[:n])
    assert np.array_equal(np.sort(g), np.arange(V.dofmap.index_map.size_global))
    xs = np.empty((len(g), 3))
    xs[g] = gather(MPI.COMM_WORLD, x[:n])
    assert np.array_equal(np.lexsort(xs.T[::-1]), np.arange(len(g)))
    assert np.array_equal(owned_to_ghosts(V, ids.astype(float)), ids)


@pytest.mark.mpi
def test_mean_edge_length_partition_independent(biv_fine, biv_fine_serial):
    """The mean edge length has the same bits on any number of ranks (exact sum)."""
    from cardiac_coordinates.parallel import mean_edge_length

    assert mean_edge_length(biv_fine[0]) == mean_edge_length(biv_fine_serial[0])


# --- reference cases (slow) --------------------------------------------------------------------


@pytest.fixture(scope="module")
def _reference_root(reference_zip, tmp_path_factory):
    comm = MPI.COMM_WORLD
    root = comm.bcast(str(tmp_path_factory.mktemp("cx")) if comm.rank == 0 else None, root=0)
    return reference_zip, root


def _fmt(st):
    a = st["all"]
    if not a["n"]:
        return "n=0"
    bands = " ".join(
        f"{k}:{w['median']:.4f}/{w['p95']:.4f}" if w["n"] else f"{k}:-"
        for k, w in st["bands"].items()
    )
    return (
        f"n={a['n']} med={a['median']:.4f} p95={a['p95']:.4f} p99={a['p99']:.4f} "
        f"max={a['max']:.4f} | bands med/p95 {bands}"
    )


#: Thresholds (author's go/no-go decision, Task 12): |Δ| against the reference per region
VENTRICLE_RT = {"median": 0.005, "p95": 0.025}  # circular
VENTRICLE_AB = {"median": 0.01, "p95": 0.06}
BRIDGE_MEDIAN = {"rt": 0.005, "ab": 0.025}  # each bridge


@pytest.mark.slow
@pytest.mark.parametrize("case", COBIVECOX_CASES)
def test_reference_rt_ab(_reference_root, case):
    """CobivecoX rt and ab on all reference cases with the package defaults: finite everywhere,
    in range, and within the go/no-go thresholds against the reference (statistics printed)."""
    from cardiac_coordinates import datasets, inputs
    from cardiac_coordinates.compare import coordinates_for_case, region_stats

    comm = MPI.COMM_WORLD
    zip_path, root = _reference_root
    if comm.rank == 0 and not os.path.isdir(os.path.join(root, case)):
        datasets.extract_case(zip_path, case, root)
    comm.barrier()
    case_dir = os.path.join(root, case)
    mesh, ffun, markers = inputs.from_cobiveco_folder(case_dir, comm, case=case)
    ours = coordinates_for_case(mesh, ffun, markers)

    for k in ("rt", "rtSin", "rtCos", "ab", "bridge"):
        assert np.all(np.isfinite(ours[k])), k
    bridge = ours["bridge"]
    assert set(np.unique(bridge)) == {0.0, 1.0, 2.0}
    vent = bridge == 0
    assert np.all((ours["rt"][vent] >= 0) & (ours["rt"][vent] <= 1))
    assert np.all((ours["ab"][vent] >= 0) & (ours["ab"][vent] <= 1))
    assert np.all(np.abs(ours["rtSin"]) <= 1) and np.all(np.abs(ours["rtCos"]) <= 1)
    assert np.allclose(ours["rtSin"][~vent], np.sin(2 * np.pi * ours["rt"][~vent]))
    # bridges: the code's scaling, rt = 1 + (1 - ratio)/2, ab = 1 + ratio/2, ratio clipped to [0, 1]
    for k in ("rt", "ab"):
        v = ours[k][~vent]
        assert np.all((v >= 1.0) & (v <= 1.5)), (k, v.min(), v.max())
    if comm.rank != 0:
        return
    stats = region_stats(ours, os.path.join(case_dir, "result.vtu"), mesh_h=ours["h"])
    print(f"\nCX {case} nv={len(bridge)} label mismatches={stats['label_mismatch']}")
    for region in ("ventricles", "lv_bridge", "rv_bridge"):
        for k in ("rt", "ab"):
            print(f"  {region:10s} {k:2s} {_fmt(stats[region][k])}")
    print(f"  bridge range rt [{ours['rt'][~vent].min():.4f}, {ours['rt'][~vent].max():.4f}] "
          f"ab [{ours['ab'][~vent].min():.4f}, {ours['ab'][~vent].max():.4f}]")  # fmt: skip
    for k, lim in (("rt", VENTRICLE_RT), ("ab", VENTRICLE_AB)):
        a = stats["ventricles"][k]["all"]
        assert a["median"] < lim["median"] and a["p95"] < lim["p95"], ("ventricles", k, a)
    for region in ("lv_bridge", "rv_bridge"):
        for k, lim in BRIDGE_MEDIAN.items():
            a = stats[region][k]["all"]
            assert a["median"] < lim, (region, k, a["median"])


@pytest.mark.slow
@pytest.mark.mpi
@pytest.mark.filterwarnings("ignore:Optimization of lambda failed")  # see docs/differences.md
def test_cobivecox_without_base(ukb_mean):
    """CobivecoX on the UKB mean shape (LV_ENDO, RV_ENDO, EPI and the four valves, no BASE): runs,
    every output finite and in range, ``tv`` binary, both bridges present."""
    from cardiac_coordinates import compute
    from cardiac_coordinates.markers import boundaries_from_markers

    mesh, ffun, markers = ukb_mean
    assert boundaries_from_markers(markers).base is None
    c = compute(mesh, ffun, markers)
    assert c.variant == "cobivecox"
    n = c.tv.function_space.dofmap.index_map.size_local
    v = {k: getattr(c, k).x.array[:n] for k in ("tv", "tm", "ab", "rt", "rt_sin", "rt_cos")}
    bridge = c.bridge.x.array[:n]
    for k, a in v.items():
        assert np.all(np.isfinite(a)), k
    assert np.all(np.isin(v["tv"], (0.0, 1.0)))
    assert np.all((v["tm"] >= 0) & (v["tm"] <= 1))
    comm = mesh.comm
    labels = set().union(*comm.allgather(set(np.unique(bridge).tolist())))
    assert labels == {0.0, 1.0, 2.0}
    vent = bridge == 0
    assert np.all((v["rt"][vent] >= 0) & (v["rt"][vent] <= 1))
    assert np.all((v["ab"][vent] >= 0) & (v["ab"][vent] <= 1))
    assert np.all(np.abs(v["rt_sin"]) <= 1) and np.all(np.abs(v["rt_cos"]) <= 1)
    for k in ("rt", "ab"):
        assert np.all((v[k][~vent] >= 1.0) & (v[k][~vent] <= 1.5)), k
    # the clipping is recorded; on fresh meshes it is usually 0, rarely large (docs/differences.md)
    clipped = c.options["bridge_clipped"]
    assert set(clipped) == {"lv", "rv"}
    assert all(clipped[s][k] >= 0.0 for s in clipped for k in ("rt", "ab"))
    # ab: 0 at the apex, 1 at the valves, increasing from the apex towards the base
    x = c.tv.function_space.tabulate_dof_coordinates()[:n]
    s = (x - c.axes.apex) @ -c.axes.long_axis
    s_all = np.concatenate(comm.allgather(s[vent]))
    ab_all = np.concatenate(comm.allgather(v["ab"][vent]))
    rho = np.corrcoef(np.argsort(np.argsort(s_all)), np.argsort(np.argsort(ab_all)))[0, 1]
    assert rho > 0.9, rho


@pytest.mark.slow
@pytest.mark.mpi
@pytest.mark.filterwarnings("ignore:Optimization of lambda failed")  # see docs/differences.md
def test_cobivecox_bridge_ratio_clipped(ukb_mean, monkeypatch, caplog):
    """A second trajectory distance of the opposite sign (forced on the LV bridge's rt: d2 = -d1/2,
    as the discretisation error gives next to the class where a distance is 0) puts the ratio
    d1/(d1 + d2) at 2: rt stays in [1, 1.5] on the bridges, and the change, half of the ratio's
    (2 - 1)/2, is recorded in ``options["bridge_clipped"]`` and logged (on rank 0) as a warning."""
    from cardiac_coordinates import cobivecox, compute

    real = cobivecox.trajectory_distance
    d1 = {}

    def flipped(V, T, start, opts, label, eps):
        f = real(V, T, start, opts, label, eps)
        if label == "rt_lv_1":
            d1["x"] = f.x.array.copy()
        elif label == "rt_lv_2":
            f.x.array[:] = -0.5 * d1["x"]
        return f

    monkeypatch.setattr(cobivecox, "trajectory_distance", flipped)
    mesh, ffun, markers = ukb_mean
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        c = compute(mesh, ffun, markers)
    n = c.rt.function_space.dofmap.index_map.size_local
    bridge = c.bridge.x.array[:n]
    for k in ("rt", "ab"):
        v = getattr(c, k).x.array[:n][bridge > 0]
        assert np.all((v >= 1.0) & (v <= 1.5)), (k, v.min(), v.max())
    clipped = c.options["bridge_clipped"]
    assert clipped["lv"]["rt"] == pytest.approx(0.5), clipped
    logged = [r.getMessage() for r in caplog.records if "clipping" in r.getMessage()]
    if mesh.comm.rank == 0:
        assert any(m.startswith("LV bridge") and "rt by up to 0.5" in m for m in logged), logged
    else:
        assert not logged
