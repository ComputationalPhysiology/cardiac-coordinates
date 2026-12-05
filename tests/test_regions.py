"""AHA (LV), Zhong (RV) and LVOT/outlet/inlet regions from the coordinates."""

import json
import os
import warnings

from mpi4py import MPI

import basix.ufl
import dolfinx
import numpy as np
import pytest
import ufl

from cardiac_coordinates import Coordinates, compute, region_markers, regions
from cardiac_coordinates.axes import HeartAxes
from cardiac_coordinates.datasets import COBIVECOX_CASES
from cardiac_coordinates.parallel import gather

LAMBDA = "Optimization of lambda failed"
M = region_markers()
TAG = {k: v[0] for k, v in M.items()}
#: the regions a flat-base mesh cannot have
VALVE_REGIONS = ["RV-OUTLET", "RV-INLET", "LVOT"]


def up(x):
    return float(np.nextafter(x, 2.0))


def down(x):
    return float(np.nextafter(x, -2.0))


# --- synthetic coordinates on disjoint cells ---------------------------------------------------

#: reference tetrahedron of the disjoint cells; cell i is shifted by (i, 0, z_i)
_TET = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.1]])


def _disjoint_coords(cells, heights=None, bridge=False):
    """A mesh of ``len(cells)`` disjoint tetrahedra (no shared vertex) and a `Coordinates` whose
    fields take, on cell i, the values ``cells[i]`` (keys ``tv`` (the Laplace solution), ``ab``,
    ``rt``, ``bridge``; each a scalar for all four vertices or four vertex values, in the order of
    `_TET`). Distributed over COMM_WORLD; cell i is the one with x in [i, i + 0.5]."""
    comm = MPI.COMM_WORLD
    n = len(cells)
    heights = np.zeros(n) if heights is None else np.asarray(heights, dtype=float)
    if comm.rank == 0:
        x = np.concatenate([_TET + [i, 0.0, heights[i]] for i in range(n)])
        topo = np.arange(4 * n, dtype=np.int64).reshape(n, 4)
    else:
        x = np.empty((0, 3))
        topo = np.empty((0, 4), dtype=np.int64)
    element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    mesh = dolfinx.mesh.create_mesh(comm, topo, ufl.Mesh(element), x)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))

    def field(key, default):
        def f(p):
            i = np.floor(p[0] + 1e-12).astype(int)
            local = np.select(
                [p[0] - i > 0.25, p[1] > 0.25, p[2] - heights[i] > 0.05], [1, 2, 3], default=0
            )
            out = np.empty(p.shape[1])
            for j, (ii, ll) in enumerate(zip(i, local)):
                v = cells[ii].get(key, default)
                out[j] = v[ll] if np.ndim(v) else v
            return out

        g = dolfinx.fem.Function(V, name=key)
        g.interpolate(f)
        return g

    tv = field("tv", 0.0)
    fdim = mesh.topology.dim - 1
    ffun = dolfinx.mesh.meshtags(mesh, fdim, np.empty(0, np.int32), np.empty(0, np.int32))
    axes = HeartAxes(
        long_axis=np.array([0.0, 0.0, -1.0]),
        left_right=np.array([1.0, 0.0, 0.0]),
        ant_post=np.array([0.0, 1.0, 0.0]),
        apex=np.zeros(3),
        R=np.eye(4),
        septal_curve_ant=np.zeros((0, 3)),
        septal_curve_post=np.zeros((0, 3)),
    )
    return Coordinates(
        mesh=mesh,
        ffun=ffun,
        markers={},
        variant="cobivecox" if bridge else "cobiveco",
        tv=tv,
        tm=field("tm", 0.0),
        ab=field("ab", 0.5),
        rt=field("rt", 0.0),
        rt_sin=field("rtSin", 0.0),
        rt_cos=field("rtCos", 1.0),
        bridge=field("bridge", 0.0) if bridge else None,
        laplace={"tv": tv},
        axes=axes,
        valve_centres={},
        options={},
        version="0",
    )


def _check(cells, expected, heights=None, bridge=False, **kwargs):
    coords = _disjoint_coords(cells, heights, bridge)
    tags, markers, empty = regions(coords, **kwargs)
    mesh = coords.mesh
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local
    assert tags.dim == tdim
    assert np.array_equal(np.sort(tags.indices), np.arange(ncells))
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, tags.indices)
    index = gather(mesh.comm, np.floor(mid[:, 0]).astype(np.int64))
    values = gather(mesh.comm, tags.values.astype(np.int64))
    got = np.full(len(cells), -1)
    got[index] = values
    names = {v[0]: k for k, v in markers.items()}
    bad = [(i, cells[i], names.get(g), names.get(e)) for i, (g, e) in enumerate(zip(got, expected))
           if g != e]  # fmt: skip
    assert not bad, bad
    return empty


def _lv(ab, rt):
    return {"tv": 0.0, "ab": ab, "rt": rt}


def _rv(ab, rt):
    return {"tv": 1.0, "ab": ab, "rt": rt}


def test_region_markers_as_cardiac_geometriesx():
    cg = pytest.importorskip("cardiac_geometries.aha", exc_type=ImportError)
    assert region_markers() == cg.biv_region_markers()
    assert sorted(v[0] for v in M.values()) == list(range(1, 34))


@pytest.mark.mpi
def test_aha_thresholds():
    """Every boundary of the AHA table (levels (a, b] as the authors' script, sectors [a, b))."""
    basal, mid, apical = 0.85, 0.55, 0.25
    cases = [
        # levels (sector anterior, rt = 0.55)
        (_lv(0.0, 0.55), "APEX"),
        (_lv(0.1, 0.55), "APEX"),
        (_lv(up(0.1), 0.55), "APICAL-ANTERIOR"),
        (_lv(0.4, 0.55), "APICAL-ANTERIOR"),
        (_lv(up(0.4), 0.55), "MID-ANTERIOR"),
        (_lv(0.7, 0.55), "MID-ANTERIOR"),
        (_lv(up(0.7), 0.55), "BASAL-ANTERIOR"),
        (_lv(1.0, 0.55), "BASAL-ANTERIOR"),
    ]
    for ab, level in ((basal, "BASAL"), (mid, "MID")):
        cases += [
            (_lv(ab, 0.0), f"{level}-INFERIOR"),
            (_lv(ab, down(1 / 6)), f"{level}-INFERIOR"),
            (_lv(ab, 1 / 6), f"{level}-POSTERIOR"),  # inferolateral
            (_lv(ab, down(1 / 3)), f"{level}-POSTERIOR"),
            (_lv(ab, 1 / 3), f"{level}-LATERAL"),  # anterolateral
            (_lv(ab, down(1 / 2)), f"{level}-LATERAL"),
            (_lv(ab, 1 / 2), f"{level}-ANTERIOR"),
            (_lv(ab, down(2 / 3)), f"{level}-ANTERIOR"),
            (_lv(ab, 2 / 3), f"{level}-ANTEROSEPTAL"),
            (_lv(ab, down(5 / 6)), f"{level}-ANTEROSEPTAL"),
            (_lv(ab, 5 / 6), f"{level}-SEPTAL"),  # inferoseptal
            (_lv(ab, down(1.0)), f"{level}-SEPTAL"),
            (_lv(ab, 1.0), f"{level}-INFERIOR"),
        ]
    cases += [
        (_lv(apical, 0.0), "APICAL-INFERIOR"),
        (_lv(apical, down(5 / 24)), "APICAL-INFERIOR"),
        (_lv(apical, 5 / 24), "APICAL-LATERAL"),
        (_lv(apical, down(11 / 24)), "APICAL-LATERAL"),
        (_lv(apical, 11 / 24), "APICAL-ANTERIOR"),
        (_lv(apical, down(17 / 24)), "APICAL-ANTERIOR"),
        (_lv(apical, 17 / 24), "APICAL-SEPTAL"),
        (_lv(apical, down(23 / 24)), "APICAL-SEPTAL"),
        (_lv(apical, 23 / 24), "APICAL-INFERIOR"),
        (_lv(apical, 1.0), "APICAL-INFERIOR"),
        (_lv(0.05, 0.3), "APEX"),
    ]
    _check([c for c, _ in cases], [TAG[n] for _, n in cases])


@pytest.mark.mpi
def test_zhong_thresholds():
    basal, mid, apical = 0.85, 0.55, 0.25
    cases = [
        (_rv(0.0, 0.5), "RV-APICAL-ANTERIOR"),  # no apex cap: ab <= 1/10 is apical
        (_rv(0.1, 0.5), "RV-APICAL-ANTERIOR"),
        (_rv(up(0.1), 0.5), "RV-APICAL-ANTERIOR"),
        (_rv(0.4, 0.5), "RV-APICAL-ANTERIOR"),
        (_rv(up(0.4), 0.5), "RV-MID-ANTERIOR"),
        (_rv(0.7, 0.5), "RV-MID-ANTERIOR"),
        (_rv(up(0.7), 0.5), "RV-BASAL-ANTERIOR"),
        (_rv(1.0, 0.5), "RV-BASAL-ANTERIOR"),
    ]
    for ab, level in ((basal, "BASAL"), (mid, "MID")):
        cases += [
            (_rv(ab, 0.0), f"RV-{level}-INFERIOR"),
            (_rv(ab, down(2 / 9)), f"RV-{level}-INFERIOR"),
            (_rv(ab, 2 / 9), f"RV-{level}-LATERAL"),
            (_rv(ab, down(4 / 9)), f"RV-{level}-LATERAL"),
            (_rv(ab, 4 / 9), f"RV-{level}-ANTERIOR"),
            (_rv(ab, down(2 / 3)), f"RV-{level}-ANTERIOR"),
            (_rv(ab, 2 / 3), f"RV-{level}-ANTEROSEPTAL"),
            (_rv(ab, down(5 / 6)), f"RV-{level}-ANTEROSEPTAL"),
            (_rv(ab, 5 / 6), f"RV-{level}-INFEROSEPTAL"),
            (_rv(ab, down(1.0)), f"RV-{level}-INFEROSEPTAL"),
            (_rv(ab, 1.0), f"RV-{level}-INFERIOR"),
        ]
    for ab in (apical, 0.05):
        cases += [
            (_rv(ab, 0.0), "RV-APICAL-INFERIOR"),
            (_rv(ab, down(1 / 3)), "RV-APICAL-INFERIOR"),
            (_rv(ab, 1 / 3), "RV-APICAL-ANTERIOR"),
            (_rv(ab, down(2 / 3)), "RV-APICAL-ANTERIOR"),
            (_rv(ab, 2 / 3), "RV-APICAL-SEPTAL"),
            (_rv(ab, down(1.0)), "RV-APICAL-SEPTAL"),
            (_rv(ab, 1.0), "RV-APICAL-INFERIOR"),
        ]
    _check([c for c, _ in cases], [TAG[n] for _, n in cases])


@pytest.mark.mpi
def test_lv_rv_split():
    """Septal cells (rt in [2/3, 1)) are RV for tv > 1 - rv_septum_fraction, free-wall cells for
    tv >= 0.5."""
    sep, free = 0.75, 0.3  # basal anteroseptal / anterolateral
    cases = [
        ({"tv": 0.5, "ab": 0.85, "rt": sep}, "BASAL-ANTEROSEPTAL"),
        ({"tv": up(0.5), "ab": 0.85, "rt": sep}, "RV-BASAL-ANTEROSEPTAL"),
        ({"tv": down(0.5), "ab": 0.85, "rt": free}, "BASAL-POSTERIOR"),
        ({"tv": 0.5, "ab": 0.85, "rt": free}, "RV-BASAL-LATERAL"),
    ]
    _check([c for c, _ in cases], [TAG[n] for _, n in cases])
    cases = [
        ({"tv": 1 - 1 / 3, "ab": 0.85, "rt": sep}, "BASAL-ANTEROSEPTAL"),
        ({"tv": up(1 - 1 / 3), "ab": 0.85, "rt": sep}, "RV-BASAL-ANTEROSEPTAL"),
        ({"tv": 0.5, "ab": 0.85, "rt": free}, "RV-BASAL-LATERAL"),  # free wall unchanged
    ]
    _check([c for c, _ in cases], [TAG[n] for _, n in cases], rv_septum_fraction=1 / 3)


@pytest.mark.mpi
def test_rv_septum_fraction_extremes():
    """0: the whole septum is LV (even at tv = 1); 1: all of it is RV (even at tv = 0). The free
    wall follows tv >= 0.5 either way."""
    cells = [
        {"tv": 1.0, "ab": 0.85, "rt": 0.75},
        {"tv": 0.0, "ab": 0.85, "rt": 0.75},
        {"tv": 0.9, "ab": 0.55, "rt": 0.9},
        {"tv": 0.1, "ab": 0.55, "rt": 0.9},
        {"tv": 1.0, "ab": 0.85, "rt": 0.3},
        {"tv": 0.0, "ab": 0.85, "rt": 0.3},
    ]
    lv = ["BASAL-ANTEROSEPTAL", "BASAL-ANTEROSEPTAL", "MID-SEPTAL", "MID-SEPTAL"]
    rv = ["RV-BASAL-ANTEROSEPTAL"] * 2 + ["RV-MID-INFEROSEPTAL"] * 2
    free = ["RV-BASAL-LATERAL", "BASAL-POSTERIOR"]
    _check(cells, [TAG[n] for n in lv + free], rv_septum_fraction=0.0)
    _check(cells, [TAG[n] for n in rv + free], rv_septum_fraction=1.0)
    for f in (-0.1, 1.1):
        with pytest.raises(ValueError, match="rv_septum_fraction"):
            regions(_disjoint_coords(cells), rv_septum_fraction=f)


@pytest.mark.mpi
def test_rt_seam():
    """A cell across the rt 0/1 seam gets the circular midpoint: (0.99, 0.99, 0.01, 0.03) is
    0.005 (inferior), not 0.505 (anterior); its septal/free-wall side follows."""
    cases = [
        ({"tv": 0.0, "ab": 0.85, "rt": [0.99, 0.99, 0.01, 0.03]}, "BASAL-INFERIOR"),
        ({"tv": 0.0, "ab": 0.85, "rt": [0.9, 0.95, 0.0, 0.0]}, "BASAL-SEPTAL"),  # 0.9625
        ({"tv": 0.0, "ab": 0.25, "rt": [0.9, 0.9, 0.0, 0.1]}, "APICAL-INFERIOR"),  # 0.975
        # RV: 0.995 is septal (inferoseptal), 0.0125 free wall (inferior)
        ({"tv": 0.6, "ab": 0.85, "rt": [0.99, 0.99, 1.0, 0.0]}, "RV-BASAL-INFEROSEPTAL"),
        ({"tv": 0.6, "ab": 0.85, "rt": [0.98, 0.99, 0.03, 0.05]}, "RV-BASAL-INFERIOR"),
        # no seam: the plain mean
        ({"tv": 0.0, "ab": 0.85, "rt": [0.4, 0.5, 0.6, 0.7]}, "BASAL-ANTERIOR"),
    ]
    _check([c for c, _ in cases], [TAG[n] for _, n in cases])


@pytest.mark.mpi
def test_midpoint_values():
    """Levels and the LV/RV side come from the mean of the vertex values (P1 at the midpoint)."""
    cases = [
        ({"tv": 0.0, "ab": [0.0, 0.0, 0.2, 0.2], "rt": 0.55}, "APEX"),  # 0.1
        ({"tv": 0.0, "ab": [0.0, 0.0, 0.2, 0.25], "rt": 0.55}, "APICAL-ANTERIOR"),
        ({"tv": [0.0, 0.0, 1.0, 1.0], "ab": 0.85, "rt": 0.3}, "RV-BASAL-LATERAL"),  # 0.5
        ({"tv": [0.0, 0.0, 1.0, 0.9], "ab": 0.85, "rt": 0.3}, "BASAL-POSTERIOR"),
    ]
    _check([c for c, _ in cases], [TAG[n] for _, n in cases])


@pytest.mark.mpi
def test_bridge_regions():
    """LV bridge cells (a vertex with bridge 1) are the LVOT; RV bridge cells are split at rt 1.25,
    averaged over their RV-bridge vertices (1 at the tricuspid valve: inlet)."""
    vent = {"tv": 0.0, "ab": 0.85, "rt": 0.55}
    cases = [
        (vent, "BASAL-ANTERIOR"),
        (
            {
                "bridge": [0, 0, 1, 1],
                "tv": 0.0,
                "ab": [0.9, 0.9, 1.2, 1.2],
                "rt": [0.3, 0.3, 1.2, 1.2],
            },
            "LVOT",
        ),  # fmt: skip
        ({"bridge": 1, "tv": 1.0, "ab": 1.3, "rt": 1.45}, "LVOT"),
        ({"bridge": [0, 2, 2, 2], "tv": 1.0, "ab": 1.1, "rt": [0.9, 1.2, 1.2, 1.3]}, "RV-INLET"),
        ({"bridge": 2, "tv": 1.0, "ab": 1.1, "rt": down(1.25)}, "RV-INLET"),
        ({"bridge": 2, "tv": 1.0, "ab": 1.1, "rt": 1.25}, "RV-OUTLET"),
        (
            {"bridge": [0, 2, 2, 2], "tv": 1.0, "ab": 1.1, "rt": [0.1, 1.25, 1.25, 1.25]},
            "RV-OUTLET",
        ),  # fmt: skip
        ({"bridge": 2, "tv": 1.0, "ab": 1.4, "rt": 1.0}, "RV-INLET"),
        ({"bridge": [0, 2, 2, 1], "tv": 1.0, "ab": 1.1, "rt": 1.4}, "LVOT"),  # the LV wins
    ]
    empty = _check([c for c, _ in cases], [TAG[n] for _, n in cases], bridge=True)
    assert not set(VALVE_REGIONS) & set(empty)


@pytest.mark.mpi
def test_short_axis_levels():
    """Levels from s = (x - apex) . (-long_axis) / L, with L the largest such value over the
    ventricle vertices (here 10, the top vertex of the last cell); ab is ignored."""
    heights = [0.0, 1.5, 4.5, 7.5, 9.9, 0.97, 3.97, 6.97]
    # midpoint z = height + 0.025: s = 0.0025, 0.1525, 0.4525, 0.7525, 0.9925, 0.0995,
    # 0.3995, 0.6995
    cells = [{"tv": 0.0, "ab": 0.05, "rt": 0.55} for _ in heights]
    expected = ["APEX", "APICAL-ANTERIOR", "MID-ANTERIOR", "BASAL-ANTERIOR", "BASAL-ANTERIOR"]
    expected += ["APEX", "APICAL-ANTERIOR", "MID-ANTERIOR"]
    _check(cells, [TAG[n] for n in expected], heights=heights, levels="short-axis")
    # ab levels on the same cells: all apex
    _check(cells, [TAG["APEX"]] * len(cells), heights=heights)
    # bridge vertices do not count for L: a bridge cell above the ventricles changes nothing
    cells_b = cells + [{"bridge": 1, "tv": 0.0, "ab": 1.2, "rt": 1.2}]
    _check(cells_b, [TAG[n] for n in expected + ["LVOT"]], heights=heights + [20.0],
           bridge=True, levels="short-axis")  # fmt: skip
    with pytest.raises(ValueError, match="levels"):
        regions(_disjoint_coords(cells), levels="long-axis")


@pytest.mark.mpi
def test_flat_base_empty_regions(biv_flat_regions):
    tags, markers, empty = biv_flat_regions
    assert markers == M
    for name in VALVE_REGIONS:
        assert name in empty
    print("empty on biv_flat:", empty)


# --- on a computed flat-base BiV -----------------------------------------------------------------


def _compute(biv):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=LAMBDA)
        return compute(*biv)


@pytest.fixture(scope="module")
def biv_flat_coords(biv_flat):
    return _compute(biv_flat)


@pytest.fixture(scope="module")
def biv_flat_regions(biv_flat_coords):
    return regions(biv_flat_coords)


def _rows(mesh, tags):
    """(sorted exact vertex coordinates of the cell, tag) of every owned cell, gathered on every
    rank and sorted: comparable between partitions."""
    tdim = mesh.topology.dim
    nodes = dolfinx.mesh.entities_to_geometry(mesh, tdim, tags.indices, False)[:, :4]
    pts = mesh.geometry.x[nodes]
    pts = np.array([p[np.lexsort(p.T)] for p in pts]).reshape(len(tags.indices), 12)
    rows = gather(mesh.comm, np.hstack([pts, tags.values[:, None].astype(float)]))
    return rows[np.lexsort(rows.T)]


@pytest.mark.mpi
def test_regions_partition_independent(biv_flat_coords, biv_flat_serial):
    """The same tags on COMM_WORLD (1, 2 or 4 ranks) as on one rank, cell by cell; also with
    short-axis levels and another septum split."""
    serial = _compute(biv_flat_serial)
    for kwargs in ({}, {"levels": "short-axis", "rv_septum_fraction": 1 / 3}):
        a = _rows(biv_flat_coords.mesh, regions(biv_flat_coords, **kwargs)[0])
        b = _rows(serial.mesh, regions(serial, **kwargs)[0])
        assert np.array_equal(a[:, :12], b[:, :12])
        diff = np.flatnonzero(a[:, 12] != b[:, 12])
        assert diff.size == 0, (kwargs, diff.size, a[diff[:5], 12], b[diff[:5], 12])


# --- slow: UKB mean shape and the CobivecoX patients ---------------------------------------------


def _counts(tags, comm):
    c = np.zeros(34, dtype=np.int64)
    np.add.at(c, tags.values, 1)
    return comm.allreduce(c, op=MPI.SUM)


@pytest.mark.slow
def test_ukb_vs_template(ukb_mean_geo):
    """UKB mean shape, short-axis levels: every region non-empty; the overlap (Dice, by cell)
    per region with cardiac-geometriesx's template regions (`biv_regions`) is printed (recorded,
    no threshold)."""
    biv_regions = pytest.importorskip("cardiac_geometries.aha", exc_type=ImportError).biv_regions

    geo, folder = ukb_mean_geo
    comm = geo.mesh.comm
    markers = {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}
    coords = _compute((geo.mesh, geo.ffun, markers))
    with open(os.path.join(folder, "landmarks_ED.json")) as f:
        landmarks = json.load(f)
    ours, markers_r, empty = regions(coords, levels="short-axis")
    ref, _ = biv_regions(geo.mesh, geo.ffun, geo.markers, landmarks)
    assert np.array_equal(ours.indices, ref.indices)
    a, b = ours.values, ref.values
    inter = np.zeros(34, dtype=np.int64)
    np.add.at(inter, a[a == b], 1)
    inter = comm.allreduce(inter, op=MPI.SUM)
    na, nb = _counts(ours, comm), _counts(ref, comm)
    if comm.rank == 0:
        print("\nregion                    ours  template  dice")
        for name, (t, _) in markers_r.items():
            dice = 2 * inter[t] / max(na[t] + nb[t], 1)
            print(f"{t:2d} {name:24s} {na[t]:5d} {nb[t]:8d}  {dice:.3f}")
        print(f"agreement (all cells): {inter.sum() / na.sum():.3f}")
    assert empty == [], empty


@pytest.fixture(scope="module")
def _reference_root(reference_zip, tmp_path_factory):
    comm = MPI.COMM_WORLD
    root = comm.bcast(str(tmp_path_factory.mktemp("rg")) if comm.rank == 0 else None, root=0)
    return reference_zip, root


@pytest.fixture(scope="module")
def reference_regions(_reference_root):
    """Region tags of all CobivecoX cases (computed once): case -> (counts per tag, the mean
    distances of the inlet and outlet cells to the tricuspid and pulmonary valve centres)."""
    from cardiac_coordinates import datasets, inputs

    comm = MPI.COMM_WORLD
    zip_path, root = _reference_root
    out = {}
    for case in COBIVECOX_CASES:
        if comm.rank == 0 and not os.path.isdir(os.path.join(root, case)):
            datasets.extract_case(zip_path, case, root)
        comm.barrier()
        mesh, ffun, markers = inputs.from_cobiveco_folder(os.path.join(root, case), comm, case=case)
        coords = _compute((mesh, ffun, markers))  # lambda fallbacks expected (Task 10)
        tags, _, empty = regions(coords)
        mid = dolfinx.mesh.compute_midpoints(mesh, 3, tags.indices)
        dist = {}
        for name in ("RV-INLET", "RV-OUTLET"):
            sel = mid[tags.values == TAG[name]]
            for valve in ("tv", "pv"):
                d = np.linalg.norm(sel - coords.valve_centres[valve], axis=1)
                total = comm.allreduce(np.array([d.sum(), d.size]), op=MPI.SUM)
                dist[(name, valve)] = total[0] / max(total[1], 1)
        out[case] = (_counts(tags, comm), empty, dist)
        del coords, tags, mesh, ffun
    return out


@pytest.mark.slow
def test_regions_reference_cases(reference_regions):
    """All ten CobivecoX patients: all 33 regions non-empty; the inlet lies nearer the tricuspid
    valve and the outlet nearer the pulmonary valve (the RV bridge orientation)."""
    comm = MPI.COMM_WORLD
    names = {v[0]: k for k, v in M.items()}
    if comm.rank == 0:
        print("\ncase        " + " ".join(f"{t:5d}" for t in range(1, 34)))
        for case, (counts, _, dist) in reference_regions.items():
            print(f"{case}  " + " ".join(f"{c:5d}" for c in counts[1:]))
            print(
                "  inlet->TV {:.1f} PV {:.1f}; outlet->TV {:.1f} PV {:.1f}".format(
                    dist[("RV-INLET", "tv")],
                    dist[("RV-INLET", "pv")],
                    dist[("RV-OUTLET", "tv")],
                    dist[("RV-OUTLET", "pv")],
                )
            )
    for case, (counts, empty, dist) in reference_regions.items():
        assert empty == [], (case, empty)
        assert all(counts[t] > 0 for t in names), case
        assert dist[("RV-INLET", "tv")] < dist[("RV-INLET", "pv")], case
        assert dist[("RV-OUTLET", "pv")] < dist[("RV-OUTLET", "tv")], case


def test_regions_rejects_other_results():
    """A result that is not Cobiveco/CobivecoX (e.g. UVC): a ValueError, not an AttributeError."""
    from cardiac_coordinates.regions import regions

    with pytest.raises(ValueError, match="Cobiveco or CobivecoX result"):
        regions(object())  # type: ignore[arg-type]
