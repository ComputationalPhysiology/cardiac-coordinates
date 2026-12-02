"""The LV valve bridge of UVC (Bayer 2018 §2.9.2): `uvc.bridges` and ``compute(bridges=...)``.

No reference implementation exists (``@uvc`` has no bridges): the tests check the values the
paper states (z in [1, 1.25] and z > 1 only in the bridge, z = 1.0 / 1.25 on the free-wall /
septal ring, φ = -π / +π on the mitral / aortic rim), continuity of z across the free-wall ring,
the fallback when the cut fails, and rank independence. Measured values are in the comments.
"""

import logging

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates import bridges as cut
from cardiac_coordinates.markers import Boundaries
from cardiac_coordinates.parallel import dof_coordinates, gather
from cardiac_coordinates.uvc import compute
from cardiac_coordinates.uvc.bridges import (
    PHI_INFLOW,
    PHI_OUTFLOW,
    RING_FREE_WALL,
    RING_SEPTUM,
    biv_lv_bridge,
    lv_bridge,
    lv_long_axis,
)
from cardiac_coordinates.uvc.inputs import boundaries
from cardiac_coordinates.uvc.septum import rv_septum
from cardiac_coordinates.uvc.split import _facet_mask, _owned_facets, split

pytestmark = pytest.mark.mpi


def _owned(V, mask):
    return np.asarray(mask)[: V.dofmap.index_map.size_local]


def _count(V, mask):
    return V.mesh.comm.allreduce(int(np.count_nonzero(_owned(V, mask))))


def _range(comm, values):
    """(min, max) of ``values`` over all ranks (a rank may hold none)."""
    v = np.asarray(values, dtype=float)
    lo = comm.allreduce(float(v.min(initial=np.inf)), op=MPI.MIN)
    hi = comm.allreduce(float(v.max(initial=-np.inf)), op=MPI.MAX)
    return lo, hi


def _biv_bridge(mesh, ffun, markers):
    """The LV bridge as `compute` makes it (the same deterministic steps)."""
    b = boundaries(markers)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    septum = rv_septum(mesh, ffun, b, "laplace", 0.005, None, {})
    s = split(V, ffun, b, septum)
    return V, b, biv_lv_bridge(V, ffun, b, s, septum)


def _ring_edge_jump(V, z, br, part):
    """Max |z(w) - z(v)| over the edges from a vertex v of the ring ``part`` to a vertex w off the
    ring (bridge or ventricle side), over all ranks."""
    cd = V.dofmap.list
    on_part = part[cd]
    off_ring = ~br.ring[cd]
    jump = 0.0
    for i in range(cd.shape[1]):
        for j in range(cd.shape[1]):
            m = on_part[:, i] & off_ring[:, j]
            if np.any(m):
                jump = max(jump, float(np.max(np.abs(z[cd[m, j]] - z[cd[m, i]]))))
    return V.mesh.comm.allreduce(jump, op=MPI.MAX)


# --- arguments -----------------------------------------------------------------------------------


def test_bridges_argument_checked_before_solving(biv_flat):
    mesh, ffun, markers = biv_flat
    with pytest.raises(ValueError, match="unknown bridges"):
        compute(mesh, ffun, markers, bridges=("rv",))
    with pytest.raises(ValueError, match="needs the MV and AV"):
        compute(mesh, ffun, markers, bridges=("lv",))


def test_no_bridge_by_default_on_a_flat_base(biv_fine):
    """Without valves the default is no bridge (``UVC.bridge`` None)."""
    mesh, ffun, markers = biv_fine
    c = compute(mesh, ffun, markers)
    assert c.bridge is None and c.options["bridges"] == [] and "bridges" not in c.info


# --- UKB mean shape, BiV with valves ---------------------------------------------------------


class _Warnings(logging.Handler):
    """Collects the bridge warnings of the package logger."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        if "valve bridge" in record.getMessage():
            self.messages.append(record.getMessage())


def _compute_logged(*args, **kwargs):
    handler = _Warnings()
    logger = logging.getLogger("cardiac_coordinates")
    logger.addHandler(handler)
    try:
        return compute(*args, **kwargs), handler.messages
    finally:
        logger.removeHandler(handler)


def _built_or_fell_back(c, messages):
    """True when the bridge was built. Otherwise the run must have fallen back properly: gmsh
    does not mesh the atlas identically on every run, and on about one 3 mm mesh in ten the
    CobivecoX start search finds no MV start vertex (9 of 10 fresh meshes cut, 2026-12-02); then
    the reason is recorded, one warning logged (rank 0), and the valve facets are the base."""
    if "bridges" in c.info:
        assert "bridge_fallback" not in c.info and not messages
        return True
    assert "LV bridge" in c.info["bridge_fallback"]["lv"]
    assert len(messages) == (1 if MPI.COMM_WORLD.rank == 0 else 0), messages
    assert c.info["base_from_valves"] is True and np.all(c.bridge.x.array == 0.0)
    return False


@pytest.fixture(scope="module")
def ukb_bridge(ukb_mean_3mm):
    """The default `compute` (bridges on: the mesh has valves), and the bridge it builds (None
    after a fallback)."""
    mesh, ffun, markers = ukb_mean_3mm
    c, messages = _compute_logged(mesh, ffun, markers)
    if not _built_or_fell_back(c, messages):
        return c, None, None, None
    V, b, br = _biv_bridge(mesh, ffun, markers)
    return c, V, b, br


def test_ukb_bridge_cut(ukb_bridge):
    """Bridges are on by default; the ring has its two cut faces, one septal and one free wall,
    and the AV collar brings every AV vertex into the bridge. Measured (10 004 vertices): the cut
    314 bridge vertices, 369 with the collar; ring 35 septal + 33 free wall + 37 collar; mean
    distance to the septal surface 8.4 against 15.2 mm; 2 parts, no island; 45 of 45 AV
    vertices in the bridge (27 by the cut alone)."""
    c, V, _, br = ukb_bridge
    assert c.options["bridges"] == ["lv"]
    if br is None:
        return  # fell back, checked in the fixture
    info = c.info["bridges"]["lv"]
    assert list(c.info)[0] == "base_from_valves" and c.info["base_from_valves"] is False
    assert info["parts"] == 2 and info["ring_septal"] > 0 and info["ring_free_wall"] > 0
    assert info["septal_distance"] < info["free_wall_distance"]
    assert info == br.info
    assert _count(V, br.vertices) == info["vertices"] > info["cut_vertices"] > 0
    assert info["outflow_rim"] == info["outflow_rim_total"] > 0
    av = _facet_mask(V, _owned_facets(V.mesh, c.ffun, [boundaries(c.markers).av]))
    assert np.all(br.vertices[av])
    assert _count(V, br.ring) == info["ring_septal"] + info["ring_free_wall"] + info["ring_collar"]


def test_ukb_bridge_z(ukb_bridge):
    """z in [1, 1.25] on the bridge, z <= 1 off it, and the ring values exact."""
    c, V, _, br = ukb_bridge
    if br is None:
        return
    z = c.z.x.array
    on = c.bridge.x.array == 1.0
    assert np.array_equal(on, br.vertices)
    assert set(np.unique(c.bridge.x.array)) <= {0.0, 1.0}
    # z in the bridge is clipped to [1, 1.25]: 0 to 3.7e-3 on 8 fresh gmsh meshes at 3 mm
    # (discrete maximum principle); a broken ring would need far more
    assert _range(V.mesh.comm, z[on]) == (RING_FREE_WALL, RING_SEPTUM)
    assert c.info["bridges"]["lv"]["z_clipped"] < 0.02
    # z off the bridge is at most 1 + 1e-10 (the padding of the z table; 1.0000000001 measured)
    assert np.all(z[~on] <= 1.0 + 1e-9)
    assert np.all(z[br.ring_free_wall] == RING_FREE_WALL)
    assert np.all(z[br.ring_septal] == RING_SEPTUM)


def test_ukb_bridge_z_continuous_at_the_free_wall_ring(ukb_bridge):
    """z is continuous across the free-wall ring: on its vertices the bridge and the ventricle both
    give 1 (the ventricle's base), and no edge from it jumps by more than 0.05 (measured 0.032 on
    the ventricle side, 0.018 on the bridge side; an edge of z at the base is 0.01 to 0.025). The
    septal ring is a step by design (1.25 against the ventricle's 1: edges jump 0.26 to 0.28)."""
    c, V, _, br = ukb_bridge
    if br is None:
        return
    z = c.z.x.array
    assert _ring_edge_jump(V, z, br, br.ring_free_wall) <= 0.05
    assert _ring_edge_jump(V, z, br, br.ring_septal) > 0.2


def test_ukb_bridge_phi_rho_nu(ukb_bridge):
    """φ = -π on the bridge's MV vertices and +π on every AV vertex, within [-π, π] on the bridge
    and not clipped by more than 0.05 (0 here; 0.017 on CHD3667101, so a broken rim cannot hide
    behind the clipping); ρ is the LV ρ continued (in [0, 1] up to the mesh's undershoot); ν = -1
    on the bridge."""
    c, V, _, br = ukb_bridge
    if br is None:
        return
    phi, rho, nu = c.phi.x.array, c.rho.x.array, c.nu.x.array
    on = br.vertices
    mv = br.inflow_rim & ~br.outflow_rim
    av = br.outflow_rim & ~br.inflow_rim
    assert _count(V, mv) > 0 and _count(V, av) > 0
    assert np.all(phi[mv] == PHI_INFLOW) and np.all(phi[av] == PHI_OUTFLOW)
    assert np.all(np.abs(phi[on]) <= np.pi + 1e-12)
    assert c.info["bridges"]["lv"]["phi_clipped"] < 0.05
    assert np.allclose(c.phi_sin.x.array, np.sin(phi))
    assert np.allclose(c.phi_cos.x.array, np.cos(phi))
    lo, hi = _range(V.mesh.comm, rho[on])
    assert lo >= -0.1 and 0.99 < hi <= 1.0 + 1e-6
    assert np.all(nu[on] == -1.0)


def test_ukb_without_bridges(ukb_mean_3mm):
    """``bridges=()`` is ``@uvc``'s base: every valve facet, no bridge field."""
    mesh, ffun, markers = ukb_mean_3mm
    c = compute(mesh, ffun, markers, bridges=())
    assert c.bridge is None and "bridge" not in c.fields()
    assert c.info["base_from_valves"] is True and "bridges" not in c.info
    assert c.z.x.array.max() <= 1.0 + 1e-9


def _check_fallback(c, messages, mesh, ffun, markers):
    assert len(messages) == (1 if MPI.COMM_WORLD.rank == 0 else 0), messages
    assert "bridges" not in c.info and c.info["base_from_valves"] is True
    assert np.all(c.bridge.x.array == 0.0)
    ref = compute(mesh, ffun, markers, bridges=())
    assert np.allclose(c.z.x.array, ref.z.x.array, atol=1e-8)
    assert np.allclose(c.phi.x.array, ref.phi.x.array, atol=1e-6)
    return c.info["bridge_fallback"]["lv"]


def test_ukb_failed_path_falls_back(ukb_mean_3mm, monkeypatch):
    """[RF 4] A cut whose path step fails warns once (rank 0), records why, and keeps the valve
    facets as the base: the result is the one without bridges, with a bridge field of zeros."""
    mesh, ffun, markers = ukb_mean_3mm

    def no_path(*args, **kwargs):
        raise cut.BridgePathError("forced: no path")

    monkeypatch.setattr(cut, "shortest_path", no_path)
    c, messages = _compute_logged(mesh, ffun, markers)
    reason = _check_fallback(c, messages, mesh, ffun, markers)
    # the forced path failure, unless the start search fails before it on this gmsh mesh
    assert ("LV bridge path MV(-70) -> AV(+70)" in reason and "forced: no path" in reason) or (
        "LV bridge, start points on the MV" in reason
    ), reason


def test_ukb_band_that_does_not_cut_falls_back(ukb_mean_3mm, monkeypatch):
    """`cut_off`'s ValueError (the band does not cut the mesh) is a failed cut in `split_bridge`
    (a `BridgePathError`), so `compute` falls back instead of crashing."""
    mesh, ffun, markers = ukb_mean_3mm

    def no_cut(*args, **kwargs):
        raise ValueError("the band does not cut the mesh into two or more parts")

    monkeypatch.setattr(cut, "cut_off", no_cut)
    c, messages = _compute_logged(mesh, ffun, markers)
    reason = _check_fallback(c, messages, mesh, ffun, markers)
    assert ("LV bridge cut" in reason and "does not cut" in reason) or (
        "LV bridge, start points on the MV" in reason
    ), reason


def test_ukb_bridge_rank_independent(ukb_mean_3mm_geo):
    """On 1, 2 and 3 ranks: the same bridge vertices, ring parts and bridge counts and distances
    (bit for bit), z and φ up to the Krylov tolerance (measured against serial, all vertices: z
    3.5e-10 and 4.0e-10, φ 7.9e-10 and 1.0e-9 on 2 and 3 ranks; the clipping sizes in the info
    differ by solver noise, 3e-12 measured)."""
    from cardiac_geometries.geometry import Geometry
    from scipy.spatial import cKDTree

    geo, folder = ukb_mean_3mm_geo
    markers = {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}
    comm = MPI.COMM_WORLD
    c, messages = _compute_logged(geo.mesh, geo.ffun, markers)
    geo1 = Geometry.from_folder(MPI.COMM_SELF, folder)
    c1 = compute(geo1.mesh, geo1.ffun, markers)
    # the counts and distances bit for bit; the clipping sizes are solver values (Krylov noise)
    noisy = ("z_clipped", "phi_clipped")
    ours_info = (c.info.get("bridges") or {}).get("lv", {})
    ref_info = (c1.info.get("bridges") or {}).get("lv", {})
    assert {k: v for k, v in ours_info.items() if k not in noisy} == {
        k: v for k, v in ref_info.items() if k not in noisy
    }
    for k in noisy:
        assert abs(ours_info.get(k, 0.0) - ref_info.get(k, 0.0)) < 1e-7, k
    assert c.info.get("bridge_fallback") == c1.info.get("bridge_fallback")
    if not _built_or_fell_back(c, messages):
        return
    V, _, br = _biv_bridge(geo.mesh, geo.ffun, markers)
    n = V.dofmap.index_map.size_local
    x = gather(comm, dof_coordinates(V)[:n])
    V1, _, br1 = _biv_bridge(geo1.mesh, geo1.ffun, markers)

    def fields(c, br):
        return {
            "bridge": c.bridge.x.array,
            "ring": br.ring.astype(float),
            "septal": br.ring_septal.astype(float),
            "free_wall": br.ring_free_wall.astype(float),
            "z": c.z.x.array,
            "phi": c.phi.x.array,
        }

    ours = {k: gather(comm, v[:n]) for k, v in fields(c, br).items()}
    ref = fields(c1, br1)
    d, idx = cKDTree(dof_coordinates(V1)).query(x)
    assert d.max() == 0.0
    for k in ("bridge", "ring", "septal", "free_wall"):
        assert np.array_equal(ours[k], ref[k][idx]), k
    assert np.abs(ours["z"] - ref["z"][idx]).max() < 1e-8
    assert np.abs(ours["phi"] - ref["phi"][idx]).max() < 1e-7


# --- UKB mean shape, LV only -----------------------------------------------------------------


def test_lv_only_cut(ukb_lv_3mm):
    """The LV cut alone (MV and AV, no RV) on the UKB LV-only mesh: the paths avoid the
    epicardium and the surfaces facing the RV (RV_SEPTUM, SEPTAL_BRIDGE), which also split the
    ring. Measured before the collar: 317 bridge vertices, ring 37 septal + 38 free wall (mean
    distance 5.8 against 12.4 mm), 61 of the 156 MV and 28 of the 44 AV vertices; with the
    collar every AV vertex."""
    mesh, ffun, markers = ukb_lv_3mm
    assert "RV_ENDO" not in markers and "TV" not in markers and "PV" not in markers
    m = {k: v[0] for k, v in markers.items()}
    b = Boundaries(lv_endo=m["LV_ENDO"], rv_endo=None, epi=m["EPI"], mv=m["MV"], av=m["AV"])  # type: ignore[arg-type]
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    facing_rv = [m["RV_SEPTUM"], m["SEPTAL_BRIDGE"]]
    outer = [m["EPI"], *facing_rv]
    axis = lv_long_axis(V, ffun, b)

    one = cut.split_bridge(V, ffun, b, "lv", axis, outer=outer)
    assert V.mesh.comm.allreduce(int(np.count_nonzero(one.cells))) > 0
    assert set(one.valve_centres) == {"mv", "av"} and set(one.planes) == {"lv_1", "lv_2"}

    septal = _facet_mask(V, _owned_facets(mesh, ffun, facing_rv))
    br = lv_bridge(V, ffun, b, axis, septal, outer=outer)
    assert np.all(br.cells[one.cells])  # the cut, grown by the collar
    assert br.info["parts"] == 2 and br.info["ring_septal"] > 0 and br.info["ring_free_wall"] > 0
    assert br.info["septal_distance"] < br.info["free_wall_distance"]
    assert br.info["outflow_rim"] == br.info["outflow_rim_total"]
    on = br.vertices
    z, phi = br.z, br.phi
    assert not np.any(np.isnan(z[on])) and np.all(np.isnan(z[~on]))
    assert _range(V.mesh.comm, z[on]) == (RING_FREE_WALL, RING_SEPTUM)
    assert np.all(z[br.ring_free_wall] == RING_FREE_WALL)
    assert np.all(z[br.ring_septal] == RING_SEPTUM)
    assert np.all(phi[br.inflow_rim & ~br.outflow_rim] == PHI_INFLOW)
    assert np.all(phi[br.outflow_rim & ~br.inflow_rim] == PHI_OUTFLOW)


# --- a CobivecoX patient (slow) --------------------------------------------------------------


@pytest.mark.slow
def test_cobivecox_patient_bridge(reference_zip, tmp_path_factory):
    """`compute` on CHD3667101 (the patient with the largest φ clipping) pins the ten-patient
    claims: the bridge is built by default, z spans [1, 1.25] with the ring values exact and
    z <= 1 off it, φ = -π / +π on the MV / AV rim with every AV vertex in the bridge, the φ
    clipping is small (0.017 measured), and ρ reaches 1 on the bridge (its outer wall is BASE)."""
    import os

    from cardiac_coordinates import datasets, inputs

    comm = MPI.COMM_WORLD
    case = "CHD3667101"
    root = comm.bcast(str(tmp_path_factory.mktemp("br_uvc")) if comm.rank == 0 else None, root=0)
    if comm.rank == 0:
        datasets.extract_case(reference_zip, case, root)
    comm.barrier()
    mesh, ffun, markers = inputs.from_cobiveco_folder(os.path.join(root, case), comm, case=case)
    c = compute(mesh, ffun, markers)
    info = c.info["bridges"]["lv"]
    assert info["parts"] == 2 and info["outflow_rim"] == info["outflow_rim_total"]
    assert info["phi_clipped"] < 0.05
    V, _, br = _biv_bridge(mesh, ffun, markers)
    z, phi, rho = c.z.x.array, c.phi.x.array, c.rho.x.array
    on = br.vertices
    assert np.array_equal(c.bridge.x.array == 1.0, on)
    assert _range(comm, z[on]) == (RING_FREE_WALL, RING_SEPTUM)
    assert np.all(z[~on] <= 1.0 + 1e-9)
    assert np.all(z[br.ring_free_wall] == RING_FREE_WALL)
    assert np.all(z[br.ring_septal] == RING_SEPTUM)
    assert np.all(phi[br.inflow_rim & ~br.outflow_rim] == PHI_INFLOW)
    assert np.all(phi[br.outflow_rim & ~br.inflow_rim] == PHI_OUTFLOW)
    assert _range(comm, rho[on])[1] > 0.99


def test_bridge_parts_need_ring_and_rim(biv_flat):
    """A connected part of the bridge without a ring vertex (no z boundary value) or without a
    valve vertex (no φ boundary value) is a failed cut, on every rank alike."""
    from cardiac_coordinates.uvc.bridges import _cell_vertices, _check_components

    mesh, _, _ = biv_flat
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    # the cell(s) with the lowest canonical vertex: a one-cell "bridge" on every partition
    from cardiac_coordinates.parallel import canonical_ids

    canon = canonical_ids(V)
    cells = np.any(canon[V.dofmap.list] == 0, axis=1)
    vertices = _cell_vertices(V, cells)
    ring = vertices & _cell_vertices(V, ~cells)
    none = np.zeros_like(vertices)
    _check_components(V, vertices, cells, ring, vertices)  # both present: passes
    with pytest.raises(cut.BridgePathError, match="MV or AV"):
        _check_components(V, vertices, cells, ring, none)
    with pytest.raises(cut.BridgePathError, match="cut surface"):
        _check_components(V, vertices, cells, none, vertices)
