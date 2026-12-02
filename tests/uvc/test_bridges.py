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


# --- UKB mean shape, BiV with valves ---------------------------------------------------------


def _skip_if_no_cut(c):
    """gmsh does not mesh the atlas identically on every run, and on about one 3 mm mesh in ten
    the CobivecoX start search finds no MV start vertex (9 of 10 fresh meshes cut, 2026-12-02);
    `compute` then falls back (`test_ukb_failed_cut_falls_back`), and these tests have nothing to
    check."""
    if "bridge_fallback" in c.info:
        pytest.skip(f"the LV cut failed on this gmsh mesh: {c.info['bridge_fallback']['lv']}")


@pytest.fixture(scope="module")
def ukb_bridge(ukb_mean_3mm):
    mesh, ffun, markers = ukb_mean_3mm
    c = compute(mesh, ffun, markers, bridges=("lv",))
    _skip_if_no_cut(c)
    V, b, br = _biv_bridge(mesh, ffun, markers)
    return c, V, b, br


def test_ukb_bridge_cut(ukb_bridge):
    """The cut succeeds and the ring has its two cut faces, one septal and one free wall.
    Measured (9 834 to 10 004 vertices): 314 bridge vertices, ring 38 septal + 36 free wall, mean
    distance to the septal surface 8.4 against 15.2 mm, no island."""
    c, V, _, br = ukb_bridge
    info = c.info["bridges"]["lv"]
    assert "bridge_fallback" not in c.info
    assert c.info["base_from_valves"] is False
    assert info["parts"] >= 2 and info["ring_septal"] > 0 and info["ring_free_wall"] > 0
    assert info["septal_distance"] < info["free_wall_distance"]
    assert info == br.info
    assert _count(V, br.vertices) == info["vertices"] > 0


def test_ukb_bridge_z(ukb_bridge):
    """z in [1, 1.25] on the bridge, z <= 1 off it, and the ring values exact."""
    c, V, _, br = ukb_bridge
    z = c.z.x.array
    on = c.bridge.x.array == 1.0
    assert np.array_equal(on, br.vertices)
    assert set(np.unique(c.bridge.x.array)) <= {0.0, 1.0}
    # z in the bridge is clipped to [1, 1.25] (undershoot before clipping up to 5e-5 measured)
    assert _range(V.mesh.comm, z[on]) == (RING_FREE_WALL, RING_SEPTUM)
    assert c.info["bridges"]["lv"]["z_clipped"] < 1e-3
    # z off the bridge is at most 1 + 1e-10 (the padding of the z table; 1.0000000001 measured)
    assert np.all(z[~on] <= 1.0 + 1e-9)
    fw = br.ring & ~br.ring_septal
    assert np.all(z[fw] == RING_FREE_WALL) and np.all(z[br.ring_septal] == RING_SEPTUM)


def test_ukb_bridge_z_continuous_at_the_free_wall_ring(ukb_bridge):
    """z is continuous across the free-wall ring: on its vertices the bridge and the ventricle both
    give 1 (the ventricle's base), and no edge from it jumps by more than 0.05 (measured 0.037 on
    the ventricle side, 0.018 on the bridge side; an edge of z at the base is 0.01 to 0.025). The
    septal ring is a step by design (1.25 against the ventricle's 1: edges jump 0.26 to 0.28)."""
    c, V, _, br = ukb_bridge
    z = c.z.x.array
    fw = br.ring & ~br.ring_septal
    assert _ring_edge_jump(V, z, br, fw) <= 0.05
    assert _ring_edge_jump(V, z, br, br.ring_septal) > 0.2


def test_ukb_bridge_phi_rho_nu(ukb_bridge):
    """φ = -π on the bridge's MV vertices and +π on its AV vertices, within [-π, π] on the bridge;
    ρ is the LV ρ continued (in [0, 1] up to the mesh's undershoot); ν = -1 on the bridge."""
    c, V, _, br = ukb_bridge
    phi, rho, nu = c.phi.x.array, c.rho.x.array, c.nu.x.array
    on = br.vertices
    mv = br.inflow_rim & ~br.outflow_rim
    av = br.outflow_rim & ~br.inflow_rim
    assert _count(V, mv) > 0 and _count(V, av) > 0
    assert np.all(phi[mv] == PHI_INFLOW) and np.all(phi[av] == PHI_OUTFLOW)
    assert np.all(np.abs(phi[on]) <= np.pi + 1e-12)
    assert np.allclose(c.phi_sin.x.array, np.sin(phi)) and np.allclose(
        c.phi_cos.x.array, np.cos(phi)
    )
    lo, hi = _range(V.mesh.comm, rho[on])
    assert lo >= -0.1 and hi <= 1.0 + 1e-6
    assert np.all(nu[on] == -1.0)


def test_ukb_without_bridges_unchanged(ukb_mean_3mm):
    """The default stays ``@uvc``'s: every valve facet is the base and there is no bridge field."""
    mesh, ffun, markers = ukb_mean_3mm
    c = compute(mesh, ffun, markers)
    assert c.bridge is None and "bridge" not in c.fields()
    assert c.info["base_from_valves"] is True and "bridges" not in c.info
    assert c.z.x.array.max() <= 1.0 + 1e-9


def test_ukb_failed_cut_falls_back(ukb_mean_3mm, monkeypatch, caplog):
    """[RF 4] A cut that fails warns once (rank 0), records why, and keeps the valve facets as
    the base: the result is the one without bridges, with a bridge field of zeros."""
    mesh, ffun, markers = ukb_mean_3mm

    def no_path(*args, **kwargs):
        raise cut.BridgePathError("forced: no path")

    monkeypatch.setattr(cut, "shortest_path", no_path)
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        c = compute(mesh, ffun, markers, bridges=("lv",))
    msgs = [r.getMessage() for r in caplog.records if "valve bridge" in r.getMessage()]
    assert len(msgs) == (1 if MPI.COMM_WORLD.rank == 0 else 0), msgs
    reason = c.info["bridge_fallback"]["lv"]
    # the forced path failure, unless the start search fails before it on this gmsh mesh
    # (`_skip_if_no_cut`): the same fallback either way
    assert ("LV bridge path MV(-70) -> AV(+70)" in reason and "forced: no path" in reason) or (
        "LV bridge, start points on the MV" in reason
    ), reason
    assert "bridges" not in c.info and c.info["base_from_valves"] is True
    assert np.all(c.bridge.x.array == 0.0)
    ref = compute(mesh, ffun, markers)
    assert np.allclose(c.z.x.array, ref.z.x.array, atol=1e-8)
    assert np.allclose(c.phi.x.array, ref.phi.x.array, atol=1e-6)


def test_ukb_bridge_rank_independent(ukb_mean_3mm_geo):
    """On 1, 2 and 3 ranks: the same bridge vertices, ring parts and bridge info (bit for bit),
    z and φ up to the Krylov tolerance (measured against serial, all vertices: z 5.3e-10 and
    6.2e-10, φ 9.2e-10 and 1.0e-9 on 2 and 3 ranks)."""
    from cardiac_geometries.geometry import Geometry
    from scipy.spatial import cKDTree

    geo, folder = ukb_mean_3mm_geo
    markers = {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}
    comm = MPI.COMM_WORLD
    c = compute(geo.mesh, geo.ffun, markers, bridges=("lv",))
    _skip_if_no_cut(c)  # the same on every rank
    V, _, br = _biv_bridge(geo.mesh, geo.ffun, markers)
    n = V.dofmap.index_map.size_local
    x = gather(comm, dof_coordinates(V)[:n])
    values = {
        "bridge": c.bridge.x.array,
        "ring": br.ring.astype(float),
        "septal": br.ring_septal.astype(float),
        "z": c.z.x.array,
        "phi": c.phi.x.array,
    }
    ours = {k: gather(comm, v[:n]) for k, v in values.items()}

    geo1 = Geometry.from_folder(MPI.COMM_SELF, folder)
    c1 = compute(geo1.mesh, geo1.ffun, markers, bridges=("lv",))
    V1, _, br1 = _biv_bridge(geo1.mesh, geo1.ffun, markers)
    ref = {
        "bridge": c1.bridge.x.array,
        "ring": br1.ring.astype(float),
        "septal": br1.ring_septal.astype(float),
        "z": c1.z.x.array,
        "phi": c1.phi.x.array,
    }
    assert c.info["bridges"] == c1.info["bridges"]
    d, idx = cKDTree(dof_coordinates(V1)).query(x)
    assert d.max() == 0.0
    for k in ("bridge", "ring", "septal"):
        assert np.array_equal(ours[k], ref[k][idx]), k
    assert np.abs(ours["z"] - ref["z"][idx]).max() < 1e-8
    assert np.abs(ours["phi"] - ref["phi"][idx]).max() < 1e-7


# --- UKB mean shape, LV only -----------------------------------------------------------------


def test_lv_only_cut(ukb_lv_3mm):
    """The LV cut alone (MV and AV, no RV) on the UKB LV-only mesh: the paths avoid the
    epicardium and the surfaces facing the RV (RV_SEPTUM, SEPTAL_BRIDGE), which also split the
    ring. Measured: 317 bridge vertices, ring 37 septal + 38 free wall (mean distance 5.8 against
    12.4 mm), 61 of the 156 MV and 28 of the 44 AV vertices in the bridge."""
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
    assert np.array_equal(br.cells, one.cells)
    assert br.info["parts"] >= 2 and br.info["ring_septal"] > 0 and br.info["ring_free_wall"] > 0
    assert br.info["septal_distance"] < br.info["free_wall_distance"]
    on = br.vertices
    z, phi = br.z, br.phi
    assert not np.any(np.isnan(z[on])) and np.all(np.isnan(z[~on]))
    assert _range(V.mesh.comm, z[on]) == (RING_FREE_WALL, RING_SEPTUM)
    assert np.all(z[br.ring & ~br.ring_septal] == RING_FREE_WALL)
    assert np.all(z[br.ring_septal] == RING_SEPTUM)
    assert np.all(phi[br.inflow_rim & ~br.outflow_rim] == PHI_INFLOW)
    assert np.all(phi[br.outflow_rim & ~br.inflow_rim] == PHI_OUTFLOW)
