"""The valve bridges of UVC (Bayer 2018 §2.9.2): `uvc.bridges` and ``compute(bridges=...)``.

No reference implementation exists (``@uvc`` has no bridges): the tests check the values the
paper states (z in [1, 1.25] and z > 1 only in the bridges, z = 1.0 / 1.25 on the free-wall /
septal ring, φ = -π / +π on the mitral or tricuspid / aortic or pulmonary rim), continuity of z
across the free-wall ring, the fallback per bridge when a cut fails, and rank independence, for
the LV bridge (MV-AV, ``UVC.bridge`` = 1) and the RV bridge (TV-PV, ``UVC.bridge`` = 2).
Measured values are in the comments.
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
    biv_bridge,
    biv_cut_inputs,
    lv_bridge,
    lv_long_axis,
)
from cardiac_coordinates.uvc.inputs import boundaries
from cardiac_coordinates.uvc.septum import rv_septum
from cardiac_coordinates.uvc.split import _facet_mask, _owned_facets, split

pytestmark = pytest.mark.mpi

#: per bridge: its ``UVC.bridge`` value, ν, and its inflow and outflow valve
BRIDGE = {"lv": (1.0, -1.0, "mv", "av"), "rv": (2.0, 1.0, "tv", "pv")}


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


def _biv_bridges(mesh, ffun, markers, which=("lv", "rv")):
    """The bridges as `compute` makes them (the same deterministic steps), None for a failed cut."""
    b = boundaries(markers)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    septum = rv_septum(mesh, ffun, b, "laplace", 0.005, None, {})
    s = split(V, ffun, b, septum)
    out = {}
    for v in which:
        try:
            out[v] = biv_bridge(V, ffun, b, s, septum, v)
        except cut.BridgePathError:
            out[v] = None
    return V, b, out


def _valve(V, c, key):
    return _facet_mask(V, _owned_facets(V.mesh, c.ffun, [getattr(boundaries(c.markers), key)]))


def _ring_edge_jump(V, z, br, part):
    """Max |z(w) - z(v)| and max |z(w) - z(v)| / |w - v| over the edges from a vertex v of the ring
    ``part`` to a vertex w off the ring (bridge or ventricle side), over all ranks."""
    cd = V.dofmap.list
    x = dof_coordinates(V)
    on_part = part[cd]
    off_ring = ~br.ring[cd]
    jump = slope = 0.0
    for i in range(cd.shape[1]):
        for j in range(cd.shape[1]):
            m = on_part[:, i] & off_ring[:, j]
            if np.any(m):
                v, w = cd[m, i], cd[m, j]
                dz = np.abs(z[w] - z[v])
                jump = max(jump, float(dz.max()))
                slope = max(slope, float((dz / np.linalg.norm(x[w] - x[v], axis=1)).max()))
    return V.mesh.comm.allreduce(jump, op=MPI.MAX), V.mesh.comm.allreduce(slope, op=MPI.MAX)


# --- arguments -----------------------------------------------------------------------------------


def test_bridges_argument_checked_before_solving(biv_flat):
    mesh, ffun, markers = biv_flat
    with pytest.raises(ValueError, match="unknown bridges"):
        compute(mesh, ffun, markers, bridges=("la",))
    with pytest.raises(ValueError, match="needs the MV and AV"):
        compute(mesh, ffun, markers, bridges=("lv",))
    with pytest.raises(ValueError, match="needs the TV and PV"):
        compute(mesh, ffun, markers, bridges=("rv",))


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


def _built_or_fell_back(c, messages, ventricle):
    """True when the bridge of ``ventricle`` was built. Otherwise the run must have fallen back
    properly for it: gmsh does not mesh the atlas identically on every run, and on about one 3 mm
    mesh in seven the CobivecoX start search finds no MV start vertex (17 of 20 fresh meshes cut
    the LV, 2026-12-02); then the reason is recorded, one warning logged (rank 0) for this bridge,
    its valve facets are the base, and ``UVC.bridge`` has no vertex of its value."""
    value = BRIDGE[ventricle][0]
    mine = [m for m in messages if f"{ventricle.upper()} valve bridge" in m]
    if ventricle in c.info.get("bridges", {}):
        assert ventricle not in c.info.get("bridge_fallback", {}) and not mine
        return True
    assert f"{ventricle.upper()} bridge" in c.info["bridge_fallback"][ventricle]
    assert len(mine) == (1 if MPI.COMM_WORLD.rank == 0 else 0), messages
    assert not np.any(c.bridge.x.array == value)
    if "bridges" not in c.info:
        assert c.info["base_from_valves"] is True
    return False


def test_ukb_cut_inputs_ignore_the_rv_septum_marker(ukb_mean_3mm):
    """The cut inputs (Cobiveco's tv and the septal volume of its ridge Laplace) are the same
    with the septum tagged RV_SEPTUM as with a single RV_ENDO tag (`inputs.cobiveco_tags`)."""
    mesh, ffun, markers = ukb_mean_3mm
    b = boundaries(markers)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    plain = biv_cut_inputs(V, ffun, b)
    septum = rv_septum(mesh, ffun, b, "laplace", 0.005, None, {})
    tag = int(ffun.values.max()) + 1
    values = ffun.values.copy()
    values[np.isin(ffun.indices, septum)] = tag
    tags = dolfinx.mesh.meshtags(mesh, ffun.dim, ffun.indices, values)
    b2 = boundaries({**markers, "RV_SEPTUM": [tag]})
    marked = biv_cut_inputs(V, tags, b2)
    assert np.array_equal(marked.septal_volume, plain.septal_volume)
    assert np.abs(marked.tv - plain.tv).max(initial=0.0) < 1e-12


@pytest.fixture(scope="module")
def ukb_bridges(ukb_mean_3mm):
    """The default `compute` (bridges on: the mesh has the four valves), and the bridges it builds
    (None for one that fell back)."""
    mesh, ffun, markers = ukb_mean_3mm
    c, messages = _compute_logged(mesh, ffun, markers)
    built = {v: _built_or_fell_back(c, messages, v) for v in BRIDGE}
    V, b, brs = _biv_bridges(mesh, ffun, markers, [v for v in BRIDGE if built[v]])
    for v in BRIDGE:
        brs.setdefault(v, None)
        assert (brs[v] is not None) == built[v]
    return c, V, b, brs


def test_ukb_both_bridges_by_default(ukb_bridges):
    """Both bridges are on by default on a mesh with the four valves. They share no cell, but may
    touch: the LV bridge's AV collar reaches the RV cut on the epicardium between the aortic and
    the pulmonary root (0 to 4 shared vertices on 11 UKB meshes at 3 mm, 2 on this one). A shared
    vertex is on both rings and takes the RV bridge's values, so ``UVC.bridge`` is 2 on the RV
    bridge, 1 on the rest of the LV bridge and 0 elsewhere; but a shared vertex on a valve rim
    keeps its own bridge's φ (-π or +π; author's ruling 2026-12-02)."""
    c, V, _, brs = ukb_bridges
    assert c.options["bridges"] == ["lv", "rv"]
    assert set(np.unique(c.bridge.x.array)) <= {0.0, 1.0, 2.0}
    for v in BRIDGE:
        if brs[v] is None:
            pytest.skip(f"{v} bridge fell back on this gmsh mesh")
    lv, rv = brs["lv"], brs["rv"]
    assert not np.any(lv.cells & rv.cells)
    shared = lv.vertices & rv.vertices
    assert c.info["bridges_shared_vertices"] == _count(V, shared)
    assert np.all(lv.ring[shared] & rv.ring[shared])
    assert np.array_equal(c.bridge.x.array == 2.0, rv.vertices)
    assert np.array_equal(c.bridge.x.array == 1.0, lv.vertices & ~shared)
    assert np.all(c.z.x.array[shared] == rv.z[shared])
    lv_rim = (lv.inflow_rim | lv.outflow_rim) & ~(rv.inflow_rim | rv.outflow_rim)
    assert np.all(c.phi.x.array[shared & ~lv_rim] == rv.phi[shared & ~lv_rim])
    assert np.all(c.phi.x.array[shared & lv_rim] == lv.phi[shared & lv_rim])
    assert np.all(c.phi.x.array[lv.outflow_rim & ~lv.inflow_rim] == PHI_OUTFLOW)
    assert np.all(c.phi.x.array[rv.outflow_rim & ~rv.inflow_rim] == PHI_OUTFLOW)


@pytest.mark.parametrize("ventricle", ["lv", "rv"])
def test_ukb_bridge_cut(ukb_bridges, ventricle):
    """The ring has its two cut faces, one septal and one free wall, and the outflow collar brings
    every AV / PV vertex into the bridge. Measured (10 004 vertices), LV: the cut 314 bridge
    vertices, 369 with the collar; ring 35 septal + 33 free wall + 37 collar; mean distance to
    the septal surface 8.4 against 15.2 mm; 2 parts, no island; 45 of 45 AV vertices in the bridge
    (27 by the cut alone). RV: see `docs/uvc.md`."""
    c, V, _, brs = ukb_bridges
    br = brs[ventricle]
    if br is None:  # the fallback was recorded and checked in the fixture
        pytest.skip(f"{ventricle} bridge fell back on this gmsh mesh")
    _, _, inflow, outflow = BRIDGE[ventricle]
    info = c.info["bridges"][ventricle]
    assert list(c.info)[0] == "base_from_valves" and c.info["base_from_valves"] is False
    assert info["parts"] == 2 and info["ring_septal"] > 0 and info["ring_free_wall"] > 0
    assert info["septal_distance"] < info["free_wall_distance"]
    assert info == br.info
    assert br.ventricle == ventricle
    assert _count(V, br.vertices) == info["vertices"] > info["cut_vertices"] > 0
    assert info["outflow_rim"] == info["outflow_rim_total"] > 0
    assert np.all(br.vertices[_valve(V, c, outflow)])
    assert np.all(br.inflow_rim == (_valve(V, c, inflow) & br.vertices))
    assert _count(V, br.ring) == info["ring_septal"] + info["ring_free_wall"] + info["ring_collar"]


@pytest.mark.parametrize("ventricle", ["lv", "rv"])
def test_ukb_bridge_z(ukb_bridges, ventricle):
    """z in [1, 1.25] on the bridge, z <= 1 off the bridges, and the ring values exact."""
    c, V, _, brs = ukb_bridges
    br = brs[ventricle]
    if br is None:  # the fallback was recorded and checked in the fixture
        pytest.skip(f"{ventricle} bridge fell back on this gmsh mesh")
    z = c.z.x.array
    on = br.vertices
    assert np.all(c.bridge.x.array[on] > 0.0)
    # z in the bridge is clipped to [1, 1.25]: LV 0 to 3.7e-3 on 8 fresh gmsh meshes at 3 mm
    # (discrete maximum principle); a broken ring would need far more
    assert _range(V.mesh.comm, z[on]) == (RING_FREE_WALL, RING_SEPTUM)
    assert c.info["bridges"][ventricle]["z_clipped"] < 0.02
    # z off the bridges is at most 1 + 1e-10 (the padding of the z table; 1.0000000001 measured)
    assert np.all(z[c.bridge.x.array == 0.0] <= 1.0 + 1e-9)
    # the ring values, where the bridge's own values stand (not on a vertex shared with the RV)
    mine = c.bridge.x.array == BRIDGE[ventricle][0]
    assert np.all(z[br.ring_free_wall & mine] == RING_FREE_WALL)
    assert np.all(z[br.ring_septal & mine] == RING_SEPTUM)


def test_ukb_ventricle_base(ukb_bridges):
    """The ventricles' base is the rings and the inflow rims outside the bridges: z = 1 on every
    MV / TV vertex that is not inside a bridge (and on the rings); every AV / PV vertex is in its
    bridge."""
    c, V, _, brs = ukb_bridges
    z = c.z.x.array
    for v, br in brs.items():
        if br is None:
            continue
        _, _, inflow, outflow = BRIDGE[v]
        rim = _valve(V, c, inflow) & ~br.vertices
        assert _count(V, rim) > 0
        assert np.all(np.abs(z[rim] - 1.0) <= 1e-9)
        assert np.all(br.vertices[_valve(V, c, outflow)])


#: bound on the slope of z [1/mm] along the edges leaving the free-wall ring: twice the largest
#: measured on 10 fresh UKB meshes at 3 mm (LV 0.0073 to 0.0129, RV 0.0106 to 0.0150). A bound on
#: the jump itself depends on the longest edge gmsh happens to make (0.0505 on a 7 mm edge).
RING_SLOPE = 0.03


@pytest.mark.parametrize("ventricle", ["lv", "rv"])
def test_ukb_bridge_z_continuous_at_the_free_wall_ring(ukb_bridges, ventricle):
    """z is continuous across the free-wall ring: on its vertices the bridge and the ventricle both
    give exactly 1 (the ventricle's base), and off it z changes at most by `RING_SLOPE` per mm. The
    septal ring is a step by design (1.25 against the ventricle's 1), steeper than that bound."""
    c, V, _, brs = ukb_bridges
    br = brs[ventricle]
    if br is None:  # the fallback was recorded and checked in the fixture
        pytest.skip(f"{ventricle} bridge fell back on this gmsh mesh")
    z = c.z.x.array
    assert np.all(z[br.ring_free_wall] == 1.0)
    assert _ring_edge_jump(V, z, br, br.ring_free_wall)[1] <= RING_SLOPE
    jump, slope = _ring_edge_jump(V, z, br, br.ring_septal)
    assert jump > 0.2 and slope > RING_SLOPE


@pytest.mark.parametrize("ventricle", ["lv", "rv"])
def test_ukb_bridge_phi_rho_nu(ukb_bridges, ventricle):
    """φ = -π on the bridge's MV / TV vertices and +π on every AV / PV vertex, within [-π, π] on
    the bridge and not clipped by more than 0.05 (LV 0 here, 0.017 on CHD3667101, so a broken rim
    cannot hide behind the clipping); ρ in [0, 1] reaching 1 (the bridge's own ρ solve); ν = -1
    on the LV bridge, +1 on the RV bridge."""
    c, V, _, brs = ukb_bridges
    br = brs[ventricle]
    if br is None:  # the fallback was recorded and checked in the fixture
        pytest.skip(f"{ventricle} bridge fell back on this gmsh mesh")
    phi, rho, nu = c.phi.x.array, c.rho.x.array, c.nu.x.array
    on = br.vertices
    inflow = br.inflow_rim & ~br.outflow_rim
    outflow = br.outflow_rim & ~br.inflow_rim
    assert _count(V, inflow) > 0 and _count(V, outflow) > 0
    assert np.all(phi[inflow] == PHI_INFLOW) and np.all(phi[outflow] == PHI_OUTFLOW)
    assert np.all(np.abs(phi[on]) <= np.pi + 1e-12)
    assert c.info["bridges"][ventricle]["phi_clipped"] < 0.05
    assert np.allclose(c.phi_sin.x.array, np.sin(phi))
    assert np.allclose(c.phi_cos.x.array, np.cos(phi))
    lo, hi = _range(V.mesh.comm, rho[on])
    assert lo >= 0.0 and 0.99 < hi <= 1.0
    mine = c.bridge.x.array == BRIDGE[ventricle][0]  # shared vertices take the RV's ν
    assert _count(V, on & ~mine) == c.info.get("bridges_shared_vertices", 0) * (ventricle == "lv")
    assert np.all(nu[on & mine] == BRIDGE[ventricle][1])


def test_ukb_without_bridges(ukb_mean_3mm):
    """``bridges=()`` is ``@uvc``'s base: every valve facet, no bridge field."""
    mesh, ffun, markers = ukb_mean_3mm
    c = compute(mesh, ffun, markers, bridges=())
    assert c.bridge is None and "bridge" not in c.fields()
    assert c.info["base_from_valves"] is True and "bridges" not in c.info
    assert c.z.x.array.max() <= 1.0 + 1e-9


def _check_fallback(c, messages, mesh, ffun, markers):
    """Both cuts failed: one warning per bridge (rank 0), the result of ``bridges=()``."""
    assert len(messages) == (2 if MPI.COMM_WORLD.rank == 0 else 0), messages
    assert "bridges" not in c.info and c.info["base_from_valves"] is True
    assert np.all(c.bridge.x.array == 0.0)
    ref = compute(mesh, ffun, markers, bridges=())
    assert np.allclose(c.z.x.array, ref.z.x.array, atol=1e-8)
    assert np.allclose(c.phi.x.array, ref.phi.x.array, atol=1e-6)
    return c.info["bridge_fallback"]


def test_ukb_shared_rim_vertex_keeps_its_phi(ukb_mean_3mm, monkeypatch):
    """A vertex shared by both bridges takes the RV bridge's values, but one on a valve rim keeps
    its own bridge's φ (author's ruling, 2026-12-02), so φ = +π stays on every AV vertex. The
    shared vertices measured are on no rim (1 on this mesh, 1 on CHD0017001), so the case is
    forced: the RV bridge is given one AV vertex of the LV bridge, with z = 1.1 and φ = 0."""
    import dataclasses
    import importlib

    compute_module = importlib.import_module("cardiac_coordinates.uvc.compute")

    mesh, ffun, markers = ukb_mean_3mm
    real = compute_module.biv_bridge
    comm = mesh.comm
    forced = {}

    def with_shared_rim(V, ffun, b, s, septum, ventricle, *args, **kwargs):
        br = real(V, ffun, b, s, septum, ventricle, *args, **kwargs)
        if ventricle == "lv":
            forced["lv"] = br
            return br
        if "lv" not in forced:  # the LV cut failed on this gmsh mesh: skipped below
            return br
        rim = forced["lv"].outflow_rim & ~forced["lv"].inflow_rim & ~br.vertices
        x = dof_coordinates(V)[:, 0]
        lowest = comm.allreduce(float(x[rim].min(initial=np.inf)), op=MPI.MIN)
        one = rim & (x == lowest)
        z, phi = br.z.copy(), br.phi.copy()
        z[one], phi[one] = 1.1, 0.0
        forced["one"] = one
        return dataclasses.replace(br, vertices=br.vertices | one, z=z, phi=phi)

    monkeypatch.setattr(compute_module, "biv_bridge", with_shared_rim)
    c, messages = _compute_logged(mesh, ffun, markers)
    for v in BRIDGE:  # a cut failed on this gmsh mesh: no shared vertex to force
        if v not in c.info.get("bridges", {}):
            assert v in c.info["bridge_fallback"]
            pytest.skip(f"{v} bridge fell back on this gmsh mesh")
    one = forced["one"]
    assert _count(c.z.function_space, one) >= 1
    assert c.info["bridges_shared_vertices"] >= 1
    assert np.all(c.bridge.x.array[one] == 2.0) and np.all(c.z.x.array[one] == 1.1)
    assert np.all(c.phi.x.array[one] == PHI_OUTFLOW)  # the LV bridge's rim value, not 0
    assert np.allclose(c.phi_sin.x.array[one], 0.0) and np.allclose(c.phi_cos.x.array[one], -1.0)


def test_ukb_failed_path_falls_back(ukb_mean_3mm, monkeypatch):
    """[RF 4] Cuts whose path step fails warn once each (rank 0), record why, and keep the valve
    facets as the base: the result is the one without bridges, with a bridge field of zeros."""
    mesh, ffun, markers = ukb_mean_3mm

    def no_path(*args, **kwargs):
        raise cut.BridgePathError("forced: no path")

    monkeypatch.setattr(cut, "shortest_path", no_path)
    c, messages = _compute_logged(mesh, ffun, markers)
    reason = _check_fallback(c, messages, mesh, ffun, markers)
    # the forced path failure, unless the start search fails before it on this gmsh mesh
    assert ("LV bridge path MV(-70) -> AV(+70)" in reason["lv"] and "forced" in reason["lv"]) or (
        "LV bridge, start points on the MV" in reason["lv"]
    ), reason
    assert ("RV bridge path TV(+75) -> PV(-70)" in reason["rv"] and "forced" in reason["rv"]) or (
        "RV bridge, start points on the" in reason["rv"]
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
    for v in ("lv", "rv"):
        assert (f"{v.upper()} bridge cut" in reason[v] and "does not cut" in reason[v]) or (
            f"{v.upper()} bridge, start points on the" in reason[v]
        ), reason


def test_ukb_failed_rv_cut_falls_back_for_the_rv_only(ukb_mean_3mm, monkeypatch):
    """A failed RV cut falls back for the RV side only: one warning (rank 0), the reason in
    ``info["bridge_fallback"]["rv"]``, the TV and PV facets in the base, no vertex with
    ``UVC.bridge`` = 2, and the LV bridge (when it cuts) and every field exactly as with
    ``bridges=("lv",)``."""
    mesh, ffun, markers = ukb_mean_3mm
    real = cut._path

    def no_rv_path(G, key, source, target):
        if key.startswith("rv"):
            raise cut._failed(G, cut.PATHS[key], cut.BridgePathError("forced: no path"))
        return real(G, key, source, target)

    monkeypatch.setattr(cut, "_path", no_rv_path)
    c, messages = _compute_logged(mesh, ffun, markers)
    assert c.options["bridges"] == ["lv", "rv"]
    reason = c.info["bridge_fallback"]["rv"]
    assert ("RV bridge path TV(+75) -> PV(-70)" in reason and "forced" in reason) or (
        "RV bridge, start points on the" in reason
    ), reason
    rv_msgs = [m for m in messages if "RV valve bridge" in m]
    assert len(rv_msgs) == (1 if MPI.COMM_WORLD.rank == 0 else 0), messages
    assert "rv" not in c.info.get("bridges", {})
    assert not np.any(c.bridge.x.array == 2.0)
    ref = compute(mesh, ffun, markers, bridges=("lv",))
    assert c.info.get("bridges") == ref.info.get("bridges")
    assert c.info["bridge_fallback"].get("lv") == ref.info.get("bridge_fallback", {}).get("lv")
    assert np.array_equal(c.bridge.x.array, ref.bridge.x.array)
    for k in ("z", "phi", "rho", "nu"):
        assert np.allclose(getattr(c, k).x.array, getattr(ref, k).x.array, atol=1e-8), k
    V = c.z.function_space
    for key in ("tv", "pv"):  # the RV valves are base (z = 1) again
        assert np.all(np.abs(c.z.x.array[_valve(V, c, key)] - 1.0) <= 1e-9), key


def test_ukb_failed_lv_cut_falls_back_for_the_lv_only(ukb_mean_3mm, monkeypatch):
    """The mirror of the test above: a failed LV cut falls back for the LV side only, and the RV
    bridge and every field are exactly those of ``bridges=("rv",)``."""
    mesh, ffun, markers = ukb_mean_3mm
    real = cut._path

    def no_lv_path(G, key, source, target):
        if key.startswith("lv"):
            raise cut._failed(G, cut.PATHS[key], cut.BridgePathError("forced: no path"))
        return real(G, key, source, target)

    monkeypatch.setattr(cut, "_path", no_lv_path)
    c, messages = _compute_logged(mesh, ffun, markers)
    reason = c.info["bridge_fallback"]["lv"]
    assert ("LV bridge path MV(-70) -> AV(+70)" in reason and "forced" in reason) or (
        "LV bridge, start points on the MV" in reason
    ), reason
    lv_msgs = [m for m in messages if "LV valve bridge" in m]
    assert len(lv_msgs) == (1 if MPI.COMM_WORLD.rank == 0 else 0), messages
    assert "lv" not in c.info.get("bridges", {}) and "bridges_shared_vertices" not in c.info
    assert not np.any(c.bridge.x.array == 1.0)
    ref = compute(mesh, ffun, markers, bridges=("rv",))
    assert c.info.get("bridges") == ref.info.get("bridges")
    assert c.info["bridge_fallback"].get("rv") == ref.info.get("bridge_fallback", {}).get("rv")
    assert np.array_equal(c.bridge.x.array, ref.bridge.x.array)
    for k in ("z", "phi", "rho", "nu"):
        assert np.allclose(getattr(c, k).x.array, getattr(ref, k).x.array, atol=1e-8), k
    V = c.z.function_space
    for key in ("mv", "av"):  # the LV valves are base (z = 1) again
        assert np.all(np.abs(c.z.x.array[_valve(V, c, key)] - 1.0) <= 1e-9), key


def test_ukb_rv_bridge_alone(ukb_mean_3mm):
    """``bridges=("rv",)``: the RV bridge only, the LV's MV and AV facets are base again."""
    mesh, ffun, markers = ukb_mean_3mm
    c, messages = _compute_logged(mesh, ffun, markers, bridges=("rv",))
    assert c.options["bridges"] == ["rv"]
    assert "lv" not in c.info.get("bridges", {}) and "lv" not in c.info.get("bridge_fallback", {})
    assert not np.any(c.bridge.x.array == 1.0)
    V = c.z.function_space
    for key in ("mv", "av"):
        assert np.all(np.abs(c.z.x.array[_valve(V, c, key)] - 1.0) <= 1e-9), key
    if _built_or_fell_back(c, messages, "rv"):
        assert c.info["base_from_valves"] is False
        assert _range(V.mesh.comm, c.z.x.array[c.bridge.x.array == 2.0]) == (1.0, 1.25)


def test_ukb_bridge_rank_independent(ukb_mean_3mm_geo):
    """On 1, 2 and 3 ranks: the same bridge vertices, ring parts and bridge counts and distances
    (bit for bit), z and φ up to the Krylov tolerance (measured against serial, all vertices: z
    3.5e-10 and 4.0e-10, φ 7.9e-10 and 1.0e-9 on 2 and 3 ranks with the LV bridge; the clipping
    sizes in the info differ by solver noise, 3e-12 measured)."""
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
    assert c.info.get("bridge_fallback") == c1.info.get("bridge_fallback")
    assert c.info.get("bridges_shared_vertices") == c1.info.get("bridges_shared_vertices")
    built = [v for v in BRIDGE if _built_or_fell_back(c, messages, v)]
    for v in BRIDGE:
        ours_info = (c.info.get("bridges") or {}).get(v, {})
        ref_info = (c1.info.get("bridges") or {}).get(v, {})
        assert {k: x for k, x in ours_info.items() if k not in noisy} == {
            k: x for k, x in ref_info.items() if k not in noisy
        }, v
        for k in noisy:
            assert abs(ours_info.get(k, 0.0) - ref_info.get(k, 0.0)) < 1e-7, (v, k)
    if not built:
        pytest.skip("both bridges fell back on this gmsh mesh")
    V, _, brs = _biv_bridges(geo.mesh, geo.ffun, markers, built)
    n = V.dofmap.index_map.size_local
    x = gather(comm, dof_coordinates(V)[:n])
    V1, _, brs1 = _biv_bridges(geo1.mesh, geo1.ffun, markers, built)

    def fields(c, brs):
        out = {"bridge": c.bridge.x.array, "z": c.z.x.array, "phi": c.phi.x.array}
        for v, br in brs.items():
            out[f"{v}_ring"] = br.ring.astype(float)
            out[f"{v}_septal"] = br.ring_septal.astype(float)
            out[f"{v}_free_wall"] = br.ring_free_wall.astype(float)
        return out

    ours = {k: gather(comm, v[:n]) for k, v in fields(c, brs).items()}
    ref = fields(c1, brs1)
    d, idx = cKDTree(dof_coordinates(V1)).query(x)
    assert d.max() == 0.0
    for k in ours:
        if k not in ("z", "phi"):
            assert np.array_equal(ours[k], ref[k][idx]), k
    assert np.abs(ours["z"] - ref["z"][idx]).max() < 1e-8
    assert np.abs(ours["phi"] - ref["phi"][idx]).max() < 1e-7


# --- UKB mean shape, LV only -----------------------------------------------------------------


def test_lv_only_cut(ukb_lv_3mm):
    """The LV cut alone (MV and AV, no RV) on the UKB LV-only mesh: the paths avoid the
    epicardium and the surfaces facing the RV (RV_SEPTUM, SEPTAL_BRIDGE), which also split the
    ring. Measured before the collar: 317 bridge vertices, ring 37 septal + 38 free wall (mean
    distance 5.8 against 12.4 mm), 61 of the 156 MV and 28 of the 44 AV vertices; with the
    collar every AV vertex.

    gmsh does not mesh the atlas identically on every run, and the CobivecoX start search finds no
    MV start vertex on some LV-only meshes: 4 of 20 fresh 3 mm meshes (2026-12-02; 0 of 15 in an
    earlier sample). The test then checks that the cut fails with the start search's
    `BridgePathError` (what `compute` falls back on) and stops there."""
    mesh, ffun, markers = ukb_lv_3mm
    assert "RV_ENDO" not in markers and "TV" not in markers and "PV" not in markers
    m = {k: v[0] for k, v in markers.items()}
    b = Boundaries(lv_endo=m["LV_ENDO"], rv_endo=None, epi=m["EPI"], mv=m["MV"], av=m["AV"])  # type: ignore[arg-type]
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    facing_rv = [m["RV_SEPTUM"], m["SEPTAL_BRIDGE"]]
    outer = [m["EPI"], *facing_rv]
    axis = lv_long_axis(V, ffun, b)

    try:
        one = cut.split_bridge(V, ffun, b, "lv", axis, outer=outer)
    except cut.BridgePathError as e:  # raised on every rank together
        assert "LV bridge, start points on the MV" in str(e), e
        return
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
    """`compute` on CHD3667101 (the patient with the largest LV φ clipping) pins the ten-patient
    claims for both bridges: built by default and disjoint, z spans [1, 1.25] with the ring values
    exact and z <= 1 off the bridges, φ = -π / +π on the inflow / outflow rim with every AV / PV
    vertex in its bridge, the φ clipping is small (LV 0.017 measured), and ρ reaches 1 on each
    bridge (its outer wall is BASE)."""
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
    assert c.options["bridges"] == ["lv", "rv"] and "bridge_fallback" not in c.info
    V, _, brs = _biv_bridges(mesh, ffun, markers)
    z, phi, rho = c.z.x.array, c.phi.x.array, c.rho.x.array
    assert not np.any(brs["lv"].cells & brs["rv"].cells)
    assert np.all(z[c.bridge.x.array == 0.0] <= 1.0 + 1e-9)
    for v, br in brs.items():
        info = c.info["bridges"][v]
        assert info["parts"] == 2 and info["outflow_rim"] == info["outflow_rim_total"]
        assert info["phi_clipped"] < 0.05
        on = br.vertices
        mine = c.bridge.x.array == BRIDGE[v][0]  # a vertex shared with the RV takes its values
        assert np.array_equal(mine, on & ~(brs["lv"].vertices & brs["rv"].vertices & (v == "lv")))
        assert _range(comm, z[on]) == (RING_FREE_WALL, RING_SEPTUM)
        assert np.all(z[br.ring_free_wall & mine] == RING_FREE_WALL)
        assert np.all(z[br.ring_septal & mine] == RING_SEPTUM)
        assert np.all(phi[br.inflow_rim & ~br.outflow_rim] == PHI_INFLOW)
        assert np.all(phi[br.outflow_rim & ~br.inflow_rim] == PHI_OUTFLOW)
        assert _range(comm, rho[on])[1] > 0.99
        assert np.all(c.nu.x.array[mine] == BRIDGE[v][1])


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
    with pytest.raises(cut.BridgePathError, match="RV bridge have no vertex on the TV or PV"):
        _check_components(V, vertices, cells, ring, none, "rv")
