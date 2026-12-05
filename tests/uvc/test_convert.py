"""`uvc.to_cobiveco`: LV-only UVC as Cobiveco coordinates."""

import os

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.uvc import compute, to_cobiveco

_ELLIPSOID = {"lv_endo": "ENDO"}


def test_to_cobiveco_ranges(lv_ellipsoid):
    mesh, ffun, markers = lv_ellipsoid
    r = compute(mesh, ffun, markers, names=_ELLIPSOID)
    c = to_cobiveco(r)
    assert set(c) == {"ab", "tm", "tv", "rt", "rtSin", "rtCos"}
    assert all(isinstance(f, dolfinx.fem.Function) for f in c.values())
    assert {k: f.name for k, f in c.items()} == {k: k for k in c}
    assert np.array_equal(c["tm"].x.array, 1.0 - r.rho.x.array)
    assert np.array_equal(c["ab"].x.array, r.z.x.array)
    assert np.all(c["tv"].x.array == 0.0)
    rt = c["rt"].x.array
    assert rt.min() >= 0.0 and rt.max() < 1.0
    # φ = 0 (the septal anchor) is Cobiveco's mid-septum 5/6
    phi = r.phi.x.array
    assert np.allclose(rt[np.abs(phi) < 1e-12], 5.0 / 6.0)
    assert np.allclose(c["rtSin"].x.array, np.sin(2 * np.pi * rt))
    assert np.allclose(c["rtCos"].x.array, np.cos(2 * np.pi * rt))


@pytest.mark.mpi
def test_to_cobiveco_warns_without_a_septal_anchor(lv_ellipsoid, caplog):
    """rt = 5/6 is the mid-septum only if phi = 0 is: from RV_SEPTUM / SEPTAL_BRIDGE or the user's
    septum_point. With the AV or the fixed direction it is not; to_cobiveco says so (once, rank 0)
    but still converts. (Every collective call comes before the asserts: no hang on a failure.)"""
    import logging

    from mpi4py import MPI

    mesh, ffun, markers = lv_ellipsoid
    msg = "is not the septum"

    def convert(**kwargs):
        r = compute(mesh, ffun, markers, names=_ELLIPSOID, **kwargs)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
            c = to_cobiveco(r)
        warned = [rec.getMessage() for rec in caplog.records if msg in rec.getMessage()]
        return r.info["phi_anchor"]["clue"], c, warned

    clue_fixed, c, warned_fixed = convert()
    clue_user, _, warned_user = convert(septum_point=[-10.0, 10.0, 0.0])

    assert clue_fixed == "fixed" and clue_user == "user"
    assert len(warned_fixed) == (1 if MPI.COMM_WORLD.rank == 0 else 0)
    assert all("'fixed'" in w for w in warned_fixed)
    assert set(c) == {"ab", "tm", "tv", "rt", "rtSin", "rtCos"}
    assert warned_user == []


def test_to_cobiveco_rejects_biv(biv_fine):
    mesh, ffun, markers = biv_fine
    r = compute(mesh, ffun, markers)
    with pytest.raises(ValueError, match="LV-only"):
        to_cobiveco(r)


@pytest.mark.slow
def test_to_cobiveco_bridge(ukb_lv_3mm):
    mesh, ffun, markers = ukb_lv_3mm
    r = compute(mesh, ffun, markers)
    if r.bridge is None:  # the cut can fail on some gmsh runs (docs/uvc.md)
        pytest.skip("the LV bridge was not cut on this mesh")
    c = to_cobiveco(r)
    assert set(c) == {"ab", "tm", "tv", "rt", "rtSin", "rtCos", "bridge"}
    n = r.z.function_space.dofmap.index_map.size_local
    on = r.bridge.x.array[:n] == 1.0
    assert np.array_equal(c["bridge"].x.array, r.bridge.x.array)
    z, ab, rt, phi = (a[:n] for a in (r.z.x.array, c["ab"].x.array, c["rt"].x.array, r.phi.x.array))
    comm = MPI.COMM_WORLD
    assert comm.allreduce(int(on.sum())) > 0
    assert np.allclose(ab[on], 1 + 2 * (z[on] - 1))
    assert np.array_equal(ab[~on], z[~on])
    assert np.all((rt[on] >= 1.0 - 1e-12) & (rt[on] <= 1.5 + 1e-12))
    assert np.all((rt[~on] >= 0.0) & (rt[~on] < 1.0))
    assert comm.allreduce(float(ab[on].max()), op=MPI.MAX) <= 1.5 + 1e-12
    # 1.0 at the MV (φ = -π), 1.5 at the AV (φ = +π)
    lo = comm.allreduce(float(rt[on].min()), op=MPI.MIN)
    hi = comm.allreduce(float(rt[on].max()), op=MPI.MAX)
    assert lo == pytest.approx(1.0, abs=1e-9) and hi == pytest.approx(1.5, abs=1e-9)
    # the sine and cosine of 2π rt on the bridge too (as CobivecoX)
    assert np.allclose(c["rtSin"].x.array[:n][on], np.sin(2 * np.pi * rt[on]))
    assert np.allclose(c["rtCos"].x.array[:n][on], np.cos(2 * np.pi * rt[on]))


def _increase_agreement(V, rt_ref, phi_lv, mask, s):
    """Over the edges between vertices in ``mask``, short in both rt (|Δ| < 0.25 of a turn) and φ
    (|Δ| < 1 rad) and moving in both (|Δrt| > 1e-3, |Δφ| > 1e-2): how many have the same sign of
    wrapped Δrt (Cobiveco's) and wrapped s·Δφ. Returns (agree, total) over the ranks."""
    cells = V.dofmap.list
    pairs = np.concatenate(
        [cells[:, [i, j]] for i in range(cells.shape[1]) for j in range(i + 1, cells.shape[1])]
    )
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    a, b = pairs[:, 0], pairs[:, 1]
    ok = mask[a] & mask[b]
    wrap = lambda d, period: d - period * np.round(d / period)  # noqa: E731
    d_rt = wrap(rt_ref[b] - rt_ref[a], 1.0)
    d_phi = s * wrap(phi_lv[b] - phi_lv[a], 2 * np.pi)
    ok &= (np.abs(d_rt) < 0.25) & (np.abs(d_phi) < 1.0) & (np.abs(d_rt) > 1e-3)
    ok &= np.abs(d_phi) > 1e-2
    agree = int(np.sum(ok & (np.sign(d_rt) == np.sign(d_phi))))
    comm = V.mesh.comm
    return comm.allreduce(agree), comm.allreduce(int(ok.sum()))


@pytest.mark.slow
def test_rt_orientation_matches_cobiveco(reference_zip, tmp_path_factory):
    """On the LV of a CobivecoX case, Cobiveco's rt and the φ of the LV-only UVC (anchored at the
    BiV septum's centre, ruling 2: BiV z and septum, LV boundaries without RV fields) increase in
    the same direction around the axis. Measure: over the mesh edges between LV ventricle vertices
    away from the septum (|φ| > 0.5 rad), the fraction on which the sign of Δrt (wrapped to a
    turn) equals the sign of ORIENTATION · Δφ (wrapped to 2π); it fixes `convert.ORIENTATION`."""
    from cardiac_coordinates import compute as cobiveco_compute
    from cardiac_coordinates import datasets, inputs
    from cardiac_coordinates.uvc import convert
    from cardiac_coordinates.uvc.bridges import lv_long_axis
    from cardiac_coordinates.uvc.inputs import LVBoundaries, boundaries
    from cardiac_coordinates.uvc.lv_rotational import (
        _area_centre,
        centreline,
        phi_anchor,
        phi_lv,
    )

    comm = MPI.COMM_WORLD
    case = datasets.COBIVECOX_CASES[0]
    root = comm.bcast(str(tmp_path_factory.mktemp("cv_or")) if comm.rank == 0 else None, root=0)
    if comm.rank == 0:
        datasets.extract_case(reference_zip, case, root)
    comm.barrier()
    mesh, ffun, markers = inputs.from_cobiveco_folder(os.path.join(root, case), comm, case=case)
    cx = cobiveco_compute(mesh, ffun, markers)
    biv = compute(mesh, ffun, markers)
    V = biv.z.function_space
    bb = boundaries(markers)
    b = LVBoundaries(lv_endo=bb.lv_endo, epi=bb.epi, base=bb.base, mv=bb.mv, av=bb.av)
    axis = lv_long_axis(V, ffun, b.cobiveco())
    septum = _area_centre(V, ffun, None, facets=biv.septum_facets)
    anchor = phi_anchor(V, ffun, b, axis, septum_point=septum)
    line = centreline(V, ffun, b, biv.z, axis)
    phi = phi_lv(V, biv.z, line, anchor).x.array
    lv = (cx.tv.x.array < 0.5) & (cx.bridge.x.array == 0.0)
    far = lv & (np.abs(phi) > 0.5)
    rt = cx.rt.x.array
    # s = ORIENTATION: the sign under which rt and s·φ increase together
    agree, total = _increase_agreement(V, rt, phi, far, convert.ORIENTATION)
    fraction = agree / total
    print(f"\n{case}: rt and ORIENTATION·φ increase together on {agree}/{total} = {fraction:.4f}")
    assert total > 500
    # measured 0.985 with ORIENTATION = -1 (4962/338604 = 0.015 with +1): rt increases against φ
    assert fraction > 0.9
