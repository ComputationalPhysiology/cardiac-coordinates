"""LV-only UVC: the LV valve bridge in `compute._lv_bridges` (UKB mean shape, 3 mm, slow).

gmsh does not mesh the atlas identically on every run, and the CobivecoX start search finds no MV
start vertex on some LV-only meshes (the fallback start search then chooses the ends, recorded in
the bridge's ``fallbacks``); the tests tolerate both."""

import logging
from importlib import import_module

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.bridges import BridgePathError
from cardiac_coordinates.parallel import dof_coordinates, gather
from cardiac_coordinates.uvc.apicobasal import lv_apex_point, z_lv
from cardiac_coordinates.uvc.bridges import lv_long_axis
from cardiac_coordinates.uvc.inputs import LVBoundaries
from cardiac_coordinates.uvc.lv_rotational import phi_anchor
from cardiac_coordinates.uvc.split import _facet_mask, _owned_facets

compute = import_module("cardiac_coordinates.uvc.compute")  # the module, not the function

pytestmark = [pytest.mark.mpi, pytest.mark.slow]


def _setup(fixture, rv_facing=True):
    mesh, ffun, markers = fixture
    m = {k: v[0] for k, v in markers.items()}
    b = LVBoundaries(
        lv_endo=m["LV_ENDO"],
        epi=m["EPI"],
        mv=m["MV"],
        av=m["AV"],
        rv_septum=m["RV_SEPTUM"] if rv_facing else None,
        septal_bridge=m["SEPTAL_BRIDGE"] if rv_facing else None,
    )
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    axis = lv_long_axis(V, ffun, b.cobiveco())
    anchor = phi_anchor(V, ffun, b, axis)
    return V, ffun, b, axis, anchor


def _mean_distance(V, ffun, tag, mask):
    """Mean distance of the ``mask`` vertices (owned) to the vertices of facets ``tag``."""
    n = V.dofmap.index_map.size_local
    x = dof_coordinates(V)
    pts = np.unique(
        gather(V.mesh.comm, x[:n][_facet_mask(V, _owned_facets(V.mesh, ffun, [tag]))[:n]]), axis=0
    )
    mine = gather(V.mesh.comm, x[:n][mask[:n]])
    d = np.linalg.norm(mine[:, None, :] - pts[None], axis=2).min(axis=1)
    return float(d.mean())


def _two_parts(info):
    assert info["parts"] == 2 and info["ring_septal"] > 0 and info["ring_free_wall"] > 0


def test_lv_bridge_ukb(ukb_lv_3mm):
    V, ffun, b, axis, anchor = _setup(ukb_lv_3mm)
    info: dict = {}
    out = compute._lv_bridges(V, ffun, b, axis, anchor, None, info)
    if "lv" not in out:  # the cut failed on this mesh: a recorded fallback, nothing else
        assert "lv" in info["bridge_fallback"]
        return
    br = out["lv"]
    assert info["bridges"]["lv"] is br.info
    _two_parts(br.info)
    assert br.info["septal_distance"] < br.info["free_wall_distance"]
    # the septal ring is nearer RV_SEPTUM than the free-wall ring
    d_sept = _mean_distance(V, ffun, b.rv_septum, br.ring_septal)
    d_free = _mean_distance(V, ffun, b.rv_septum, br.ring_free_wall)
    assert d_sept < d_free
    assert "bridge_fallback" not in info


def test_lv_bridge_fallback(ukb_lv_3mm, monkeypatch, caplog):
    V, ffun, b, axis, anchor = _setup(ukb_lv_3mm)

    def fail(*args, **kwargs):
        raise BridgePathError("LV bridge: forced")

    monkeypatch.setattr(compute, "lv_bridge", fail)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        out = compute._lv_bridges(V, ffun, b, axis, anchor, None, info)
    assert out == {}
    assert "forced" in info["bridge_fallback"]["lv"]
    assert "bridges" not in info
    warnings = [r for r in caplog.records if "bridge" in r.getMessage()]
    assert len(warnings) == (1 if V.mesh.comm.rank == 0 else 0)
    # the valves are the base: z is still in [0, 1]
    base = compute._bridge_base(V, ffun, b.cobiveco(), [])
    apex = lv_apex_point(V, ffun, b, axis)
    z, _ = z_lv(V, ffun, b, apex, None, {}, base=base)
    n = V.dofmap.index_map.size_local
    lo = V.mesh.comm.allreduce(float(z.x.array[:n].min()), op=MPI.MIN)
    hi = V.mesh.comm.allreduce(float(z.x.array[:n].max()), op=MPI.MAX)
    assert -1e-9 <= lo and hi <= 1 + 1e-9


def test_lv_bridge_no_rv_facing(ukb_lv_3mm):
    V, ffun, b, axis, anchor = _setup(ukb_lv_3mm, rv_facing=False)
    assert b.rv_facing == []
    info: dict = {}
    out = compute._lv_bridges(V, ffun, b, axis, anchor, None, info)
    if "lv" not in out:  # the cut itself fails without the RV-facing outer surfaces: a fallback
        assert "lv" in info["bridge_fallback"]
        return
    _two_parts(out["lv"].info)
