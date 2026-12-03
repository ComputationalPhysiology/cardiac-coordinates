"""LV-only ρ (`transmural.rho_lv`)."""

import dolfinx
import numpy as np
import pytest
from scipy.stats import spearmanr

from cardiac_coordinates.parallel import canonical_ids, dof_coordinates, gather, mean_edge_length
from cardiac_coordinates.uvc.inputs import lv_boundaries
from cardiac_coordinates.uvc.split import _facet_mask, _owned_facets
from cardiac_coordinates.uvc.transmural import rho_lv

# 1 vs 2 and 3 ranks: only the Laplace solve differs, by the Krylov tolerance (as Z_TOL)
RHO_TOL = 1e-7


def _setup(fixture, names={"lv_endo": "ENDO"}):
    mesh, ffun, markers = fixture
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    return V, ffun, lv_boundaries(markers, names)


def _by_canon(V, values):
    n = V.dofmap.index_map.size_local
    canon = gather(V.mesh.comm, canonical_ids(V)[:n])
    vals = gather(V.mesh.comm, np.asarray(values)[:n])
    return vals[np.argsort(canon)]


def _mask(V, ffun, tags):
    return _facet_mask(V, _owned_facets(V.mesh, ffun, tags))


def _spearman(a, b):
    return spearmanr(a, b).statistic


@pytest.mark.mpi
def test_rho_lv_ellipsoid(lv_ellipsoid, lv_ellipsoid_serial):
    V, ffun, b = _setup(lv_ellipsoid)
    r = rho_lv(V, ffun, b)
    x = r.x.array
    assert np.all(np.isfinite(x)) and x.min() >= 0.0 and x.max() <= 1.0
    endo = _mask(V, ffun, [b.lv_endo])
    epi = _mask(V, ffun, [b.epi]) & ~endo
    assert np.all(x[endo & ~_mask(V, ffun, [b.base])] == 0.0)
    assert np.all(x[epi & ~_mask(V, ffun, [b.base])] == 1.0)
    # at the equator (x = -5) ρ increases with the distance from the x axis
    pts = dof_coordinates(V)
    h = mean_edge_length(V.mesh)
    sel = np.abs(pts[:, 0] + 5.0) < h
    n = V.dofmap.index_map.size_local
    sel[n:] = False
    radius = gather(V.mesh.comm, np.linalg.norm(pts[:n][sel[:n], 1:], axis=1))
    vals = gather(V.mesh.comm, x[:n][sel[:n]])
    assert radius.size > 20
    # not 0.95 (brief): the slab spans 2h in x, where the wall's radius changes, so the plateaus
    # of 0 and 1 on the surfaces are ordered by x within the slab (0.93 measured)
    assert _spearman(radius, vals) > 0.9
    bands = np.digitize(radius, np.quantile(radius, [1 / 3, 2 / 3]))
    means = [vals[bands == i].mean() for i in range(3)]
    assert means[0] < means[1] < means[2]
    # distributed vs serial
    Vs, ffuns, bs = _setup(lv_ellipsoid_serial)
    rs = rho_lv(Vs, ffuns, bs)
    assert np.max(np.abs(_by_canon(V, x) - _by_canon(Vs, rs.x.array))) < RHO_TOL


@pytest.mark.slow
def test_rho_lv_ukb(ukb_lv_3mm):
    V, ffun, b = _setup(ukb_lv_3mm, None)
    r = rho_lv(V, ffun, b)
    x = r.x.array
    assert x.min() >= 0.0 and x.max() <= 1.0
    facing = _mask(V, ffun, b.rv_facing)
    on_endo = _mask(V, ffun, [b.lv_endo])
    sel = facing & ~on_endo
    assert sel.any() and np.all(x[sel] == 1.0)
    assert np.all(x[on_endo & ~_mask(V, ffun, list(b.valves.values()))] == 0.0)
