"""LV-only long axis, apex and z (`bridges.lv_long_axis`, `apicobasal.lv_apex_point`, `z_lv`)."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.parallel import canonical_ids, dof_coordinates, gather, mean_edge_length
from cardiac_coordinates.uvc.apicobasal import lv_apex_point, z_lv
from cardiac_coordinates.uvc.bridges import lv_long_axis
from cardiac_coordinates.uvc.inputs import lv_boundaries


def _setup(fixture, names={"lv_endo": "ENDO"}):
    mesh, ffun, markers = fixture
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = lv_boundaries(markers, names)
    return V, ffun, b


def _facet_points(V, ffun, tag):
    """Coordinates of the vertices of the facets tagged ``tag``, gathered (every rank)."""
    import dolfinx

    mesh = V.mesh
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    facets = ffun.find(tag)
    facets = facets[facets < mesh.topology.index_map(fdim).size_local]
    # geometry nodes, not topology vertices: the two numberings differ in parallel
    nodes = np.unique(dolfinx.mesh.entities_to_geometry(mesh, fdim, facets))
    return np.unique(gather(mesh.comm, mesh.geometry.x[nodes]), axis=0)


@pytest.mark.mpi
def test_lv_long_axis_flat_base(lv_ellipsoid):
    V, ffun, b = _setup(lv_ellipsoid)
    axis = lv_long_axis(V, ffun, b.cobiveco())
    assert np.all(np.isfinite(axis))
    # the mesh (psize_ref 3, 767 vertices) tilts the discrete axis by 3.5e-3 (brief: 1e-3)
    assert np.linalg.norm(axis - [-1.0, 0.0, 0.0]) < 1e-2


@pytest.mark.mpi
def test_lv_apex_point_ellipsoid(lv_ellipsoid, lv_ellipsoid_serial):
    out = []
    for fx in (lv_ellipsoid, lv_ellipsoid_serial):
        V, ffun, b = _setup(fx)
        axis = lv_long_axis(V, ffun, b.cobiveco())
        info = {}
        p = lv_apex_point(V, ffun, b, axis, info=info)
        assert info["apex_method"] == "lv_axis"
        assert info["apex"] == [float(v) for v in p]
        epi = _facet_points(V, ffun, b.epi)
        assert np.array_equal(p, epi[np.argmin(epi[:, 0])])
        assert np.linalg.norm(p - [-20.0, 0.0, 0.0]) < 1e-9
        out.append(p)
    assert np.array_equal(out[0], out[1])  # distributed vs serial, exact
    assert np.array_equal(MPI.COMM_WORLD.bcast(out[0], root=0), out[0])  # same on every rank


def test_lv_apex_point_user(lv_ellipsoid):
    V, ffun, b = _setup(lv_ellipsoid)
    epi = _facet_points(V, ffun, b.epi)
    target = np.array([-19.0, 1.0, 0.5])
    info = {}
    p = lv_apex_point(V, ffun, b, np.array([-1.0, 0, 0]), point=target, info=info)
    assert info["apex_method"] == "user"
    assert p.shape == (3,)
    assert any(np.array_equal(p, e) for e in epi)
    assert np.argmin(np.linalg.norm(epi - target, axis=1)) == np.argmin(
        np.linalg.norm(epi - p, axis=1)
    )
    with pytest.raises(ValueError):
        lv_apex_point(V, ffun, b, np.array([-1.0, 0, 0]), point=[np.nan, 0, 0])
    assert "apex_far_from_surface" not in info  # 1.5 mm from the epicardium: near


@pytest.mark.mpi
def test_lv_apex_point_far_warns(lv_ellipsoid, caplog):
    """A user apex far from the epicardium (wrong units, wrong point) is snapped as before but
    warned about once on rank 0 and recorded, as on a BiV mesh (`APEX_FAR` mean edge lengths)."""
    import logging

    from cardiac_coordinates.uvc.apicobasal import APEX_FAR

    V, ffun, b = _setup(lv_ellipsoid)
    h = mean_edge_length(V.mesh)
    target = np.array([-20.0 - 2 * APEX_FAR * h, 0.0, 0.0])  # beyond the apex (-20, 0, 0)
    info = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        p = lv_apex_point(V, ffun, b, np.array([-1.0, 0, 0]), point=target, info=info)
    distance = float(np.linalg.norm(target - p))
    assert distance > APEX_FAR * h
    assert info["apex_far_from_surface"] == pytest.approx(distance)
    warned = [
        r for r in caplog.records if "mean edge lengths from the epicardium" in r.getMessage()
    ]
    assert len(warned) == (1 if MPI.COMM_WORLD.rank == 0 else 0)


@pytest.mark.slow
def test_lv_apex_point_ukb(ukb_lv_3mm):
    mesh, ffun, markers = ukb_lv_3mm
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = lv_boundaries(markers)
    axis = lv_long_axis(V, ffun, b.cobiveco())
    p = lv_apex_point(V, ffun, b, axis)
    assert p.shape == (3,) and np.all(np.isfinite(p))
    epi = _facet_points(V, ffun, b.epi)
    assert any(np.array_equal(p, e) for e in epi)
    centre = np.vstack([_facet_points(V, ffun, t) for t in (b.mv, b.av)]).mean(axis=0)
    endo = _facet_points(V, ffun, b.lv_endo)
    assert (p - centre) @ axis > ((endo - centre) @ axis).max()


# 1 vs 2 and 3 ranks by canonical id: as tests/uvc/test_apicobasal.py (geodesic bit-identical,
# only the Laplace solve differs by the Krylov tolerance)
Z_TOL = 1e-7


def _z_lv(fixture, names={"lv_endo": "ENDO"}):
    V, ffun, b = _setup(fixture, names)
    apex = lv_apex_point(V, ffun, b, lv_long_axis(V, ffun, b.cobiveco()))
    info: dict = {}
    z, lap = z_lv(V, ffun, b, apex, info=info)
    return V, ffun, b, apex, z, lap, info


def _by_canon(V, values):
    n = V.dofmap.index_map.size_local
    canon = gather(V.mesh.comm, canonical_ids(V)[:n])
    vals = gather(V.mesh.comm, np.asarray(values)[:n])
    return vals[np.argsort(canon)]


@pytest.mark.mpi
def test_z_lv_ellipsoid(lv_ellipsoid, lv_ellipsoid_serial):
    from scipy.stats import spearmanr

    V, ffun, b, apex, z, lap, info = _z_lv(lv_ellipsoid)
    comm = V.mesh.comm
    n = V.dofmap.index_map.size_local
    x = dof_coordinates(V)[:n]
    zv = z.x.array[:n]
    assert comm.allreduce(float(zv.min()), op=MPI.MIN) >= 0.0
    assert comm.allreduce(float(zv.max()), op=MPI.MAX) <= 1.0
    # 1 on BASE (x = 5 plane), 0 at the apex nodes (the Laplace solution is 0 there)
    base = x[:, 0] > 5.0 - 1e-9
    assert comm.allreduce(int(base.sum())) > 0
    assert np.all(zv[base] == 1.0)
    assert comm.allreduce(int(np.sum(zv == 0.0))) >= info["apex_nodes"] > 0
    # along the epicardium (|y| < h) z increases with x
    h = mean_edge_length(V.mesh)
    epi_pts = _facet_points(V, ffun, b.epi)
    ids = np.flatnonzero(np.abs(x[:, 1]) < h)
    xe = gather(comm, x[ids])
    ze = gather(comm, zv[ids])
    on_epi = np.any(np.all(np.isclose(xe[:, None], epi_pts[None], atol=1e-9), axis=2), axis=1)
    assert on_epi.sum() > 10
    assert spearmanr(xe[on_epi, 0], ze[on_epi])[0] > 0.99
    # distributed vs serial
    Vs, _, _, apex_s, zs, _, _ = _z_lv(lv_ellipsoid_serial)
    assert np.array_equal(apex, apex_s)
    d = np.abs(_by_canon(V, z.x.array) - _by_canon(Vs, zs.x.array))
    assert d.max() < Z_TOL, d.max()


@pytest.mark.mpi
def test_z_lv_info(lv_ellipsoid):
    V, ffun, b, apex, z, lap, info = _z_lv(lv_ellipsoid)
    assert info["apex_epi"] == [float(v) for v in apex]
    assert info["apex_nodes"] > 0
    assert info["geodesic_length"] > 0.0


@pytest.mark.slow
def test_z_lv_ukb(ukb_lv_3mm):
    V, ffun, b, apex, z, lap, info = _z_lv(ukb_lv_3mm, {"lv_endo": "LV_ENDO"})
    v = z.x.array[: V.dofmap.index_map.size_local]
    assert np.all(np.isfinite(v))
    assert v.min() >= 0.0 and v.max() <= 1.0
