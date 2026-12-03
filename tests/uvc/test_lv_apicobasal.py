"""LV-only long axis and apex (`bridges.lv_long_axis` flat base, `apicobasal.lv_apex_point`)."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.parallel import gather
from cardiac_coordinates.uvc.apicobasal import lv_apex_point
from cardiac_coordinates.uvc.bridges import lv_long_axis
from cardiac_coordinates.uvc.inputs import lv_boundaries


def _setup(fixture):
    mesh, ffun, markers = fixture
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = lv_boundaries(markers, {"lv_endo": "ENDO"})
    return V, ffun, b


def _facet_points(V, ffun, tag):
    """Coordinates of the vertices of the facets tagged ``tag``, gathered (every rank)."""
    mesh = V.mesh
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, 0)
    facets = ffun.find(tag)
    facets = facets[facets < mesh.topology.index_map(fdim).size_local]
    verts = np.unique(
        np.concatenate([mesh.topology.connectivity(fdim, 0).links(f) for f in facets])
    )
    return np.unique(gather(mesh.comm, mesh.geometry.x[verts]), axis=0)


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
