import logging

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.axes import heart_axes
from cardiac_coordinates.markers import detect_variant
from cardiac_coordinates.parallel import dof_coordinates, mean_edge_length
from cardiac_coordinates.transventricular import transventricular
from cardiac_coordinates.uvc import boundaries
from cardiac_coordinates.uvc.apicobasal import PAD, _apicobasal, apex_point, z
from cardiac_coordinates.uvc.split import _facet_mask, _owned_facets

from .test_split import _by_canon, _split

# 1 vs 2 and 3 ranks, by canonical id: the geodesic is bit-identical (computed on gathered,
# canonically ordered data), only the Laplace solve differs (Krylov tolerance). Measured max |dz|:
# 3.9e-10 (biv_flat, 2 ranks), 1.8e-10 (3), 3.6e-10 (geo1, 2), 3.3e-10 (3).
Z_TOL = 1e-7

_cache: dict = {}


def _apex(name, request, V, ffun, b):
    """geo1: its own apex (class 5, ``@uvc``'s input); the ellipsoids: the default
    (Cobiveco's) apex."""
    if name.startswith("geo1"):
        return apex_point(V, ffun, b, request.getfixturevalue("geo1_apex"))
    return apex_point(V, ffun, b)


def _z(name, request):
    key = (name, MPI.COMM_WORLD.size)
    if key not in _cache:
        V, ffun, b, septum, s = _split(name, request)
        info: dict = {}
        apex = _apex(name, request, V, ffun, b)
        r = _apicobasal(V, ffun, b, s, apex, septum, None, info)
        _cache[key] = (V, ffun, b, septum, s, apex, r, info)
    return _cache[key]


FIXTURES = ["biv_flat", "geo1"]


def _n(V):
    return V.dofmap.index_map.size_local


@pytest.mark.parametrize("name", FIXTURES)
def test_z_is_zero_on_the_apex_band_and_one_on_the_base(name, request):
    V, ffun, b, septum, s, apex, r, info = _z(name, request)
    comm = V.mesh.comm
    x = r.z.x.array
    assert comm.allreduce(int(np.sum(r.apex_dofs < _n(V)))) > 0
    assert np.all(r.laplace.x.array[r.apex_dofs] == 0.0)
    assert np.all(r.laplace.x.array[r.base_dofs] == 1.0)
    assert np.all(x[r.apex_dofs] == 0.0)
    assert np.abs(x[r.base_dofs] - 1.0).max(initial=0.0) < 2 * PAD
    assert x.min() >= 0.0 and x.max() <= 1.0
    # the base is every vertex of a base facet
    base = _facet_mask(V, _owned_facets(V.mesh, ffun, [b.base]))
    assert np.array_equal(np.flatnonzero(base), r.base_dofs)


@pytest.mark.parametrize("name", FIXTURES)
def test_apex_points_and_band(name, request):
    """The epicardial apex vertex is an RV epicardial vertex, and the band contains it and both
    endocardial apex vertices; info records what was used."""
    V, ffun, b, septum, s, apex, r, info = _z(name, request)
    x = dof_coordinates(V)
    for p in (r.epi_apex, r.lv_apex, r.rv_apex):
        hit = np.flatnonzero(np.all(x == p, axis=1))
        found = V.mesh.comm.allreduce(int(np.isin(hit, r.apex_dofs).any()))
        assert found > 0
    epi = _facet_mask(V, _owned_facets(V.mesh, ffun, [b.epi]))
    at = np.all(x == r.epi_apex, axis=1)
    assert V.mesh.comm.allreduce(int(np.sum(at & epi & (s.side == 1)))) > 0
    assert info["apex_epi"] == [float(v) for v in r.epi_apex]
    assert info["apex_nodes"] > 0
    assert info["geodesic_points"] == len(r.path_points)
    assert info["geodesic_length"] > 0


@pytest.mark.parametrize("name", FIXTURES)
def test_z_along_the_geodesic_is_the_normalised_distance(name, request):
    """z = the table applied to the Laplace solution at every vertex; along the geodesic (from
    the epicardial apex point to the base) the table gives the normalised distance."""
    V, ffun, b, septum, s, apex, r, info = _z(name, request)
    assert np.array_equal(r.z.x.array, np.interp(r.laplace.x.array, *r.table))
    assert np.array_equal(r.path_points[0], r.epi_apex)
    assert r.path_distance[0] == 0.0 and r.path_distance[-1] == 1.0
    lap = r.path_laplace
    zero = lap == 0.0  # the start of the path inside the apex band
    first = int(np.argmin(zero))
    assert np.all(zero[:first]) and not np.any(zero[first:])
    got = np.interp(lap[first:], *r.table)
    assert np.abs(got - r.path_distance[first:]).max() < 1e-6


@pytest.mark.parametrize("name", FIXTURES)
def test_z_is_monotone_in_the_laplace_value(name, request):
    V, ffun, b, septum, s, apex, r, info = _z(name, request)
    lap = _by_canon(V, r.laplace.x.array)
    zz = _by_canon(V, r.z.x.array)
    o = np.argsort(lap, kind="stable")
    assert np.diff(zz[o]).min() >= 0.0


def test_z_returns_the_pair_and_fills_info(biv_flat, request):
    V, ffun, b, septum, s, apex, r, _ = _z("biv_flat", request)
    info: dict = {}
    zz, lap = z(V, ffun, b, s, apex, info=info, septum_facets=septum)
    assert zz.function_space is V and lap.function_space is V
    assert np.abs(zz.x.array - r.z.x.array).max() < 1e-12
    assert {"apex_epi", "apex_nodes", "geodesic_length", "geodesic_points"} <= set(info)


def test_apex_point_user_and_default(biv_flat, request):
    V, ffun, b, *_ = _split("biv_flat", request)
    info: dict = {}
    p = apex_point(V, ffun, b, [1.0, 2.0, 3.0], info=info)
    assert np.array_equal(p, [1.0, 2.0, 3.0])
    assert info == {"apex_method": "user", "apex": [1.0, 2.0, 3.0]}
    info = {}
    p = apex_point(V, ffun, b, info=info)
    ref = heart_axes(V, ffun, b, transventricular(V, ffun, b), detect_variant(b)).apex
    assert np.array_equal(p, ref)
    assert info["apex_method"] == "cobiveco"
    with pytest.raises(ValueError, match="apex point"):
        apex_point(V, ffun, b, [1.0, 2.0])


def test_geo1_cobiveco_apex_is_its_own_apex(geo1, geo1_apex, request):
    """The default apex (Cobiveco's) is geo1's own apex (class 5 of ``@uvc``'s input): the same
    vertex (measured distance 0)."""
    V, ffun, b, *_ = _split("geo1", request)
    p = apex_point(V, ffun, b)
    assert np.linalg.norm(p - geo1_apex) < 1e-9 * mean_edge_length(V.mesh)


def test_geo1_apex_is_the_same_with_the_rv_septum_marker(geo1, geo1_uvc, request):
    """An RV_SEPTUM marker does not change Cobiveco's apex: the helpers see its facets as RV
    endocardium (`inputs.cobiveco_tags`). Same mesh, once with a single RV_ENDO tag and once with
    the septum tagged RV_SEPTUM. Before the view the apex moved by 0.97 h on geo1 ([-26.41, -6.20,
    -43.76] to [-26.79, -4.62, -43.53])."""
    V, ffun, b, *_ = _split("geo1", request)
    plain = apex_point(V, ffun, b)
    mesh, tags, markers, _ = geo1_uvc
    V2 = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b2 = boundaries(markers)
    assert b2.rv_septum is not None and np.any(tags.values == b2.rv_septum)
    marked = apex_point(V2, tags, b2)
    h = mean_edge_length(mesh)
    assert np.linalg.norm(marked - plain) < 1e-9 * h, (plain, marked)


def test_geo1_geodesic_as_uvc(request):
    """``@uvc`` in Octave (2026-12-01) on geo1 with the point classes of this package's inputs
    (the base and RV free wall as `split._dirichlet_dofs`): its epicardial apex vertex and the
    length of its geodesic (148 points, the same polyline to 1.4e-12). ``@uvc`` runs one
    fast-marching front per base vertex: ``fronts="per_source"`` (the default is one front)."""
    V, ffun, b, septum, s, apex, _, _ = _z("geo1", request)
    info: dict = {}
    r = _apicobasal(V, ffun, b, s, apex, septum, None, info, fronts="per_source")
    assert np.array_equal(r.epi_apex, [-25.3513, -5.21246, -43.0144])
    assert not np.array_equal(r.epi_apex, apex)
    assert len(r.path_points) == 148
    assert abs(info["geodesic_length"] - 107.92132788941029) < 1e-9
    assert info["apex_vertex_excluded"] is True
    assert "geodesic_incomplete" not in info and "apex_far_from_surface" not in info


def test_single_front_is_the_default_and_differs_little_from_uvc(request):
    """The default z is the true distance to the base (one front); ``@uvc``'s one front per base
    vertex gives the same z to 0.0086 at most (report 2026-12-01; geo1 measured 4.8e-3) but not
    exactly."""
    V, ffun, b, septum, s, apex, r, info = _z("geo1", request)
    zz, _ = z(V, ffun, b, s, apex, septum_facets=septum)
    assert np.array_equal(zz.x.array, r.z.x.array)
    zp, _ = z(V, ffun, b, s, apex, septum_facets=septum, fronts="per_source")
    d = V.mesh.comm.allreduce(float(np.abs(zz.x.array - zp.x.array).max()), op=MPI.MAX)
    assert 1e-4 < d < 9e-3, d


def test_apex_far_from_the_surface_warns(request, caplog):
    """A user apex 5 mean edge lengths off the surface: one warning and its distance in info;
    no vertex lies at it, so none is excluded."""
    V, ffun, b, septum, s, apex, r, _ = _z("biv_flat", request)
    h = mean_edge_length(V.mesh)
    c = V.mesh.comm.allreduce(dof_coordinates(V).sum(axis=0)) / V.mesh.comm.allreduce(
        len(dof_coordinates(V))
    )
    out = (apex - c) / np.linalg.norm(apex - c)  # away from the heart
    far = apex + out * 5.0 * h
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        z(V, ffun, b, s, far, info=info, septum_facets=septum)
    msgs = [m for m in caplog.messages if "from the surface" in m]
    assert len(msgs) == (1 if MPI.COMM_WORLD.rank == 0 else 0)
    assert info["apex_far_from_surface"] > 3.0 * h
    assert info["apex_vertex_excluded"] is False


@pytest.mark.mpi
@pytest.mark.parametrize("name", FIXTURES)
def test_z_same_on_any_number_of_ranks(name, request):
    *_, par, _ = _z(name, request)
    *_, ser, _ = _z(name + "_serial", request)
    assert np.array_equal(par.path_points, ser.path_points)
    V, Vs = par.z.function_space, ser.z.function_space
    d = np.abs(_by_canon(V, par.z.x.array) - _by_canon(Vs, ser.z.x.array))
    assert d.max() < Z_TOL, d.max()
