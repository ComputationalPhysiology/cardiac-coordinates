import json
import logging

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.parallel import dof_coordinates, exact_sum, gather
from cardiac_coordinates.surfaces import vertex_to_dof
from cardiac_coordinates.uvc import boundaries
from cardiac_coordinates.uvc.inputs import UVCBoundaries
from cardiac_coordinates.uvc.septum import (
    MAX_AREA_FRACTION,
    MIN_AREA_FRACTION,
    _grow_region,
    rv_septum,
)


def _owned(mesh, facets):
    return facets[facets < mesh.topology.index_map(mesh.topology.dim - 1).size_local]


def _facet_points(mesh, facets):
    """Exact vertex coordinates of the facets, (n, 9), each facet's vertices sorted."""
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, 0)
    f2v = mesh.topology.connectivity(fdim, 0)
    v2d, x = vertex_to_dof(V), dof_coordinates(V)
    out = np.empty((len(facets), 9))
    for i, f in enumerate(facets):
        p = x[v2d[f2v.links(f)]]
        out[i] = p[np.lexsort(p.T[::-1])].ravel()
    return out


def _facet_set(mesh, facets):
    """The facets of all ranks as a set of exact coordinate tuples (the same on every rank)."""
    return {tuple(r) for r in gather(mesh.comm, _facet_points(mesh, facets).reshape(-1, 9))}


def _areas(mesh, facets):
    p = _facet_points(mesh, facets).reshape(-1, 3, 3)
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


def _jaccard_area(mesh, a, b):
    """Jaccard index of two sets of owned facets by area (exact sums over the ranks)."""
    inter = exact_sum(mesh.comm, _areas(mesh, np.intersect1d(a, b)))
    union = exact_sum(mesh.comm, _areas(mesh, np.union1d(a, b)))
    return inter / union


def _warnings(caplog):
    return [r for r in caplog.records if r.name == "cardiac_coordinates" and "RV septum" in
            r.getMessage()]  # fmt: skip


def test_marker_is_used(biv_flat):
    mesh, ffun, markers = biv_flat
    b0 = boundaries(markers)
    # any facet tag as the septum marker: its owned facets come back unchanged
    b = UVCBoundaries(lv_endo=b0.lv_endo, rv_endo=b0.rv_endo, epi=b0.epi, base=b0.base,
                      rv_septum=b0.rv_endo)  # fmt: skip
    got = rv_septum(mesh, ffun, b)
    assert np.array_equal(got, np.sort(_owned(mesh, ffun.find(b0.rv_endo))))


def test_biv_flat_plausible_or_fallback(biv_flat, caplog):
    mesh, ffun, markers = biv_flat
    b = boundaries(markers)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        facets = rv_septum(mesh, ffun, b, info=info)
    rv = _owned(mesh, ffun.find(b.rv_endo))
    assert np.all(np.isin(facets, rv))
    assert mesh.comm.allreduce(facets.size) > 0
    json.dumps(info)
    assert len(info["septum_seed"]) == 3
    fraction = exact_sum(mesh.comm, _areas(mesh, facets)) / exact_sum(mesh.comm, _areas(mesh, rv))
    warned = len(_warnings(caplog))
    if "septum_fallback" in info:
        assert set(info["septum_fallback"]) == {"reason", "area_fraction", "reaches_base"}
        assert warned == (1 if mesh.comm.rank == 0 else 0)
    else:
        assert warned == 0
        assert MIN_AREA_FRACTION <= fraction <= MAX_AREA_FRACTION


def test_user_seed_picks_nearest_rv_vertex(biv_flat):
    mesh, ffun, markers = biv_flat
    b = boundaries(markers)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    default = _grow_region(mesh, ffun, b, None, V)
    # a point off the surface near the default seed picks the default seed again
    again = _grow_region(mesh, ffun, b, default.seed + 1e-3, V)
    assert np.array_equal(again.seed, default.seed)
    assert np.array_equal(again.region, default.region)


def test_geo1_detection_matches_cobiveco_septum(geo1, caplog):
    """Without a marker, the septum found on Cobiveco's geo1 overlaps Cobiveco's own RV septum
    (surface class 6, the input of ``@uvc``) with a Jaccard index (by facet area) of at least
    0.8. (Measured: the grown region leaks into most of the RV endocardium at T_SEPT, so this
    is the ridge-Laplace fallback, with one warning.)"""
    mesh, ffun, markers, reference = geo1
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        facets = rv_septum(mesh, ffun, boundaries(markers), info=info)
    assert _jaccard_area(mesh, facets, reference) >= 0.8
    json.dumps(info)
    if "septum_fallback" in info:
        assert len(_warnings(caplog)) == (1 if mesh.comm.rank == 0 else 0)


@pytest.mark.mpi
def test_same_facets_on_any_number_of_ranks(biv_flat, biv_flat_serial):
    def run(geo, comm):
        mesh, ffun, markers = geo
        b = boundaries(markers)
        V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
        g = _grow_region(mesh, ffun, b, None, V)
        return (
            _facet_set(mesh, g.facets),
            g.area_fraction,
            g.reaches_base,
            tuple(g.seed),
            _facet_set(mesh, rv_septum(mesh, ffun, b)),
        )

    par = run(biv_flat, MPI.COMM_WORLD)
    ser = run(biv_flat_serial, MPI.COMM_SELF)
    assert par[0] == ser[0]  # the grown region, facet for facet
    assert par[1:4] == ser[1:4]  # bit for bit
    assert par[4] == ser[4]  # the septum returned (the fallback here: Krylov solves)
