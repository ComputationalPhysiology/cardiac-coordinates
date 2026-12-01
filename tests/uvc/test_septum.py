import json
import logging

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
    _owned_facets,
    _ridge_values,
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


def _centroid(mesh, facets):
    """Area-weighted centre of the owned ``facets`` of all ranks."""
    p = _facet_points(mesh, facets).reshape(-1, 3, 3)
    a = _areas(mesh, facets)
    return exact_sum(mesh.comm, p.mean(axis=1) * a[:, None]) / exact_sum(mesh.comm, a)


def test_marker_is_used(biv_flat):
    mesh, ffun, markers = biv_flat
    b0 = boundaries(markers)
    # any facet tag as the septum marker: its owned facets come back unchanged
    b = UVCBoundaries(lv_endo=b0.lv_endo, rv_endo=b0.rv_endo, epi=b0.epi, base=b0.base,
                      rv_septum=b0.rv_endo)  # fmt: skip
    info: dict = {}
    got = rv_septum(mesh, ffun, b, septum_method="normals", info=info)
    assert np.array_equal(got, np.sort(_owned(mesh, ffun.find(b0.rv_endo))))
    assert info == {"septum_method": "marker"}


def test_invalid_arguments_raise(biv_flat):
    mesh, ffun, markers = biv_flat
    b = boundaries(markers)
    with pytest.raises(ValueError, match="septum_method"):
        rv_septum(mesh, ffun, b, septum_method="paper")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="t_sept"):
        rv_septum(mesh, ffun, b, septum_method="normals", t_sept=0.0)


def test_biv_flat_default_laplace(biv_flat, caplog):
    mesh, ffun, markers = biv_flat
    b = boundaries(markers)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        facets = rv_septum(mesh, ffun, b, info=info)
    assert info == {"septum_method": "laplace"}
    assert not _warnings(caplog)
    rv = _owned(mesh, ffun.find(b.rv_endo))
    assert np.all(np.isin(facets, rv))
    fraction = exact_sum(mesh.comm, _areas(mesh, facets)) / exact_sum(mesh.comm, _areas(mesh, rv))
    assert MIN_AREA_FRACTION <= fraction <= MAX_AREA_FRACTION


def test_biv_flat_normals_plausible_or_fallback(biv_flat, caplog):
    mesh, ffun, markers = biv_flat
    b = boundaries(markers)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        facets = rv_septum(mesh, ffun, b, septum_method="normals", info=info)
    rv = _owned(mesh, ffun.find(b.rv_endo))
    assert np.all(np.isin(facets, rv))
    assert mesh.comm.allreduce(facets.size) > 0
    json.dumps(info)
    assert len(info["septum_seed"]) == 3 and info["septum_t_sept"] == 0.005
    warned = len(_warnings(caplog))
    if "septum_fallback" in info:
        assert info["septum_method"] == "laplace"
        assert set(info["septum_fallback"]) == {"reason", "area_fraction"}
        assert warned == (1 if mesh.comm.rank == 0 else 0)
    else:
        assert info["septum_method"] == "normals"
        assert warned == 0
        assert MIN_AREA_FRACTION <= info["septum_area_fraction"] <= MAX_AREA_FRACTION


def test_user_seed_picks_nearest_rv_vertex(biv_flat):
    mesh, ffun, markers = biv_flat
    b = boundaries(markers)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    default = _grow_region(mesh, ffun, b, None, V)
    # the RV endocardial vertex farthest from the default seed (gathered: the same on all ranks)
    pts = default.rv.points.reshape(-1, 3)
    far = pts[np.argmax(np.linalg.norm(pts - default.seed, axis=1))]
    moved = _grow_region(mesh, ffun, b, far + 1e-3, V)
    assert np.array_equal(moved.seed, far)
    assert not np.array_equal(moved.region, default.region)


def test_geo1_default_matches_cobiveco_septum(geo1, caplog):
    """By default (ridge Laplace), the septum found on Cobiveco's geo1 overlaps Cobiveco's own
    RV septum (surface class 6, the input of ``@uvc``) with a Jaccard index by facet area of at
    least 0.9 (measured 0.952), without a warning."""
    mesh, ffun, markers, reference = geo1
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        facets = rv_septum(mesh, ffun, boundaries(markers), info=info)
    assert _jaccard_area(mesh, facets, reference) >= 0.9
    assert info == {"septum_method": "laplace"}
    assert not _warnings(caplog)


def test_geo1_normals_from_inner_seed(geo1, caplog):
    """Region growing with t_sept = 0.005 from a seed at the centre of class 6: Jaccard >= 0.9
    (measured 0.957), no fallback."""
    mesh, ffun, markers, reference = geo1
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        facets = rv_septum(
            mesh, ffun, boundaries(markers), septum_method="normals", t_sept=0.005,
            seed=_centroid(mesh, reference), info=info,
        )  # fmt: skip
    assert info["septum_method"] == "normals"
    assert "septum_fallback" not in info
    assert not _warnings(caplog)
    assert _jaccard_area(mesh, facets, reference) >= 0.9


def test_geo1_normals_paper_threshold_leaks_and_falls_back(geo1, caplog):
    """With the paper's 0.05 the region leaks over most of the RV endocardium (measured 99%):
    one warning, ``info["septum_fallback"]``, and the Laplace septum."""
    mesh, ffun, markers, reference = geo1
    b = boundaries(markers)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        facets = rv_septum(mesh, ffun, b, septum_method="normals", t_sept=0.05, info=info)
    json.dumps(info)
    assert info["septum_method"] == "laplace"
    assert info["septum_fallback"]["area_fraction"] > MAX_AREA_FRACTION
    assert len(_warnings(caplog)) == (1 if mesh.comm.rank == 0 else 0)
    assert np.array_equal(facets, rv_septum(mesh, ffun, b))


def _run_both(geo):
    mesh, ffun, markers = geo[:3]
    b = boundaries(markers)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    g = _grow_region(mesh, ffun, b, None, V)
    rv = _owned_facets(mesh, ffun, [b.rv_endo])
    vals = _ridge_values(V, ffun, b, rv)
    return {
        "grown": _facet_set(mesh, g.facets),
        "fraction": g.area_fraction,
        "seed": tuple(g.seed),
        "laplace": _facet_set(mesh, rv_septum(mesh, ffun, b)),
        "near": _facet_set(mesh, rv[np.abs(vals - 0.5) < 1e-6]),
    }


@pytest.mark.mpi
@pytest.mark.parametrize("name", ["biv_flat", "geo1"])
def test_same_facets_on_any_number_of_ranks(name, request):
    par = _run_both(request.getfixturevalue(name))
    ser = _run_both(request.getfixturevalue(name + "_serial"))
    # the grown region, facet for facet, and its numbers bit for bit
    assert par["grown"] == ser["grown"]
    assert (par["fraction"], par["seed"]) == (ser["fraction"], ser["seed"])
    # the Laplace septum: Krylov solves, so a facet within 1e-6 of 0.5 may flip (none measured)
    assert par["laplace"] ^ ser["laplace"] <= ser["near"] | par["near"]
