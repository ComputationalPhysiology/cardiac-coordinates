"""Our UVC against the results of Cobiveco's ``@uvc`` (Octave 8.4) on the same meshes, septum and
apex (scripts/uvc_reference/, docs/uvc.md). The ``@uvc`` results are the release asset
``test-data-v2`` (``uvc_reference`` fixture); nothing runs Octave here.

Every tolerance is set from the first comparison (2026-12-01): the measured value is in the
comment, with the margin (2 to 5 times). A looser bound than the measurement is stated as such;
the single-vertex outliers are bounded by count and by where they sit, not hidden by a loose
maximum. Serial only (the pinned meshes and the comparison are serial).

Where our result and ``@uvc``'s differ on purpose or by an arbitrary choice of ``@uvc``:

- rho at the apex vertex: ``@uvc`` gives the class 5 apex vertex no Dirichlet value in the RV
  (``computeTransmural``: the RV epicardium is class 2 only), we give it the epicardial value 1.
  geo1 1.0 against 0.84, biv_fine 1.0 against 1.06.
- rho at one vertex next to the septum on five CobivecoX patients (1.1 to 1.6 mean edge lengths
  from the septal surface, 1e-2 to 1e-1): the vertex is not on the surface (a filled vertex, or a
  vertex whose side differs by the solver noise); not traced further.
- z within 4 mean edge lengths of the apex (up to 9.3e-3): ``@uvc`` adds a table entry for a
  sample of 8.5e-17 where the Laplace solution is 0 at the apex band (Task 6 report; geo1).
- phi, junction fallback: when the junction curve is not one curve ``@uvc`` splits it by the plane
  through its point of lowest z Laplace; that value is 0 on the apex band, so the point is the
  first of several ties in ``@uvc``'s point order, ours the lowest canonical id. The plane, hence
  the anterior/posterior split and phi, differ. `APEX_TIE` has ``@uvc``'s choice for the meshes
  where this matters; with it phi agrees (they run with the choice forced).
- phi in the RV: the +-pi/2 sets of single vertices differ (``n_flips``), and phi moves by about
  1e-3 elsewhere in the RV; not traced further (a lap2 value within the solver noise of 0 is the
  likely cause).
"""

import hashlib

from mpi4py import MPI

import numpy as np
import pytest

from cardiac_coordinates import datasets
from cardiac_coordinates.compare import uvc_error_stats
from cardiac_coordinates.parallel import mean_edge_length
from cardiac_coordinates.uvc import compute, rotational

pytestmark = pytest.mark.slow

CASES = datasets.COBIVECOX_CASES
MESHES = ("geo1", "biv_fine", *CASES)
BANDS = ("[0h,0.25h)", "[0.25h,1h)", "[1h,2h)", "[2h,4h)", "[4h,inf)")

#: ``@uvc``'s point of lowest z Laplace on the junction curve (epicardial, endocardial), for the
#: meshes whose phi depends on it (the curve takes the fallback and the tie is not the same).
#: This documents a known difference from ``@uvc`` (Task 10 investigates it); the test forces the
#: point so that the rest of phi can be compared. `test_the_tie_difference_is_visible` guards that
#: the difference itself stays.
APEX_TIE = {
    "biv_fine": {"epi": (0.879950, 0.386826, -4.235677), "endo": (1.247298, 0.270362, -3.665390)},
    "CHD0033401": {
        "epi": (50.571243, 3.873653, -18.107785),
        "endo": (45.112633, 1.101680, -19.941923),
    },
    "CHD1055302": {"endo": (41.203241, 0.653709, -19.964727)},
    "CHD9100701": {"endo": (43.841674, -12.273022, -12.752431)},
}

#: z per mesh, measured 2026-12-01 (value after ``=``, then the bound, about 2 times; counts as
#: measured): ``n`` vertices above 1e-3 (every one of them within `Z_APEX_H` mean edge lengths of
#: the apex), ``max``.
Z_APEX_H = 4.5  # measured: at most 4.1 (CHD3667101), 2.8 (geo1), 2.6 (CHD4918401)
Z = {
    "geo1": dict(n=6, max=1.8e-2),  # n 6, max 8.7e-3
    "biv_fine": dict(n=0, max=1.2e-6),  # 0, 5.9e-7
    "CHD0017001": dict(n=0, max=2.5e-4),  # 0, 1.2e-4
    "CHD0033401": dict(n=0, max=1.5e-4),  # 0, 7.4e-5
    "CHD1055302": dict(n=0, max=4e-4),  # 0, 1.9e-4
    "CHD3568301": dict(n=0, max=7e-5),  # 0, 3.4e-5
    "CHD3667101": dict(n=4, max=1.3e-2),  # 4, 6.4e-3 (at the apex; 4.3e-3 and 2.5e-3 at 4.0 h)
    "CHD4918401": dict(n=3, max=1.9e-2),  # 3, 9.3e-3
    "CHD5287101": dict(n=0, max=6e-4),  # 0, 3.0e-4
    "CHD5762701": dict(n=0, max=9e-4),  # 0, 4.6e-4
    "CHD7552902": dict(n=0, max=2.5e-4),  # 0, 1.2e-4
    "CHD9100701": dict(n=0, max=1e-4),  # 0, 4.7e-5
}

#: rho per mesh: ``n`` vertices above 1e-2 (each at the apex vertex or within `RHO_SEPTUM_H` mean
#: edge lengths of the septum), ``max``.
RHO_SEPTUM_H = 1.3  # measured 0.8 to 1.2
RHO = {
    "geo1": dict(n=1, max=0.32),  # 1 at the apex vertex, 0.16
    "biv_fine": dict(n=1, max=0.12),  # 1 at the apex vertex, 6.1e-2
    "CHD0017001": dict(n=1, max=0.18),  # 1, 8.9e-2 (0.8 h)
    "CHD0033401": dict(n=0, max=3e-6),  # 0, 1.5e-6
    "CHD1055302": dict(n=0, max=6e-7),  # 0, 2.7e-7
    "CHD3568301": dict(n=2, max=0.06),  # 2, 2.9e-2 (1.2 h) and 1.0e-2 (0.8 h)
    "CHD3667101": dict(n=0, max=5e-5),  # 0, 2.4e-5
    "CHD4918401": dict(n=1, max=0.03),  # 1, 1.4e-2 (1.0 h)
    "CHD5287101": dict(n=1, max=0.05),  # 1, 2.5e-2 (1.0 h)
    "CHD5762701": dict(n=0, max=2.5e-6),  # 0, 1.2e-6
    "CHD7552902": dict(n=1, max=0.23),  # 1, 0.11 (0.9 h)
    "CHD9100701": dict(n=0, max=5e-5),  # 0, 2.5e-5
}

#: phi per mesh, measured (the value after ``#``, then the bound): ``lv_max``, ``lv_n`` (LV
#: vertices above 1e-2), ``rv_p99`` (RV), ``n_flips`` (vertices above 0.1, all RV but for the
#: ones in ``lv_flips``), ``flip_h`` (each of them within that many mean edge lengths of the
#: septum), ``max``. With `APEX_TIE` for the meshes in it.
PHI = {
    # geo1: lv max 3.0e-6, rv p99 3.3e-6, no flips
    "geo1": dict(lv_max=6e-6, lv_n=0, rv_p99=7e-6, n_flips=0, flip_h=0, max=7e-6),
    # biv_fine (with the tie): max 1.6e-6
    "biv_fine": dict(lv_max=3.2e-6, lv_n=0, rv_p99=2e-6, n_flips=0, flip_h=0, max=3.2e-6),
    # CHD0017001: lv max 4.2e-6, rv p99 7.5e-6, 1 flip (1.36, 0.8 h from the septum)
    "CHD0017001": dict(lv_max=9e-6, lv_n=0, rv_p99=1.5e-5, n_flips=1, flip_h=1.7, max=2.8),
    # CHD0033401 (with the tie): max 1.4e-5
    "CHD0033401": dict(lv_max=9e-6, lv_n=0, rv_p99=3e-5, n_flips=0, flip_h=0, max=3e-5),
    # CHD1055302 (with the tie): lv max 6.2e-7, rv p99 3.9e-6, 1 flip (0.47)
    "CHD1055302": dict(lv_max=1.3e-6, lv_n=0, rv_p99=8e-6, n_flips=1, flip_h=2.0, max=1.0),
    # CHD3568301: lv max 6.0e-6, rv p99 1.1e-2, 19 flips (max 1.5; up to 1.9 h)
    "CHD3568301": dict(lv_max=1.2e-5, lv_n=0, rv_p99=2.2e-2, n_flips=19, flip_h=3.8, max=3.0),
    # CHD3667101: lv max 4.9e-6, rv p99 5.0e-6, 1 flip (0.61, 0.9 h)
    "CHD3667101": dict(lv_max=1e-5, lv_n=0, rv_p99=1e-5, n_flips=1, flip_h=1.8, max=1.2),
    # CHD4918401: max 9.2e-6
    "CHD4918401": dict(lv_max=7.5e-6, lv_n=0, rv_p99=1.8e-5, n_flips=0, flip_h=0, max=1.8e-5),
    # CHD5287101: lv max 5.3e-6, rv p99 5.3e-4, 2 flips (3.14 at 3.5 h and 0.21 at 3.7 h)
    "CHD5287101": dict(lv_max=1.1e-5, lv_n=0, rv_p99=1.1e-3, n_flips=2, flip_h=7.5, max=3.15),
    # CHD5762701: max 1.0e-5
    "CHD5762701": dict(lv_max=6.5e-6, lv_n=0, rv_p99=2e-5, n_flips=0, flip_h=0, max=2e-5),
    # CHD7552902: max 1.1e-5
    "CHD7552902": dict(lv_max=2.7e-6, lv_n=0, rv_p99=2.2e-5, n_flips=0, flip_h=0, max=2.2e-5),
    # CHD9100701 (with the tie): lv max 1.6e-2 (one vertex above 1e-2; p99 8.1e-5), rv p99
    # 3.2e-3, 6 flips (max 3.1)
    "CHD9100701": dict(lv_max=3.2e-2, lv_n=1, rv_p99=6.4e-3, n_flips=6, flip_h=0.8, max=3.15),
}

_cache: dict = {}


def _mesh(name, request):
    """``(mesh, ffun, markers, apex)`` of a reference mesh: the inputs of ``@uvc``'s run (geo1:
    its own septum and apex; biv_fine: the pinned mesh; the patients: Cobiveco's surfaces)."""
    if name == "geo1":
        return request.getfixturevalue("geo1_uvc")
    if name == "biv_fine":
        mesh, ffun, markers = request.getfixturevalue("biv_fine_pinned_pair")[0]
        return mesh, ffun, markers, None
    from cardiac_coordinates.inputs import from_cobiveco_folder

    zip_path = request.getfixturevalue("reference_zip")
    folder = request.getfixturevalue("tmp_path_factory").mktemp(name)
    datasets.extract_case(zip_path, name, folder)
    return (*from_cobiveco_folder(folder / name, MPI.COMM_WORLD), None)


def _reference_file(name, mesh, folder, tmp):
    """A file of ``@uvc``'s point data for ``mesh`` (`reference_values` reads it): the asset has
    the values in the vertex order of the mesh the run used; the vertices are those of ``mesh``
    once their checksum agrees."""
    import pyvista

    data = np.load(folder / f"{name}.npz")
    x = np.ascontiguousarray(mesh.geometry.x, dtype=np.float64)
    assert hashlib.sha256(x.tobytes()).hexdigest() == str(data["points_sha256"]), (
        f"{name}: the vertices of the mesh differ from those of the @uvc run (order or values)"
    )
    grid = pyvista.PolyData(x)
    for k in ("tv", "tm", "ab", "rt"):
        grid.point_data[k] = data[k]
    path = tmp / f"{name}.vtp"
    grid.save(path)
    return path


def _forced_tie(monkeypatch, apexes, h):
    """Run `rotational._pca_split` with the point of lowest z Laplace ``@uvc`` chose (in the order
    epicardial, endocardial, for the curves that take the fallback): the production function with
    its ``start`` point; the curve has a point within 1e-3 h of it."""
    want = iter(apexes)
    original = rotational._pca_split

    def split(edges, ab, x, base_point):
        target = np.asarray(next(want))
        pts = np.unique(edges)
        gap = np.linalg.norm(x[pts] - target, axis=1).min()
        assert gap < 1e-3 * h, f"@uvc's point is {gap / h:.2g} h from the curve"
        return original(edges, ab, x, base_point, start=target)

    monkeypatch.setattr(rotational, "_pca_split", split)


def _ours(name, request, monkeypatch=None):
    mesh, ffun, markers, apex = _mesh(name, request)
    if monkeypatch is not None and name in APEX_TIE:
        tie = APEX_TIE[name]
        _forced_tie(
            monkeypatch, [tie[c] for c in ("epi", "endo") if c in tie], mean_edge_length(mesh)
        )
    return mesh, compute(mesh, ffun, markers, apex=apex)


@pytest.fixture(scope="module")
def stats(uvc_reference, request, tmp_path_factory):
    """``name -> uvc_error_stats`` against the asset, computed once per mesh (with `APEX_TIE`)."""
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("serial comparison")
    tmp = tmp_path_factory.mktemp("uvc_reference_files")

    def get(name):
        if name not in _cache:
            with pytest.MonkeyPatch.context() as m:
                mesh, ours = _ours(name, request, m)
            ref = _reference_file(name, mesh, uvc_reference, tmp)
            _cache[name] = uvc_error_stats(ours, ref, mean_edge_length(mesh))
        return _cache[name]

    return get


@pytest.mark.parametrize("name", MESHES)
def test_nu_is_the_same(stats, name):
    """The LV/RV split is identical: no vertex on the other side (measured 0 on all 12)."""
    assert stats(name)["nu_mismatch"] == 0


@pytest.mark.parametrize("name", MESHES)
def test_z_bulk(stats, name):
    """z: per band of the distance to the septum, the median and the 95th percentile.

    Measured over the 12 meshes (worst): median 2.9e-6 (CHD7552902, [4h,inf)) against 1e-5;
    p95 2.3e-5 (geo1, [1h,2h)) against 1e-4; all-vertex p99 3.4e-4 (CHD5762701) against 1e-3. The
    medians are the Krylov tolerance of ``@uvc`` (1e-8) and the fast-marching table; the p99 is
    ``@uvc``'s barycentric re-location dropping one geodesic point (Task 6)."""
    z = stats(name)["z"]
    for band in BANDS:
        b = z["bands"][band]
        assert b["median"] <= 1e-5, (band, b["median"])
        assert b["p95"] <= 1e-4, (band, b["p95"])
    assert z["all"]["p99"] <= 1e-3, z["all"]["p99"]
    assert z["n_nan"] <= 10  # @uvc's NaN outside its table (measured 0 to 6): ours is clamped


@pytest.mark.parametrize("name", MESHES)
def test_z_outliers(stats, name):
    """z: per mesh the number of vertices above 1e-3 and the maximum (`Z`); every such vertex is
    within `Z_APEX_H` mean edge lengths of the apex (``@uvc``'s table entry from 8.5e-17 at the
    apex band, Task 6; on CHD3667101 two vertices at 4.0 and 4.1 h of 4.3e-3 and 2.5e-3)."""
    z = stats(name)["z"]
    tol = Z[name]
    assert z["n_above"]["0.001"] <= tol["n"], z["n_above"]
    assert z["all"]["max"] <= tol["max"], z["all"]
    for v in z["outliers"]:
        assert v["distance_apex_h"] <= Z_APEX_H, v


@pytest.mark.parametrize("name", MESHES)
def test_rho_bulk(stats, name):
    """rho: per band of the distance to the septum, the median and 95th percentile; and the
    maximum beyond 4 mean edge lengths of the septum.

    Measured (worst): median 1.5e-8 (CHD7552902, [1h,2h)) against 1e-7; p95 1.9e-7 (CHD7552902,
    [2h,4h)) against 1e-6; the maximum beyond 4h 1.2e-6 (CHD5287101) against 1e-5. Away from the
    septum and the apex vertex rho agrees to the solver tolerance."""
    r = stats(name)["rho"]
    for band in BANDS:
        b = r["bands"][band]
        assert b["median"] <= 1e-7, (band, b["median"])
        assert b["p95"] <= 1e-6, (band, b["p95"])
    assert r["bands"]["[4h,inf)"]["max"] <= 1e-5


@pytest.mark.parametrize("name", MESHES)
def test_rho_outliers(stats, name):
    """rho: per mesh the number of vertices above 1e-2 and the maximum (`RHO`); each such vertex
    is the apex vertex (``@uvc`` leaves it free in the RV) or within `RHO_SEPTUM_H` mean edge
    lengths of the septum (not traced further, see the module docstring)."""
    r = stats(name)["rho"]
    tol = RHO[name]
    assert r["n_above"]["0.01"] <= tol["n"], r["n_above"]
    assert r["all"]["max"] <= tol["max"], r["all"]
    for v in r["outliers"]:
        assert v["distance_apex_h"] < 0.25 or v["distance_septum_h"] <= RHO_SEPTUM_H, v


@pytest.mark.parametrize("name", MESHES)
def test_phi(stats, name):
    """phi against ``@uvc`` (the angle difference); the bounds per mesh are in `PHI`."""
    s = stats(name)
    tol = PHI[name]
    assert s["phi_lv"]["all"]["max"] <= tol["lv_max"], s["phi_lv"]["all"]
    assert s["phi_lv"]["n_above"]["0.01"] <= tol["lv_n"], s["phi_lv"]["n_above"]
    assert s["phi_rv"]["all"]["p99"] <= tol["rv_p99"], s["phi_rv"]["all"]
    assert s["phi"]["n_above"]["0.1"] <= tol["n_flips"], s["phi"]["n_above"]
    assert s["phi"]["all"]["max"] <= tol["max"], s["phi"]["all"]
    if tol["n_flips"] == 0:  # the meshes that agree everywhere: the same bound on every band
        for band in BANDS:
            assert s["phi"]["bands"][band]["max"] <= tol["max"], band


@pytest.mark.parametrize("name", MESHES)
def test_phi_flips_sit_at_the_septum(stats, name):
    """Every vertex with a phi error above 0.1 is next to the septum (within ``flip_h`` of `PHI`
    mean edge lengths; measured 0 to 3.7 h)."""
    s = stats(name)["phi"]
    assert len(s["outliers"]) == s["n_above"]["0.1"]  # all are listed (at most 50)
    far = [round(v["distance_septum_h"], 1) for v in s["outliers"]]
    assert max(far, default=0) <= PHI[name]["flip_h"], far


def test_the_tie_difference_is_visible(uvc_reference, request, tmp_path):
    """Without `APEX_TIE`'s point, phi on biv_fine differs from ``@uvc``'s by a lot (measured:
    max 3.1, 1625 vertices above 0.1 of 4553): the documented difference stays visible, so a
    change in either code's choice is noticed (loose bounds: max above 1, at least 500)."""
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("serial comparison")
    mesh, ours = _ours("biv_fine", request)
    ref = _reference_file("biv_fine", mesh, uvc_reference, tmp_path)
    s = uvc_error_stats(ours, ref, mean_edge_length(mesh))["phi"]
    assert s["all"]["max"] > 1.0 and s["n_above"]["0.1"] >= 500, s["n_above"]


def test_asset_holds_every_mesh(uvc_reference):
    assert sorted(p.stem for p in uvc_reference.glob("*.npz")) == sorted(MESHES)


def test_ukb_mean_is_out_of_reach(request):
    """The UKB mean shape (5 mm, about 3600 vertices) has no UVC from either code: ``compute``
    raises a clear ValueError from the rotational step, and ``@uvc`` fails on the same inputs
    (``normalVec(_,0)`` in its junction fallback). The mesh has 138 vertices that are not on the
    surface, so the junction curves have too few points. The mesh is not the same on every
    generation (gmsh): the run of docs/results/uvc_reference.json gave "fewer than 3 points for a
    PCA plane", another "the apical line does not cut the first zero surface in two"; both are
    this limit. Revisit when the valve variant (Task 11) or a finer mesh changes it."""
    mesh, ffun, markers = request.getfixturevalue("ukb_mean")
    with pytest.raises(ValueError, match="UVC rotational"):
        compute(mesh, ffun, markers)
