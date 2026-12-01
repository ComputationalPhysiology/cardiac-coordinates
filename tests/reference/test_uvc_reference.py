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

import numpy as np
from mpi4py import MPI

import pytest

from cardiac_coordinates import datasets
from cardiac_coordinates.compare import uvc_error_stats
from cardiac_coordinates.parallel import mean_edge_length
from cardiac_coordinates.uvc import compute
from cardiac_coordinates.uvc import rotational

pytestmark = pytest.mark.slow

CASES = datasets.COBIVECOX_CASES
MESHES = ("geo1", "biv_fine", *CASES)
BANDS = ("[0h,0.25h)", "[0.25h,1h)", "[1h,2h)", "[2h,4h)", "[4h,inf)")

#: ``@uvc``'s point of lowest z Laplace on the junction curve (epicardial, endocardial), for the
#: meshes whose phi depends on it (the curve takes the fallback and the tie is not the same)
APEX_TIE = {
    "biv_fine": {"epi": (0.879950, 0.386826, -4.235677), "endo": (1.247298, 0.270362, -3.665390)},
    "CHD0033401": {"epi": (50.571243, 3.873653, -18.107785), "endo": (45.112633, 1.101680, -19.941923)},
    "CHD1055302": {"endo": (41.203241, 0.653709, -19.964727)},
    "CHD9100701": {"endo": (43.841674, -12.273022, -12.752431)},
}

#: phi per mesh, measured (the value after ``=``, then the bound):
#: ``lv_max``, ``lv_p99`` (LV vertices), ``rv_p99`` (RV), ``n_flips`` (vertices with an error above
#: 0.1, all RV but for ``lv_flips``), ``max``. With `APEX_TIE` for the meshes in it.
PHI = {
    # geo1: lv max 3.0e-6, rv p99 3.3e-6, no flips
    "geo1": dict(lv_max=1e-5, rv_p99=1e-5, n_flips=0, max=1e-5),
    # biv_fine (with the tie): max 1.6e-6
    "biv_fine": dict(lv_max=1e-5, rv_p99=1e-5, n_flips=0, max=1e-5),
    # CHD0017001: lv max 4.2e-6, rv p99 7.5e-6, 1 flip (1.36, 0.8 h from the septum)
    "CHD0017001": dict(lv_max=1e-5, rv_p99=2e-5, n_flips=2, max=2.0),
    # CHD0033401 (with the tie): max 1.4e-5 (the RV solve of phi falls back to MUMPS here)
    "CHD0033401": dict(lv_max=1e-5, rv_p99=3e-5, n_flips=0, max=3e-5),
    # CHD1055302 (with the tie): lv max 6.2e-7, rv p99 3.9e-6, 1 flip (0.47)
    "CHD1055302": dict(lv_max=1e-5, rv_p99=1e-5, n_flips=2, max=1.0),
    # CHD3568301: lv max 6.0e-6, rv p99 1.1e-2, 19 flips (max 1.5)
    "CHD3568301": dict(lv_max=2e-5, rv_p99=3e-2, n_flips=30, max=3.2),
    # CHD3667101: lv max 4.9e-6, rv p99 5.0e-6, 1 flip (0.61)
    "CHD3667101": dict(lv_max=1e-5, rv_p99=1e-5, n_flips=2, max=1.5),
    # CHD4918401: max 9.2e-6
    "CHD4918401": dict(lv_max=1e-5, rv_p99=2e-5, n_flips=0, max=2e-5),
    # CHD5287101: lv max 5.3e-6, rv p99 5.3e-4, 2 flips (max 3.1: a vertex on the +-pi seam
    # side of the other +-pi/2 set)
    "CHD5287101": dict(lv_max=2e-5, rv_p99=2e-3, n_flips=3, max=3.2),
    # CHD5762701: max 1.0e-5
    "CHD5762701": dict(lv_max=1e-5, rv_p99=2e-5, n_flips=0, max=2e-5),
    # CHD7552902: max 1.1e-5
    "CHD7552902": dict(lv_max=1e-5, rv_p99=2e-5, n_flips=0, max=2e-5),
    # CHD9100701 (with the tie): lv max 1.6e-2 (p99 8.1e-5, 1 LV vertex above 1e-2), rv p99 3.2e-3,
    # 6 flips (max 3.1)
    "CHD9100701": dict(lv_max=4e-2, rv_p99=1e-2, n_flips=9, max=3.2),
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


def _forced_tie(monkeypatch, apexes):
    """Run `rotational._pca_split` with the point of lowest z Laplace ``@uvc`` chose (in the order
    epicardial, endocardial, for the curves that take the fallback), the nearest point of the
    curve to it."""
    want = iter(apexes)

    def split(edges, ab, x, base_point):
        pts = np.unique(edges)
        target = np.asarray(next(want))
        apex = x[pts[np.argmin(np.linalg.norm(x[pts] - target, axis=1))]]
        normal = np.cross(apex - base_point, rotational._pca_normal(x[pts]))
        normal = normal / np.linalg.norm(normal)
        d = np.full(x.shape[0], np.nan)
        d[pts] = (x[pts] - apex) @ normal
        return (
            np.unique(rotational._all_in(edges, d <= 0.0)),
            np.unique(rotational._all_in(edges, d >= 0.0)),
        )

    monkeypatch.setattr(rotational, "_pca_split", split)


@pytest.fixture(scope="module")
def stats(uvc_reference, request, monkeypatch_module):
    """``name -> (our UVC, uvc_error_stats against the asset)``, computed once per mesh."""
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("serial comparison")

    def get(name):
        if name not in _cache:
            mesh, ffun, markers, apex = _mesh(name, request)
            if name in APEX_TIE:
                tie = APEX_TIE[name]
                with monkeypatch_module.context() as m:
                    _forced_tie(m, [tie[c] for c in ("epi", "endo") if c in tie])
                    ours = compute(mesh, ffun, markers, apex=apex)
            else:
                ours = compute(mesh, ffun, markers, apex=apex)
            _cache[name] = (
                ours,
                uvc_error_stats(ours, uvc_reference / f"{name}.vtu", mean_edge_length(mesh)),
            )
        return _cache[name]

    return get


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.mark.parametrize("name", MESHES)
def test_nu_is_the_same(stats, name):
    """The LV/RV split is identical: no vertex on the other side (measured 0 on all 12)."""
    assert stats(name)[1]["nu_mismatch"] == 0


@pytest.mark.parametrize("name", MESHES)
def test_z_bulk(stats, name):
    """z: per band of the distance to the septum, the median and the 95th percentile.

    Measured over the 12 meshes (worst): median 2.9e-6 (CHD7552902, [4h,inf)) against 1e-5;
    p95 2.3e-5 (geo1, [1h,2h)) against 1e-4; all-vertex p99 3.4e-4 (CHD5762701) against 1e-3. The
    medians are the Krylov tolerance of ``@uvc`` (1e-8) and the fast-marching table; the p99 is
    ``@uvc``'s barycentric re-location dropping one geodesic point (Task 6)."""
    z = stats(name)[1]["z"]
    for band in BANDS:
        b = z["bands"][band]
        assert b["median"] <= 1e-5, (band, b["median"])
        assert b["p95"] <= 1e-4, (band, b["p95"])
    assert z["all"]["p99"] <= 1e-3, z["all"]["p99"]
    assert z["n_nan"] <= 10  # @uvc's NaN outside its table (measured 0 to 6): ours is clamped


@pytest.mark.parametrize("name", MESHES)
def test_z_outliers(stats, name):
    """z: the few vertices above 1e-3 lie at the apex.

    Measured: at most 6 vertices above 1e-3 (geo1; CHD3667101 4, CHD4918401 3, the others 0), none
    above 1e-2, the maximum 9.3e-3 (CHD4918401), 8.7e-3 (geo1), 6.4e-3 (CHD3667101); bounds 10,
    0 and 2e-2. The maximum sits within 2.6 mean edge lengths of the apex (CHD3667101: on it)
    when it is above 1e-3; it is below 5e-4 elsewhere (bound 1e-3 beyond 4h of the apex, except
    CHD3667101's 2.5e-3 at 4h or more: bound 5e-3)."""
    z = stats(name)[1]["z"]
    assert z["n_above"]["0.001"] <= 10, z["n_above"]
    assert z["n_above"]["0.01"] == 0
    assert z["all"]["max"] <= 2e-2
    if z["all"]["max"] > 1e-3:
        assert z["max_at"]["distance_apex_h"] <= 3.0, z["max_at"]
    far = z["apex_bands"]["[4h,inf)"]["max"]
    assert far <= (5e-3 if name == "CHD3667101" else 1e-3), far


@pytest.mark.parametrize("name", MESHES)
def test_rho_bulk(stats, name):
    """rho: per band of the distance to the septum, the median and 95th percentile; and the
    maximum beyond 4 mean edge lengths of the septum.

    Measured (worst): median 1.5e-8 (CHD7552902, [1h,2h)) against 1e-7; p95 1.9e-7 (CHD7552902,
    [2h,4h)) against 1e-6; the maximum beyond 4h 1.2e-6 (CHD5287101) against 1e-5. Away from the
    septum and the apex vertex rho agrees to the solver tolerance."""
    r = stats(name)[1]["rho"]
    for band in BANDS:
        b = r["bands"][band]
        assert b["median"] <= 1e-7, (band, b["median"])
        assert b["p95"] <= 1e-6, (band, b["p95"])
    assert r["bands"]["[4h,inf)"]["max"] <= 1e-5


@pytest.mark.parametrize("name", MESHES)
def test_rho_outliers(stats, name):
    """rho: at most 2 vertices above 1e-2, one above 1e-1; each at the apex vertex or within 1.7
    mean edge lengths of the septum.

    Measured: 2 above 1e-2 (CHD3568301), 1 above 1e-1 (geo1 0.16 at the apex vertex, CHD7552902
    0.11 at 0.9 h from the septum), all others at most 1 above 1e-2; the maximum sits at the apex
    vertex (geo1, biv_fine) or 0.8 to 1.2 h from the septum (the patients). Bounds 2, 1 and 0.2
    (the maximum, measured 0.16). See the module docstring for the causes."""
    r = stats(name)[1]["rho"]
    assert r["n_above"]["0.01"] <= 2, r["n_above"]
    assert r["n_above"]["0.1"] <= 1, r["n_above"]
    assert r["all"]["max"] <= 0.2
    if r["all"]["max"] > 1e-2:
        at = r["max_at"]
        assert at["distance_apex_h"] < 0.25 or at["distance_septum_h"] < 1.7, at


@pytest.mark.parametrize("name", MESHES)
def test_phi(stats, name):
    """phi against ``@uvc`` (the angle difference); the bounds per mesh are in `PHI`."""
    s = stats(name)[1]
    tol = PHI[name]
    assert s["phi_lv"]["all"]["max"] <= tol["lv_max"], s["phi_lv"]["all"]
    assert s["phi_rv"]["all"]["p99"] <= tol["rv_p99"], s["phi_rv"]["all"]
    assert s["phi"]["n_above"]["0.1"] <= tol["n_flips"], s["phi"]["n_above"]
    assert s["phi"]["all"]["max"] <= tol["max"], s["phi"]["all"]
    if tol["n_flips"] == 0:  # the meshes that agree everywhere: the same bound on every band
        for band in BANDS:
            assert s["phi"]["bands"][band]["max"] <= tol["max"], band


@pytest.mark.parametrize("name", [m for m in MESHES if m not in APEX_TIE])
def test_phi_flips_sit_at_the_septum(stats, name):
    """A vertex with a phi error above 0.1 is a vertex of the RV +-pi/2 sets: next to the septum
    (measured 0.8 to 5.1 mean edge lengths, bound 6)."""
    s = stats(name)[1]
    if s["phi"]["n_above"]["0.1"]:
        assert s["phi"]["max_at"]["distance_septum_h"] <= 6.0, s["phi"]["max_at"]


def test_asset_holds_every_mesh(uvc_reference):
    assert sorted(p.stem for p in uvc_reference.glob("*.vtu")) == sorted(MESHES)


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
