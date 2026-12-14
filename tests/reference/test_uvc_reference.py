"""Our UVC against the results of Cobiveco's ``@uvc`` (Octave 8.4) on the same meshes, septum and
apex (scripts/uvc_reference/, docs/uvc.md). The ``@uvc`` results are the release asset
``test-data-v2`` (``uvc_reference`` fixture); nothing runs Octave here.

Every tolerance is set from the comparison (2026-12-01, re-baselined 2026-12-02 for the defaults
the author decided, docs/differences.md): the measured value is in the comment, with the margin
(about 2 times). A looser bound than the measurement is stated as such; the single-vertex
outliers are bounded by count and by where they sit, not hidden by a loose maximum. Serial only
(the pinned meshes and the comparison are serial).

Two runs per mesh. The *default* run is what ``compute`` does: z from one front (the true
distance, 0.0086 at most from ``@uvc``'s in z, up to 0.0117 on one vertex), and a junction curve
in two large pieces split into them (``@uvc`` takes its PCA plane; phi differs from it where the
two cuts differ: biv_fine and CHD5287101). The *``@uvc``* run switches both off (``z_fronts=
"per_source"``, ``rotational._two_pieces`` off) and forces ``@uvc``'s point of lowest z Laplace
on the curves where it breaks a tie (`APEX_TIE`): everything else then agrees with ``@uvc`` as
tightly as before. The default run's phi bound on the other ten meshes, and rho and nu, are the
same as in the ``@uvc`` run. In the default run `DEFAULT_TIE` is still forced on the two meshes
whose endocardial curve still takes the PCA plane and is tie-sensitive (test-only: ``compute``
takes the lowest canonical id, no partition-independent rule reproduces ``@uvc``'s VTK cell
order); `test_the_tie_difference_is_visible` guards the difference.

Where our result and ``@uvc``'s differ on purpose or by an arbitrary choice of ``@uvc``:

- z, one front: the shortest distance to the base instead of ``@uvc``'s one front per base
  vertex; a smooth difference of 1e-4 to 3e-3 in the bulk, at most 0.0086 (1.17e-2 at one vertex
  of CHD4918401, 2.6 mean edge lengths from the apex).
- phi, two pieces: the junction curve cut into its two large pieces (anterior, posterior), not
  by ``@uvc``'s PCA plane (biv_fine 2014 vertices above 0.1, CHD5287101 1089; identical to
  ``@uvc`` on CHD0033401 and CHD4918401).
- rho at the apex vertex: ``@uvc`` gives the class 5 apex vertex no Dirichlet value in the RV
  (``computeTransmural``: the RV epicardium is class 2 only), we give it the epicardial value 1.
  geo1 1.0 against 0.84, biv_fine 1.0 against 1.06.
- rho at one vertex next to the septum on five CobivecoX patients (1.1 to 1.6 mean edge lengths
  from the septal surface, 1e-2 to 1e-1): equal-distance ties in the nearest-vertex fill (7 of 7
  traced, Task 10 report).
- z within 4 mean edge lengths of the apex (up to 9.3e-3 in the ``@uvc`` run): ``@uvc`` adds a
  table entry for a sample of 8.5e-17 where the Laplace solution is 0 at the apex band.
- phi, junction fallback: when the junction curve stays in several pieces without two large ones
  ``@uvc`` splits it by the plane through its point of lowest z Laplace; that value is 0 on the
  apex band, so the point is the first of several ties in ``@uvc``'s point order, ours the lowest
  canonical id (`APEX_TIE`, `DEFAULT_TIE`).
- phi in the RV: the +-pi/2 sets of single vertices differ (``n_flips``), and phi moves by about
  1e-3 elsewhere in the RV (4 of 23 are the equal-distance fill ties, the others are not traced).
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
#: meshes whose phi depends on it when the curve takes the PCA plane (the tie is not the same).
#: Used by the ``@uvc`` run, which also switches the two-pieces rule off (so these curves take the
#: PCA plane as in ``@uvc``); it documents a known, arbitrary difference from ``@uvc``.
APEX_TIE = {
    "biv_fine": {"epi": (0.879950, 0.386826, -4.235677), "endo": (1.247298, 0.270362, -3.665390)},
    "CHD0033401": {
        "epi": (50.571243, 3.873653, -18.107785),
        "endo": (45.112633, 1.101680, -19.941923),
    },
    "CHD1055302": {"endo": (41.203241, 0.653709, -19.964727)},
    "CHD9100701": {"endo": (43.841674, -12.273022, -12.752431)},
}

#: The default run still takes the PCA plane for these curves (not two large pieces) and the
#: tie matters: ``@uvc``'s point is forced (test-only). Other meshes' PCA curves (CHD0033401's
#: endocardial one included, measured identical) do not need it.
DEFAULT_TIE = {
    "CHD1055302": {"endo": APEX_TIE["CHD1055302"]["endo"]},
    "CHD9100701": {"endo": APEX_TIE["CHD9100701"]["endo"]},
}

#: z of the default run (one front) against ``@uvc`` (one front per base vertex), measured
#: 2026-12-02: per mesh the bound (about 2 times) on ``max`` and on the 99th percentile ``p99``,
#: and ``n`` vertices above 1e-2 (the single one is on CHD4918401, 2.6 mean edge lengths from the
#: apex). The difference is smooth (the geodesic length differs, so z is rescaled): median 1e-4
#: to 3e-3, never above 0.0086 but at that vertex.
Z_DEFAULT = {
    "geo1": dict(n=0, max=1.5e-2, p99=1e-2),  # 0, 7.6e-3, 4.8e-3
    "biv_fine": dict(n=0, max=6e-3, p99=5.2e-3),  # 0, 3.0e-3, 2.6e-3
    "CHD0017001": dict(n=0, max=5e-4, p99=4.6e-4),  # 0, 2.4e-4, 2.3e-4
    "CHD0033401": dict(n=0, max=1.8e-2, p99=5.6e-3),  # 0, 8.6e-3, 2.8e-3
    "CHD1055302": dict(n=0, max=2.7e-3, p99=2.6e-3),  # 0, 1.3e-3, 1.3e-3
    "CHD3568301": dict(n=0, max=1.3e-3, p99=1.1e-3),  # 0, 6.4e-4, 5.5e-4
    "CHD3667101": dict(n=0, max=1.2e-2, p99=6.2e-3),  # 0, 5.8e-3, 3.1e-3
    "CHD4918401": dict(n=1, max=2.4e-2, p99=8.3e-3),  # 1 (1.17e-2), 1.17e-2, 4.1e-3
    "CHD5287101": dict(n=0, max=8e-3, p99=8e-3),  # 0, 4.0e-3, 4.0e-3
    "CHD5762701": dict(n=0, max=2.8e-3, p99=2.7e-3),  # 0, 1.4e-3, 1.3e-3
    "CHD7552902": dict(n=0, max=2.6e-3, p99=2.4e-3),  # 0, 1.3e-3, 1.2e-3
    "CHD9100701": dict(n=0, max=8.4e-3, p99=8.3e-3),  # 0, 4.2e-3, 4.1e-3
}

#: z per mesh in the ``@uvc`` run, measured 2026-12-01 (value after ``=``, then the bound, about
#: 2 times; counts as measured): ``n`` vertices above 1e-3 (every one of them within `Z_APEX_H`
#: mean edge lengths of the apex), ``max``.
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
    "biv_fine": dict(n=0, max=1.1e-6),  # 0, 5.1e-7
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

#: phi per mesh in the ``@uvc`` run, measured (the value after ``#``, then the bound):
#: ``lv_max``, ``lv_n`` (LV vertices above 1e-2), ``rv_p99`` (RV), ``n_flips`` (vertices above
#: 0.1, all RV but for the
#: ones in ``lv_flips``), ``flip_h`` (each of them within that many mean edge lengths of the
#: septum), ``max``. With `APEX_TIE` for the meshes in it.
PHI_UVC = {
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
    # CHD3568301: lv max 6.0e-6, rv p99 1.1e-2, 19 flips (max 1.5; up to 2.3 h)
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

#: phi of the default run: as the ``@uvc`` run but where the two-pieces rule changes the split
#: (biv_fine, CHD5287101: not a few vertices but the sector between the two cuts, so the bounds
#: are counts about 2 times the measurement and the vertices are not at the septum), and with
#: `DEFAULT_TIE` only.
PHI = {
    **PHI_UVC,
    # biv_fine: lv max 3.14 (n 2624 above 1e-2), rv p99 2.4e-2, 2014 above 0.1 (up to 3.3 h)
    "biv_fine": dict(lv_max=3.15, lv_n=5300, rv_p99=4.8e-2, n_flips=4100, flip_h=6.6, max=3.15),
    # CHD5287101: lv max 3.14 (n 11411), rv p99 6.5e-2, 1089 above 0.1 (up to 10.2 h)
    "CHD5287101": dict(lv_max=3.15, lv_n=23000, rv_p99=0.13, n_flips=2200, flip_h=20.5, max=3.15),
}
#: the meshes whose default phi differs from ``@uvc``'s over a region (item 8, two pieces)
PIECES_MESHES = ("biv_fine", "CHD5287101")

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
    """A file of ``@uvc``'s point data for ``mesh`` (`reference_values` reads it and matches its
    points to the mesh's vertices by position). The asset holds the values with the vertices of
    the mesh the run used (``points``), so the vertex order of this DOLFINx does not matter. An
    older asset without ``points`` holds them in the vertex order of the run's DOLFINx only: then
    the vertices are those of ``mesh`` once their checksum agrees."""
    import pyvista

    data = np.load(folder / f"{name}.npz")
    if "points" in data:
        x = np.asarray(data["points"], dtype=np.float64)
    else:
        x = np.ascontiguousarray(mesh.geometry.x, dtype=np.float64)
        assert hashlib.sha256(x.tobytes()).hexdigest() == str(data["points_sha256"]), (
            f"{name}: the vertices of the mesh differ from those of the @uvc run (order or "
            "values), and the asset has no points to match them by position: repack it "
            "(scripts/uvc_reference/compare_all.py --pack-only)"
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


def _ours(name, request, mode, monkeypatch):
    """Our UVC of a mesh: ``mode`` ``"default"`` (``compute`` as it is, `DEFAULT_TIE` forced) or
    ``"uvc"`` (``@uvc``'s fronts and PCA split, `APEX_TIE` forced)."""
    mesh, ffun, markers, apex = _mesh(name, request)
    h = mean_edge_length(mesh)
    options = {}
    if mode == "uvc":
        options["z_fronts"] = "per_source"
        monkeypatch.setattr(rotational, "_two_pieces", lambda *a, **k: None)
        ties = APEX_TIE
    elif mode == "default":
        ties = DEFAULT_TIE
    elif mode is None:  # no forcing at all
        ties = {}
    else:
        raise ValueError(f"unknown mode {mode}")
    if name in ties:
        _forced_tie(monkeypatch, [ties[name][c] for c in ("epi", "endo") if c in ties[name]], h)
    return mesh, compute(mesh, ffun, markers, apex=apex, bridges=(), **options)


def _stats_fixture(mode):
    def fixture(uvc_reference, request, tmp_path_factory):
        if MPI.COMM_WORLD.size > 1:
            pytest.skip("serial comparison")
        tmp = tmp_path_factory.mktemp("uvc_reference_files")

        def get(name):
            # a failure is kept too: the ten tests of a mesh then fail at once, not each after
            # computing the UVC again
            if (mode, name) not in _cache:
                try:
                    with pytest.MonkeyPatch.context() as m:
                        mesh, ours = _ours(name, request, mode, m)
                    ref = _reference_file(name, mesh, uvc_reference, tmp)
                    _cache[mode, name] = uvc_error_stats(ours, ref, mean_edge_length(mesh))
                except Exception as e:
                    _cache[mode, name] = e
            result = _cache[mode, name]
            if isinstance(result, Exception):
                raise result
            return result

        return get

    return pytest.fixture(scope="module")(fixture)


#: ``name -> uvc_error_stats`` against the asset, computed once per mesh: the default run, and the
#: run with ``@uvc``'s choices (see the module docstring)
stats = _stats_fixture("default")
uvc_stats = _stats_fixture("uvc")


@pytest.mark.parametrize("name", MESHES)
def test_nu_is_the_same(stats, name):
    """The LV/RV split is identical: no vertex on the other side (measured 0 on all 12)."""
    assert stats(name)["nu_mismatch"] == 0


@pytest.mark.parametrize("name", MESHES)
def test_z_bulk_as_uvc(uvc_stats, name):
    """z with ``@uvc``'s fronts: per band of the distance to the septum, the median and the 95th
    percentile.

    Measured over the 12 meshes (worst): median 2.9e-6 (CHD7552902, [4h,inf)) against 1e-5;
    p95 2.3e-5 (geo1, [1h,2h)) against 1e-4; all-vertex p99 3.4e-4 (CHD5762701) against 1e-3. The
    medians are the Krylov tolerance of ``@uvc`` (1e-8) and the fast-marching table; the p99 is
    ``@uvc``'s barycentric re-location dropping one geodesic point (Task 6)."""
    z = uvc_stats(name)["z"]
    for band in BANDS:
        b = z["bands"][band]
        assert b["median"] <= 1e-5, (band, b["median"])
        assert b["p95"] <= 1e-4, (band, b["p95"])
    assert z["all"]["p99"] <= 1e-3, z["all"]["p99"]
    assert z["n_nan"] <= 10  # @uvc's NaN outside its table (measured 0 to 6): ours is clamped


@pytest.mark.parametrize("name", MESHES)
def test_z_outliers_as_uvc(uvc_stats, name):
    """z with ``@uvc``'s fronts: per mesh the number of vertices above 1e-3 and the maximum (`Z`);
    every such vertex is within `Z_APEX_H` mean edge lengths of the apex (``@uvc``'s table entry
    from 8.5e-17 at the apex band, Task 6; on CHD3667101 two vertices at 4.0 and 4.1 h of 4.3e-3
    and 2.5e-3)."""
    z = uvc_stats(name)["z"]
    tol = Z[name]
    assert z["n_above"]["0.001"] <= tol["n"], z["n_above"]
    assert z["all"]["max"] <= tol["max"], z["all"]
    for v in z["outliers"]:
        assert v["distance_apex_h"] <= Z_APEX_H, v


@pytest.mark.parametrize("name", MESHES)
def test_z_single_front_against_uvc(stats, name):
    """z of the default run (the true distance) against ``@uvc``'s (`Z_DEFAULT`): the maximum, the
    99th percentile and the number of vertices above 1e-2 (the one is on CHD4918401, within
    `Z_APEX_H` mean edge lengths of the apex). The difference is smooth, so no further location."""
    z = stats(name)["z"]
    tol = Z_DEFAULT[name]
    assert z["all"]["max"] <= tol["max"], z["all"]
    assert z["all"]["p99"] <= tol["p99"], z["all"]
    assert z["n_above"]["0.01"] <= tol["n"], z["n_above"]
    for v in z["outliers"]:
        if v["error"] > 1e-2:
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
def test_rho_excursions(stats, name):
    """rho leaves [0, 1] by the same amount in both codes before ours is clipped: to 1.3e-9 on the
    ten patients (0.0015 to 0.28), 0 on geo1. On biv_fine only ``@uvc`` does, above 1 at the apex
    vertex, which it leaves free in the RV (0.061), so there only the excursion below 0 is
    compared. This keeps the clipping from hiding a difference."""
    s = stats(name)
    theirs = s["rho_clipped_uvc_below" if name == "biv_fine" else "rho_clipped_uvc"]
    assert abs(s["rho_clipped"] - theirs) <= 1e-7, (s["rho_clipped"], theirs)


@pytest.mark.parametrize("name", MESHES)
def test_rho_outliers(stats, name):
    """rho: per mesh the number of vertices above 1e-2 and the maximum (`RHO`); each such vertex
    is the apex vertex (``@uvc`` leaves it free in the RV) or within `RHO_SEPTUM_H` mean edge
    lengths of the septum (equal-distance ties in the fill, see the module docstring)."""
    r = stats(name)["rho"]
    tol = RHO[name]
    assert r["n_above"]["0.01"] <= tol["n"], r["n_above"]
    assert r["all"]["max"] <= tol["max"], r["all"]
    for v in r["outliers"]:
        assert v["distance_apex_h"] < 0.25 or v["distance_septum_h"] <= RHO_SEPTUM_H, v


def _check_phi(s, tol):
    assert s["phi_lv"]["all"]["max"] <= tol["lv_max"], s["phi_lv"]["all"]
    assert s["phi_lv"]["n_above"]["0.01"] <= tol["lv_n"], s["phi_lv"]["n_above"]
    assert s["phi_rv"]["all"]["p99"] <= tol["rv_p99"], s["phi_rv"]["all"]
    assert s["phi"]["n_above"]["0.1"] <= tol["n_flips"], s["phi"]["n_above"]
    assert s["phi"]["all"]["max"] <= tol["max"], s["phi"]["all"]
    if tol["n_flips"] == 0:  # the meshes that agree everywhere: the same bound on every band
        for band in BANDS:
            assert s["phi"]["bands"][band]["max"] <= tol["max"], band


def _check_flips(s, tol):
    assert len(s["phi"]["outliers"]) == s["phi"]["n_above"]["0.1"]  # all are listed (at most 50)
    far = [round(v["distance_septum_h"], 1) for v in s["phi"]["outliers"]]
    assert max(far, default=0) <= tol["flip_h"], far


@pytest.mark.parametrize("name", MESHES)
def test_phi_as_uvc(uvc_stats, name):
    """phi with ``@uvc``'s PCA split and ties (`PHI_UVC`): agrees as it did before the two-pieces
    rule; the bounds per mesh are in `PHI_UVC`."""
    _check_phi(uvc_stats(name), PHI_UVC[name])


@pytest.mark.parametrize("name", MESHES)
def test_phi_flips_sit_at_the_septum_as_uvc(uvc_stats, name):
    """With ``@uvc``'s split, every vertex with a phi error above 0.1 is next to the septum
    (within ``flip_h`` of `PHI_UVC` mean edge lengths; measured 0 to 3.7 h)."""
    _check_flips(uvc_stats(name), PHI_UVC[name])


@pytest.mark.parametrize("name", MESHES)
def test_phi(stats, name):
    """phi of the default run against ``@uvc`` (the angle difference); the bounds per mesh are in
    `PHI`. On `PIECES_MESHES` the cut of the junction curve is not ``@uvc``'s, so phi differs
    over the sector between the two cuts (the same as ``@uvc`` once its split is forced:
    `test_phi_as_uvc`)."""
    _check_phi(stats(name), PHI[name])


@pytest.mark.parametrize("name", [m for m in MESHES if m not in PIECES_MESHES])
def test_phi_flips_sit_at_the_septum(stats, name):
    """Every vertex with a phi error above 0.1 is next to the septum (within ``flip_h`` of `PHI`
    mean edge lengths; measured 0 to 2.3 h)."""
    _check_flips(stats(name), PHI[name])


def test_the_tie_difference_is_visible(uvc_reference, request, tmp_path):
    """Where a junction curve still takes the PCA plane, phi depends on ``@uvc``'s tie: without
    `DEFAULT_TIE`'s point phi on CHD1055302 differs from ``@uvc``'s by a lot (measured: max 3.1,
    2796 vertices above 0.1 of 138815; CHD9100701 5157). The two-pieces rule removed the tie on
    biv_fine and CHD0033401; the difference that stays is kept visible, so a change in either
    code's choice is noticed (loose bounds: max above 1, at least 1000)."""
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("serial comparison")
    with pytest.MonkeyPatch.context() as m:
        mesh, ours = _ours("CHD1055302", request, None, m)
    ref = _reference_file("CHD1055302", mesh, uvc_reference, tmp_path)
    s = uvc_error_stats(ours, ref, mean_edge_length(mesh))["phi"]
    assert s["all"]["max"] > 1.0 and s["n_above"]["0.1"] >= 1000, s["n_above"]


def test_asset_holds_every_mesh(uvc_reference):
    assert sorted(p.stem for p in uvc_reference.glob("*.npz")) == sorted(MESHES)


def test_ukb_mean_runs_at_3_mm(ukb_mean_3mm):
    """The UKB mean shape meshed at 3 mm (about 9 800 to 9 900 vertices) has a UVC: ``compute``
    succeeds, with sane ranges. (``@uvc`` agrees: z, rho and nu as at the other meshes, and phi
    but for the junction split, docs/results/uvc_reference.json.) Coarser meshes have no septal
    interior vertex in the apical half, so the junction curves never reach the apex and the
    rotational step raises (4 mm and coarser fail, 3.5 mm runs: docs/uvc.md); that limit is not
    tested here, since gmsh's mesh at 4 to 5 mm differs from run to run (3713 to 3865 vertices at
    5 mm, and some of those meshes run through). The mesh at 3 mm varies a little too (9834 and
    9908 vertices in two generations), so only ranges are checked, and the run must succeed on
    both. Measured: z in [0, 1], phi in [-pi, pi]; before it is clipped to [0, 1], rho leaves it at
    a few vertices on 8 of 11 generations (down to -0.26; ``@uvc`` has the same values to 2e-7 on
    two of them), so only the record of the clipping is checked."""
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("serial comparison")
    mesh, ffun, markers = ukb_mean_3mm
    c = compute(mesh, ffun, markers, bridges=())
    z, rho, phi, nu = (c.fields()[k].x.array for k in ("z", "rho", "phi", "nu"))
    assert all(np.all(np.isfinite(f)) for f in (z, rho, phi))
    assert z.min() >= -1e-9 and z.max() <= 1.0 + 1e-9
    assert z.min() < 1e-9 and z.max() > 0.99
    assert rho.min() >= 0.0 and rho.max() <= 1.0
    assert c.info["rho_clipped"] < 0.5  # measured 0 to 0.26
    assert rho.max() > 0.99
    assert np.abs(phi).max() <= np.pi + 1e-9
    assert phi.max() > 3.0 and phi.min() < -3.0
    assert set(np.unique(nu)) == {-1.0, 1.0}
    assert set(c.info["junction_split"]) == {"epi", "endo"}
    assert c.info["base_from_valves"] is True
