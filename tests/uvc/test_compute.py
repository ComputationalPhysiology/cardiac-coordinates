import json
import subprocess
import sys

from mpi4py import MPI

import fenicsx_compat
import numpy as np
import pytest

import cardiac_coordinates.uvc as uvc_pkg
from cardiac_coordinates import load, save
from cardiac_coordinates.parallel import dof_coordinates, gather
from cardiac_coordinates.uvc import UVC, compute

NAMES = ("z", "rho", "phi", "nu", "phi_sin", "phi_cos")

# 1 vs 2 and 3 ranks: the sets of every step are computed on gathered, canonically ordered data
# and are identical, only the Laplace solves differ (Krylov tolerance). Measured max |delta| of
# any field or Laplace solution against the serial run: 1.2e-9 (biv_fine, 2 ranks), 1.1e-9 (3),
# 9.0e-10 (geo1, 2), 9.2e-10 (3).
RANK_TOL = 1e-7

_cache: dict = {}


def _compute(name, request):
    """UVC of a fixture; geo1 with its own apex (class 5 of ``@uvc``'s input)."""
    key = (name, MPI.COMM_WORLD.size)
    if key not in _cache:
        geo = request.getfixturevalue(name)
        mesh, ffun, markers = geo[:3]
        apex = request.getfixturevalue("geo1_apex") if name.startswith("geo1") else None
        _cache[key] = compute(mesh, ffun, markers, apex=apex)
    return _cache[key]


def _by_coords(c, f):
    """Owned values of all ranks ordered by coordinates (the same on every rank)."""
    V = f.function_space
    n = V.dofmap.index_map.size_local
    comm = V.mesh.comm
    x = gather(comm, dof_coordinates(V)[:n])
    v = gather(comm, f.x.array[:n])
    o = np.lexsort(x.T)
    return x[o], v[o]


def _all(c):
    return {
        k: _by_coords(c, f)
        for k, f in {**c.fields(), **{"laplace/" + k: f for k, f in c.laplace.items()}}.items()
    }


FIXTURES = ["biv_fine", "geo1"]


@pytest.mark.parametrize("name", FIXTURES)
def test_fields_are_finite_with_their_ranges(name, request):
    c = _compute(name, request)
    assert isinstance(c, UVC)
    assert list(c.fields()) == list(NAMES)
    for k, f in c.fields().items():
        assert np.all(np.isfinite(f.x.array)), k
        assert f.name == k
        assert f.function_space.element.basix_element.degree == 1
    z, rho, phi, nu = (c.fields()[k].x.array for k in NAMES[:4])
    assert z.min() >= 0.0 and z.max() <= 1.0
    assert rho.min() >= -1e-12 and rho.max() <= 1.0 + 1e-12
    assert np.abs(phi).max() <= np.pi
    assert set(np.unique(nu)) == {-1.0, 1.0}
    # phi is the single source of truth
    assert np.array_equal(c.phi_sin.x.array, np.sin(phi))
    assert np.array_equal(c.phi_cos.x.array, np.cos(phi))
    comm = c.mesh.comm
    assert comm.allreduce(float(phi.max()), op=MPI.MAX) > 3.0
    assert comm.allreduce(float(phi.min()), op=MPI.MIN) < -3.0
    assert comm.allreduce(float(z.max()), op=MPI.MAX) > 0.99
    assert comm.allreduce(float(z.min()), op=MPI.MIN) == 0.0


@pytest.mark.parametrize("name", FIXTURES)
def test_rv_phi_lies_between_plus_minus_half_pi(name, request):
    """The RV solution has +-pi/2 on the interface, so by the maximum principle |phi| <= pi/2
    on the RV (the vertices filled from it, as well)."""
    c = _compute(name, request)
    rv = c.nu.x.array > 0
    phi = c.phi.x.array[rv]
    assert np.abs(phi).max() <= np.pi / 2 + 1e-9
    assert c.mesh.comm.allreduce(int(np.sum(np.abs(phi) > np.pi / 2 - 1e-9))) > 0


@pytest.mark.parametrize("name", FIXTURES)
def test_options_info_and_laplace(name, request):
    c = _compute(name, request)
    assert c.method == "uvc"
    assert set(c.laplace) == {"nu", "z", "lap1", "lap2", "lap3", "lap4"}
    for k, f in c.laplace.items():
        assert np.all(np.isfinite(f.x.array)), k
        assert f.function_space.mesh is c.mesh
    assert c.options["apex_given"] == name.startswith("geo1")
    assert c.options["septum_method"] == "laplace"
    assert c.options["names"] == {}
    assert c.options["petsc_options"] is None
    assert "t_sept" in c.options
    assert c.options["z_fronts"] == "single"
    info = c.info
    json.dumps(info)  # JSON-able
    assert info["septum_method"] == "laplace"
    assert info["apex_method"] == ("user" if name.startswith("geo1") else "cobiveco")
    assert set(info["junction_fallback"]) == {"epi", "endo"}
    assert set(info["junction_split"]) == {"epi", "endo"}
    assert info["base_from_valves"] is False
    assert not c.info.get("septum_empty", False)
    assert c.markers["LV_ENDO"][0] > 0
    assert len(c.apex) == 3
    # the RV septum is part of the result: some owned facets on some rank
    assert c.mesh.comm.allreduce(len(c.septum_facets)) > 0


def test_biv_flat_raises_on_every_rank(biv_flat):
    """biv_flat's septum is one cell thick: no junction curve, so no phi (a clear ValueError)."""
    mesh, ffun, markers = biv_flat
    with pytest.raises(ValueError, match="no interface"):
        compute(mesh, ffun, markers)


def test_validation_precedes_every_solve(biv_fine, monkeypatch):
    """Bad inputs raise (on every rank) before any solve."""
    mesh, ffun, markers = biv_fine
    import sys as _sys

    mod = _sys.modules["cardiac_coordinates.uvc.compute"]

    def boom(*a, **k):
        raise AssertionError("a step ran before the inputs were validated")

    for step in ("rv_septum", "split", "rho", "apex_point", "z"):
        monkeypatch.setattr(mod, step, boom)
    no_epi = {k: v for k, v in markers.items() if k != "EPI"}
    with pytest.raises(ValueError, match="EPI"):
        compute(mesh, ffun, no_epi)
    with pytest.raises(ValueError, match="septum_method"):
        compute(mesh, ffun, markers, septum_method="nope")
    with pytest.raises(ValueError, match="t_sept"):
        compute(mesh, ffun, markers, septum_method="normals", t_sept=-1.0)
    with pytest.raises(ValueError, match="z_fronts"):
        compute(mesh, ffun, markers, z_fronts="many")
    with pytest.raises(ValueError, match="apex"):
        compute(mesh, ffun, markers, apex=[0.0, np.nan, 0.0])
    with pytest.raises(ValueError, match="septum_seed"):
        compute(mesh, ffun, markers, septum_seed=[0.0, 1.0])
    with pytest.raises(ValueError, match="rv_septum"):
        compute(mesh, ffun, markers, names={"rv_septum": "NOPE"})
    # as the CLI's --septum-seed / --t-sept: they need the normals method
    with pytest.raises(ValueError, match="septum_seed needs septum_method='normals'"):
        compute(mesh, ffun, markers, septum_seed=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="t_sept needs septum_method='normals'"):
        compute(mesh, ffun, markers, septum_method="laplace", t_sept=0.01)
    with pytest.raises(ValueError, match="septum_seed and t_sept need"):
        compute(mesh, ffun, markers, septum_seed=[0.0, 1.0, 2.0], t_sept=0.01)


def test_options_record_the_inputs(biv_fine, request):
    """The options of a full run are recorded in ``UVC.options``: names, a given apex, the septum
    method, seed and threshold."""
    mesh, ffun, markers = biv_fine
    apex = _compute("biv_fine", request).apex  # a vertex: given, it is used as it is
    seed = [0.0, 1.0, 2.0]
    c = compute(
        mesh,
        ffun,
        markers,
        names={"lv_endo": "LV_ENDO"},
        apex=apex,
        septum_method="normals",
        septum_seed=seed,
        t_sept=0.03,
    )
    assert c.options["names"] == {"lv_endo": "LV_ENDO"}
    assert c.options["apex_given"] is True
    assert c.options["apex"] == [float(v) for v in apex]
    assert c.options["septum_method"] == "normals"
    assert c.options["septum_seed"] == seed
    assert c.options["t_sept"] == 0.03
    assert c.info["apex_method"] == "user"
    json.dumps(c.options)  # JSON-able, as it is saved


def test_z_fronts_option_is_recorded_and_changes_z_a_little(biv_fine, request):
    """``z_fronts="per_source"`` (``@uvc``'s fronts) is recorded in the options and gives a z that
    differs from the default by less than 0.0086 (the largest difference on the reference meshes;
    biv_fine measured 3e-3) but not by nothing."""
    mesh, ffun, markers = biv_fine
    c = _compute("biv_fine", request)
    p = compute(mesh, ffun, markers, z_fronts="per_source")
    assert p.options["z_fronts"] == "per_source"
    d = mesh.comm.allreduce(float(np.abs(c.z.x.array - p.z.x.array).max()), op=MPI.MAX)
    assert 1e-6 < d < 9e-3, d
    assert np.array_equal(c.phi.x.array, p.phi.x.array)


def test_septum_options_reach_the_septum_step(biv_fine, monkeypatch):
    """The septum method, seed and threshold are passed on to `rv_septum` (a stub for the solves:
    only the bookkeeping is under test)."""
    import sys as _sys

    mod = _sys.modules["cardiac_coordinates.uvc.compute"]
    mesh, ffun, markers = biv_fine
    seen = {}

    def stop(*a, **k):
        seen["septum_args"] = (a, k)
        raise RuntimeError("stop")

    monkeypatch.setattr(mod, "rv_septum", stop)
    with pytest.raises(RuntimeError, match="stop"):
        compute(
            mesh,
            ffun,
            markers,
            septum_method="normals",
            t_sept=0.01,
            septum_seed=[0.0, 1.0, 2.0],
        )
    a, k = seen["septum_args"]
    assert a[3] == "normals" and a[4] == 0.01 and list(a[5]) == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("name", FIXTURES)
def test_phi_continuous_across_the_split(name, request):
    """phi of the filled vertices comes from the nearest vertex of their side, so every
    vertex has a value and the LV values are those of the LV submesh: phi on the LV side takes
    all of [-pi, pi]."""
    c = _compute(name, request)
    lv = c.nu.x.array < 0
    assert c.mesh.comm.allreduce(int(np.sum(np.abs(c.phi.x.array[lv]) > 3.1))) > 0


@pytest.fixture
def shared_tmp(tmp_path):
    comm = MPI.COMM_WORLD
    return comm.bcast(tmp_path if comm.rank == 0 else None, root=0)


@pytest.mark.mpi
def test_save_load_roundtrip(biv_fine, request, shared_tmp):
    c = _compute("biv_fine", request)
    fn = shared_tmp / "uvc.vtkhdf"
    save(c, fn)
    d = load(fn)
    assert type(d) is UVC
    ga, gb = _all(c), _all(d)
    assert set(ga) == set(gb)
    for k in ga:
        assert np.array_equal(ga[k][0], gb[k][0]), k
        assert np.array_equal(ga[k][1], gb[k][1]), k
    assert np.array_equal(c.apex, d.apex)
    assert d.info == json.loads(json.dumps(c.info))
    assert d.options == json.loads(json.dumps(c.options))
    assert d.markers == c.markers
    assert d.mesh.comm.allreduce(len(d.septum_facets)) == c.mesh.comm.allreduce(
        len(c.septum_facets)
    )


@pytest.mark.mpi
def test_load_on_another_number_of_ranks(biv_fine, request, shared_tmp):
    """Written on COMM_WORLD, read whole on rank 0 (COMM_SELF): the same fields by coordinate."""
    c = _compute("biv_fine", request)
    fn = shared_tmp / "uvc_ranks.vtkhdf"
    save(c, fn)
    ga = _all(c)  # collective: every rank
    MPI.COMM_WORLD.Barrier()
    if MPI.COMM_WORLD.rank == 0:
        d = load(fn, comm=MPI.COMM_SELF)
        assert d.mesh.comm.size == 1
        gb = _all(d)
        assert set(ga) == set(gb)
        for k in ga:
            assert np.array_equal(ga[k][0], gb[k][0]), k
            assert np.array_equal(ga[k][1], gb[k][1]), k
    total = c.mesh.comm.allreduce(len(c.septum_facets))
    if MPI.COMM_WORLD.rank == 0:
        assert len(d.septum_facets) == total


def _gathered_septum_count(c):
    return c.mesh.comm.allreduce(len(c.septum_facets))


@pytest.mark.mpi
@pytest.mark.parametrize("name", FIXTURES)
def test_same_on_any_number_of_ranks(name, request):
    par = _compute(name, request)
    ser = _compute(name + "_serial", request)
    ga, gb = _all(par), _all(ser)
    assert set(ga) == set(gb)
    for k in ga:
        assert np.array_equal(ga[k][0], gb[k][0]), k
        d = np.abs(ga[k][1] - gb[k][1]).max()
        assert d < RANK_TOL, (k, d)
    assert np.array_equal(par.apex, ser.apex)
    for k in ("septum_method", "apex_method", "junction_fallback", "junction_split"):
        assert par.info[k] == ser.info[k], k
    assert _gathered_septum_count(par) == _gathered_septum_count(ser)


def test_uvc_registers_on_package_import():
    """`load` finds UVC without anyone importing `cardiac_coordinates.uvc` first."""
    code = (
        "import cardiac_coordinates;"
        "from cardiac_coordinates.result import METHODS;"
        "assert 'uvc' in METHODS, sorted(METHODS)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_compute_is_exported():
    assert uvc_pkg.compute is compute
    assert "compute" in uvc_pkg.__all__


def _circular(a, b):
    """|a - b| on the circle: phi = -pi and +pi are the same angle."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def test_degree_2_mesh_equals_degree_1_on_the_vertices(biv_fine_pinned_pair):
    """[RF 3] The same BiV (biv_fine, pinned meshes, 4553 vertices) with geometry degree 1 and 2.

    The planned bound of 1e-8 does not hold, and not because of a singularity: the P1 Laplace
    problems on the curved cells of the degree-2 mesh have other stiffness matrices than on the
    straight-edged cells, so every field moves by the discretisation difference of the geometry
    (the same effect as the 0.0098 of Cobiveco's tv in tests/test_compute.py). Measured max |delta|
    (median, p95 in brackets): z 7.6e-4 (7e-5, 4e-4), rho 1.6e-2 (0, 5e-3, on the epicardial
    apex), nu 0 (the split is the same), phi (circular) 0.20 (2.6e-4, 1.7e-3), phi_sin 3.8e-2,
    phi_cos 0.20.

    The phi maximum is two vertices on the LV endocardium (z 0.64) that lie on the -pi/2 surface
    of one mesh (exactly -pi/2) and just off it on the other (-1.37 and -1.47): a set membership
    flipped, as the sets are built from sign changes of lap3/lap4 on cells. They are masked
    ("on +-pi/2 on one mesh only"); the next largest phi difference is 0.038. The ``+-pi``
    seam of phi is compared on the circle (one vertex has -pi on one mesh, +pi on the other).
    """
    (mesh1, ffun1, markers), (mesh2, ffun2, _) = biv_fine_pinned_pair
    assert fenicsx_compat.cmap(mesh2).degree == 2
    c1 = compute(mesh1, ffun1, markers)
    c2 = compute(mesh2, ffun2, markers)
    for k, f in c2.fields().items():
        assert f.function_space.element.basix_element.degree == 1, k
        assert np.all(np.isfinite(f.x.array)), k
    a, b = _all(c1), _all(c2)
    assert np.array_equal(a["z"][0], b["z"][0])  # the P2 mesh adds mid-edge nodes only
    d = {k: np.abs(a[k][1] - b[k][1]) for k in NAMES}
    p1, p2 = a["phi"][1], b["phi"][1]
    d["phi"] = _circular(p1, p2)
    flipped = (np.abs(p1) == np.pi / 2) != (np.abs(p2) == np.pi / 2)
    # this cap is itself the regression guard: the masked vertices are the only ones allowed to
    # differ by more than the bounds below, so a growing set (measured: 2) fails here
    assert flipped.sum() <= 4, flipped.sum()
    bounds = {"z": 1.5e-3, "rho": 3e-2, "nu": 0.0, "phi": 0.06, "phi_sin": 0.06, "phi_cos": 0.06}
    for k in NAMES:
        keep = ~flipped if k.startswith("phi") else np.ones(d[k].size, dtype=bool)
        assert d[k][keep].max() <= bounds[k], (k, d[k][keep].max())
        assert np.median(d[k]) < 1e-3 and np.percentile(d[k], 95) < 6e-3, k


@pytest.mark.mpi
def test_rho_is_clipped_to_the_unit_interval_and_recorded(biv_fine, monkeypatch):
    """ρ is clipped to [0, 1] and ``info["rho_clipped"]`` holds the largest change, the same on
    every rank, wherever the excursion is (here forced at one vertex, below and above)."""
    module = sys.modules["cardiac_coordinates.uvc.compute"]
    mesh, ffun, markers = biv_fine
    comm = mesh.comm
    solve = module.rho
    for excursion, expected in ((-0.3, 0.3), (1.2, 0.2)):

        def forced(*args, _value=excursion, **kwargs):
            f = solve(*args, **kwargs)
            if comm.rank == comm.size - 1:
                f.x.array[0] = _value
            f.x.scatter_forward()
            return f

        monkeypatch.setattr(module, "rho", forced)
        c = compute(mesh, ffun, markers)
        r = c.rho.x.array
        assert r.min() >= 0.0 and r.max() <= 1.0
        assert comm.allgather(c.info["rho_clipped"]) == [c.info["rho_clipped"]] * comm.size
        assert c.info["rho_clipped"] == pytest.approx(expected)
        json.dumps(c.info)


def test_rho_not_clipped_is_recorded_as_zero(biv_fine, request):
    """No excursion beyond round-off on biv_fine: the record says so."""
    assert 0.0 <= _compute("biv_fine", request).info["rho_clipped"] < 1e-8
