import json
import shutil
import subprocess
import sys
import warnings

from mpi4py import MPI

import io4dolfinx
import numpy as np
import pytest

from cardiac_coordinates import compute, linalg, load, read
from cardiac_coordinates.cli import main, parse_option
from cardiac_coordinates.parallel import dof_coordinates, gather

# On the coarse BiV ellipsoids the lambda search of the apicobasal extrapolation falls back to the
# initial lambda with this warning (MATLAB's catch; docs/differences.md): expected there.
LAMBDA = "Optimization of lambda failed"


@pytest.fixture
def shared_tmp(tmp_path):
    """A folder that is the same on every rank (tmp_path differs per rank under mpirun)."""
    comm = MPI.COMM_WORLD
    return comm.bcast(tmp_path if comm.rank == 0 else None, root=0)


def _write(folder, biv, backend="vtkhdf", suffix=".vtkhdf", name="facet_tags"):
    mesh, ffun, _ = biv
    path = folder / f"heart{suffix}"
    io4dolfinx.write_mesh(path, mesh, mode=io4dolfinx.FileMode.write, backend=backend)
    io4dolfinx.write_meshtags(path, mesh, ffun, meshtag_name=name, backend=backend)
    return path


def _write_json(path, data):
    if MPI.COMM_WORLD.rank == 0:
        path.write_text(json.dumps(data))
    MPI.COMM_WORLD.barrier()
    return path


def _markers_json(biv):
    return {k: list(v) for k, v in biv[2].items()}


def _gathered(fields):
    out = {}
    for k, f in fields.items():
        V = f.function_space
        n = V.dofmap.index_map.size_local
        x = gather(V.mesh.comm, dof_coordinates(V)[:n])
        v = gather(V.mesh.comm, f.x.array[:n])
        o = np.lexsort(x.T)
        out[k] = (x[o], v[o])
    return out


@pytest.mark.mpi
@pytest.mark.filterwarnings(f"ignore:{LAMBDA}")
def test_cli_flat_file(biv_flat, shared_tmp):
    """The CLI on a file io4dolfinx reads: the saved fields equal `compute` on the same input."""
    comm = MPI.COMM_WORLD
    path = _write(shared_tmp, biv_flat)
    # cardiac-geometriesx names (LV, RV), remapped on the command line
    markers = _markers_json(biv_flat)
    markers["LV"] = markers.pop("LV_ENDO")
    markers["RV"] = markers.pop("RV_ENDO")
    mfile = _write_json(shared_tmp / "m.json", markers)
    out = shared_tmp / "out.vtkhdf"
    # the repeatable options before INPUT, one item per flag
    argv = ["--names", "lv_endo=LV", "--names", "rv_endo=RV", "--fiber-methods", "bayer"]
    argv += ["--petsc-option", "ksp_rtol=1e-12", "--petsc-option", "ksp_type=cg"]
    argv += ["--petsc-option", "pc_type=gamg"]
    argv += ["--trajectory-petsc-option", "ksp_type=preonly"]
    argv += ["--trajectory-petsc-option", "pc_type=lu"]
    argv += [str(path), "-o", str(out), "--markers", str(mfile)]
    assert main(argv) == 0

    mesh, ffun, m = read(path, comm, markers=mfile)
    names = {"lv_endo": "LV", "rv_endo": "RV"}
    petsc = {"ksp_rtol": 1e-12, "ksp_type": "cg", "pc_type": "gamg"}
    trajectory = {"ksp_type": "preonly", "pc_type": "lu"}
    expected = compute(
        mesh,
        ffun,
        m,
        names=names,
        fiber_methods=("bayer",),
        petsc_options=petsc,
        trajectory_petsc_options=trajectory,
    )
    got = load(out, comm)
    assert got.variant == "cobiveco"
    assert got.options["petsc_options"] == petsc
    assert got.options["trajectory_petsc_options"] == trajectory
    assert got.options["names"] == expected.options["names"]
    assert set(got.laplace) == set(expected.laplace)
    a = _gathered({**expected.fields(), **expected.laplace})
    b = _gathered({**got.fields(), **got.laplace})
    assert set(a) == set(b)
    for k in a:
        assert np.array_equal(a[k][0], b[k][0]), k
        # bit-equal serially; on 2 ranks two `compute` calls on the same partition differ run to
        # run: parallel MUMPS sums in message-arrival order, so round-off varies. In rt, rtSin and
        # rtCos (from the trajectory distances) the eps = 1e-8 regularized vertices amplify it by
        # about 1/eps: 2.7e-8 measured in CI (rtSin). Not the CLI.
        atol = 1e-6 if k in ("rt", "rtSin", "rtCos") else 1e-8
        np.testing.assert_allclose(a[k][1], b[k][1], rtol=0, atol=atol, err_msg=k)


@pytest.mark.mpi
def test_cli_mpi(biv_flat, shared_tmp):
    """``mpirun -n 2 cardiac-coordinates ...`` (the installed entry point) exits 0."""
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("starts mpirun itself; run serially")
    mpirun = shutil.which("mpirun")
    exe = shutil.which("cardiac-coordinates")
    if mpirun is None or exe is None:
        pytest.skip("needs mpirun and the installed cardiac-coordinates entry point")
    path = _write(shared_tmp, biv_flat, backend="h5py", suffix=".h5")
    _write_json(shared_tmp / "markers.json", _markers_json(biv_flat))  # next to the input
    out = shared_tmp / "out.bp"
    res = subprocess.run(
        [mpirun, "-n", "2", exe, str(path), "-o", str(out)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert res.returncode == 0, res.stderr
    assert "cobiveco" in res.stdout
    assert res.stdout.count(str(out)) == 1  # the summary on rank 0 only
    got = load(out, MPI.COMM_SELF, backend="adios2")
    assert got.variant == "cobiveco"


def _bad(argv, capsys):
    """Exit code and stderr of rank 0 for a run that must fail."""
    code = main(argv)
    err = capsys.readouterr().err
    return code, err


@pytest.mark.mpi
def test_cli_bad_input(shared_tmp, capsys):
    code, err = _bad([str(shared_tmp / "missing.vtkhdf"), "-o", "out.vtkhdf"], capsys)
    assert code == 2
    if MPI.COMM_WORLD.rank == 0:
        assert "missing.vtkhdf" in err and "does not exist" in err
        assert "Traceback" not in err


@pytest.mark.mpi
def test_cli_bad_arguments(biv_flat, shared_tmp, capsys):
    path = _write(shared_tmp, biv_flat)
    out = str(shared_tmp / "out.vtkhdf")
    full = str(_write_json(shared_tmp / "full.json", _markers_json(biv_flat)))
    cases = {
        # no markers anywhere
        "no markers": [str(path), "-o", out],
        "KEY=VALUE": [str(path), "-o", out, "--petsc-option", "ksp_type"],
        "unknown name keys": [str(path), "-o", out, "--markers", full, "--names", "lv=LV"],
        "markers file": [str(path), "-o", out, "--markers", str(shared_tmp / "none.json")],
        "no io4dolfinx backend": [str(path), "-o", out, "--input-backend", "nope"],
        "overwrite the input": [str(path), "-o", str(path)],
    }
    _write_json(shared_tmp / "m.json", {"LV": [1, 2]})
    cases["use --names KEY=NAME"] = [str(path), "-o", out, "--markers", str(shared_tmp / "m.json")]
    for message, argv in cases.items():
        code, err = _bad(argv, capsys)
        assert code == 2, message
        if MPI.COMM_WORLD.rank == 0:
            assert "Traceback" not in err, message
            assert "error" in err and message in err, (message, err)
    # argparse's own errors: exit code 2
    with pytest.raises(SystemExit) as e:
        main([str(path), "-o", out, "--backend", "pyvista"])
    assert e.value.code == 2
    capsys.readouterr()


def test_cli_unknown_suffix(shared_tmp, capsys):
    p = shared_tmp / "heart.xyz"
    _write_json(p, {})
    code, err = _bad([str(p), "-o", str(shared_tmp / "o.vtkhdf")], capsys)
    assert code == 2
    if MPI.COMM_WORLD.rank == 0:  # only rank 0 prints
        assert "--input-backend" in err


@pytest.mark.parametrize(
    "text, key, value",
    [
        ("ksp_rtol=1e-10", "ksp_rtol", 1e-10),
        ("ksp_max_it=200", "ksp_max_it", 200),
        ("ksp_error_if_not_converged=true", "ksp_error_if_not_converged", True),
        ("ksp_error_if_not_converged=False", "ksp_error_if_not_converged", False),
        ("pc_factor_mat_solver_type=mumps", "pc_factor_mat_solver_type", "mumps"),
        ("-ksp_type=cg", "ksp_type", "cg"),
        ("ksp_view=", "ksp_view", None),
    ],
)
def test_parse_option(text, key, value):
    k, v = parse_option(text)
    assert k == key
    assert v == value and type(v) is type(value)


@pytest.mark.mpi
@pytest.mark.parametrize("backend, suffix", [("h5py", ".h5"), ("adios2", ".bp")])
def test_read_markers_attribute(biv_flat, shared_tmp, backend, suffix):
    """Markers from the file's ``markers`` attributes, as io4dolfinx writes them."""
    path = _write(shared_tmp, biv_flat, backend=backend, suffix=suffix)
    attrs = {k: np.array(v) for k, v in biv_flat[2].items()}
    io4dolfinx.write_attributes(path, MPI.COMM_WORLD, "markers", attrs, backend=backend)
    mesh, ffun, markers = read(path, MPI.COMM_WORLD)  # backend from the suffix
    assert markers == {k: tuple(v) for k, v in biv_flat[2].items()}
    n = MPI.COMM_WORLD.allreduce(len(ffun.indices[ffun.values == markers["EPI"][0]]))
    assert n > 0


@pytest.mark.mpi
def test_read_markers_next_to_file(biv_flat, shared_tmp):
    """cardiac-geometriesx's ``markers_<stem>.json`` (preferred) or ``markers.json``, and its
    facet tags name ``Facet tags``."""
    path = _write(shared_tmp, biv_flat, backend="h5py", suffix=".h5", name="Facet tags")
    expected = {k: tuple(v) for k, v in biv_flat[2].items()}
    _write_json(shared_tmp / "markers.json", _markers_json(biv_flat))
    assert read(path, MPI.COMM_WORLD)[2] == expected
    _write_json(shared_tmp / "markers_heart.json", {"EPI": [7, 2], "BASE": [9, 2]})
    assert read(path, MPI.COMM_WORLD)[2] == {"EPI": (7, 2), "BASE": (9, 2)}
    # an explicit mapping wins; [tag] is a facet marker
    assert read(path, MPI.COMM_WORLD, markers={"EPI": [3]})[2] == {"EPI": (3, 2)}


@pytest.mark.mpi
def test_read_saved_result(biv_flat, shared_tmp):
    """A file written by `save` is an input too: its markers are in its attributes."""
    from cardiac_coordinates import save

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=LAMBDA)
        c = compute(*biv_flat)
    save(c, shared_tmp / "c.vtkhdf")
    _, _, markers = read(shared_tmp / "c.vtkhdf", MPI.COMM_WORLD)
    assert markers == c.markers


def test_cobiveco_folder_needs_pyvista(tmp_path, monkeypatch):
    from cardiac_coordinates import from_cobiveco_folder

    monkeypatch.setitem(sys.modules, "pyvista", None)  # import pyvista raises ImportError
    with pytest.raises(ImportError, match=r"pip install cardiac-coordinates\[cobiveco-files\]"):
        from_cobiveco_folder(tmp_path, MPI.COMM_SELF)


@pytest.mark.mpi
@pytest.mark.filterwarnings(f"ignore:{LAMBDA}")
def test_cli_regions(biv_flat, shared_tmp, capsys):
    """``--regions`` saves the region tags into the output file, as `regions` computes them on
    the loaded coordinates with the same options; the summary lists the empty regions."""
    from cardiac_coordinates import regions

    comm = MPI.COMM_WORLD
    path = _write(shared_tmp, biv_flat)
    mfile = _write_json(shared_tmp / "m.json", _markers_json(biv_flat))
    out = shared_tmp / "out.vtkhdf"
    argv = [str(path), "-o", str(out), "--markers", str(mfile), "--regions"]
    argv += ["--levels", "short-axis", "--rv-septum-fraction", "0.25"]
    assert main(argv) == 0
    stdout = capsys.readouterr().out
    got = load(out, comm)
    assert got.regions is not None
    tags, markers = got.regions
    expected, markers_e, empty = regions(got, levels="short-axis", rv_septum_fraction=0.25)
    assert markers == markers_e
    # the loaded tags may also cover ghost cells; `regions` tags the owned cells
    owned = tags.indices < got.mesh.topology.index_map(3).size_local
    order = np.argsort(tags.indices[owned])
    assert np.array_equal(tags.indices[owned][order], expected.indices)
    assert np.array_equal(tags.values[owned][order], expected.values)
    if comm.rank == 0:
        assert "regions:" in stdout
        assert "short-axis" in stdout
        for name in empty:
            assert name in stdout
        assert "LVOT" in empty
    # without --regions: no regions in the file
    out2 = shared_tmp / "out2.vtkhdf"
    assert main([str(path), "-o", str(out2), "--markers", str(mfile)]) == 0
    assert load(out2, comm).regions is None
    capsys.readouterr()


@pytest.mark.mpi
def test_cli_regions_bad_arguments(biv_flat, shared_tmp, capsys):
    path = _write(shared_tmp, biv_flat)
    out = str(shared_tmp / "out.vtkhdf")
    mfile = str(_write_json(shared_tmp / "m.json", _markers_json(biv_flat)))
    base = [str(path), "-o", out, "--markers", mfile]
    cases = {
        "rv_septum_fraction must be in [0, 1]": base + ["--regions", "--rv-septum-fraction", "1.5"],
        "need --regions": base + ["--levels", "short-axis"],
    }
    for message, argv in cases.items():
        code, err = _bad(argv, capsys)
        assert code == 2, message
        if MPI.COMM_WORLD.rank == 0:
            assert "Traceback" not in err, message
            assert message in err, (message, err)
    with pytest.raises(SystemExit) as e:
        main(base + ["--regions", "--levels", "long-axis"])
    assert e.value.code == 2
    capsys.readouterr()


LIST_OPTIONS = [
    "--names", "lv_endo=LV", "--names", "rv_endo=RV",
    "--fiber-methods", "bayer", "--fiber-methods", "doste",
    "--petsc-option", "ksp_type=cg", "--petsc-option", "pc_type=gamg",
    "--trajectory-petsc-option", "ksp_type=preonly",
]  # fmt: skip


@pytest.mark.parametrize("where", ["before", "after"])
def test_list_options_before_or_after_input(where):
    """The repeatable options work before and after INPUT (they do not take INPUT as an item)."""
    from cardiac_coordinates.cli import build_parser

    io = ["heart.vtkhdf", "-o", "out.vtkhdf"]
    argv = LIST_OPTIONS + io if where == "before" else io + LIST_OPTIONS
    args = build_parser().parse_args(argv)
    assert str(args.input) == "heart.vtkhdf" and str(args.output) == "out.vtkhdf"
    assert args.names == ["lv_endo=LV", "rv_endo=RV"]
    assert args.fiber_methods == ["bayer", "doste"]
    assert args.petsc_option == ["ksp_type=cg", "pc_type=gamg"]
    assert args.trajectory_petsc_option == ["ksp_type=preonly"]


def test_list_options_defaults():
    from cardiac_coordinates.cli import build_parser

    args = build_parser().parse_args(["heart.vtkhdf", "-o", "out.vtkhdf"])
    assert args.names is None and args.fiber_methods == []
    assert args.petsc_option is None and args.trajectory_petsc_option is None


def test_fiber_methods_from_result():
    from cardiac_coordinates import cli, result

    assert cli.FIBER_METHODS is result.FIBER_METHODS


@pytest.mark.mpi
def test_cli_bridge_path_error(biv_flat, shared_tmp, capsys, monkeypatch):
    """A failed bridge path search ends with exit code 2 and its actionable message."""
    import cardiac_coordinates.cli as cli
    from cardiac_coordinates.bridges import BridgePathError

    message = "LV bridge: no graph vertex ...; refine or re-mesh"

    def fail(*args, **kwargs):
        raise BridgePathError(message)

    monkeypatch.setattr(cli, "compute", fail)
    path = _write(shared_tmp, biv_flat)
    mfile = str(_write_json(shared_tmp / "m.json", _markers_json(biv_flat)))
    code, err = _bad([str(path), "-o", str(shared_tmp / "o.vtkhdf"), "--markers", mfile], capsys)
    assert code == 2
    if MPI.COMM_WORLD.rank == 0:
        assert message in err and "Traceback" not in err


# --- --method uvc ----------------------------------------------------------------------------


@pytest.mark.mpi
def test_cli_uvc(biv_fine, shared_tmp, capsys):
    """``--method uvc`` writes a file that `load` returns as `UVC`, with the fields of
    `uvc.compute` on the same input and the options given on the command line."""
    from cardiac_coordinates.uvc import UVC
    from cardiac_coordinates.uvc import compute as uvc_compute

    comm = MPI.COMM_WORLD
    path = _write(shared_tmp, biv_fine)
    mfile = _write_json(shared_tmp / "m.json", _markers_json(biv_fine))
    out = shared_tmp / "uvc.vtkhdf"
    argv = [str(path), "-o", str(out), "--markers", str(mfile), "--method", "uvc"]
    argv += ["--z-fronts", "per_source", "--no-bridges"]
    assert main(argv) == 0
    printed = capsys.readouterr().out
    if comm.rank == 0:
        assert "uvc on" in printed and "bridges: none" in printed

    mesh, ffun, m = read(path, comm, markers=mfile)
    expected = uvc_compute(mesh, ffun, m, z_fronts="per_source", bridges=())
    got = load(out, comm)
    assert isinstance(got, UVC)
    assert got.options["z_fronts"] == "per_source" and got.options["bridges"] == []
    assert got.options["apex_given"] is False and got.options["septum_method"] == "laplace"
    a = _gathered(expected.fields())
    b = _gathered(got.fields())
    assert set(a) == set(b) == {"z", "rho", "phi", "nu", "phi_sin", "phi_cos"}
    for k in a:
        assert np.array_equal(a[k][0], b[k][0]), k
        np.testing.assert_allclose(a[k][1], b[k][1], rtol=0, atol=1e-8, err_msg=k)


def test_cli_uvc_options_parsed():
    """The UVC options reach `uvc.compute` as its keyword arguments; unset ones keep its
    defaults (the bridges included: None, those whose valves the mesh has)."""
    from cardiac_coordinates.cli import _uvc_options, build_parser

    io = ["heart.vtkhdf", "-o", "out.vtkhdf", "--method", "uvc"]
    args = build_parser().parse_args(io)
    assert _uvc_options(args) == {}
    args = build_parser().parse_args(
        io + ["--apex", "1", "2", "3", "--septum-method", "normals", "--septum-seed", "0", "0", "1"]
        + ["--t-sept", "0.01", "--bridges", "rv", "lv", "--z-fronts", "single"]
    )  # fmt: skip
    assert _uvc_options(args) == {
        "apex": [1.0, 2.0, 3.0],
        "septum_seed": [0.0, 0.0, 1.0],
        "septum_method": "normals",
        "t_sept": 0.01,
        "bridges": ("rv", "lv"),
        "z_fronts": "single",
    }
    assert _uvc_options(build_parser().parse_args(io + ["--no-bridges"]))["bridges"] == ()
    args = build_parser().parse_args(
        io + ["--septum-point", "1", "2", "3", "--anterior-point", "4", "5", "6"]
    )
    assert _uvc_options(args) == {
        "septum_point": [1.0, 2.0, 3.0],
        "anterior_point": [4.0, 5.0, 6.0],
    }
    with pytest.raises(SystemExit):  # one or the other
        build_parser().parse_args(io + ["--bridges", "lv", "--no-bridges"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(io + ["--bridges", "la"])


@pytest.mark.mpi
def test_cli_method_options_bad(biv_flat, shared_tmp, capsys):
    """An option of the other method ends with exit code 2 and says which method it belongs to,
    before any solve."""
    path = _write(shared_tmp, biv_flat)
    mfile = str(_write_json(shared_tmp / "m.json", _markers_json(biv_flat)))
    base = [str(path), "-o", str(shared_tmp / "o.vtkhdf"), "--markers", mfile]
    uvc = base + ["--method", "uvc"]
    cases = {
        "--apex applies to --method uvc, not cobiveco": base + ["--apex", "0", "0", "0"],
        "--septum-point, --anterior-point apply to --method uvc": base
        + ["--septum-point", "0", "0", "0", "--anterior-point", "0", "0", "1"],
        "--no-bridges, --z-fronts apply to --method uvc": base
        + ["--no-bridges", "--z-fronts", "single"],
        "--variant applies to --method cobiveco, not uvc": uvc + ["--variant", "cobiveco"],
        "--fiber-methods applies to --method cobiveco": uvc + ["--fiber-methods", "bayer"],
        "--regions applies to --method cobiveco": uvc + ["--regions"],
        "--trajectory-petsc-option applies": uvc + ["--trajectory-petsc-option", "ksp_type=cg"],
        "--septum-seed needs --septum-method normals": uvc + ["--septum-seed", "0", "0", "0"],
        "--t-sept needs --septum-method normals": uvc
        + ["--septum-method", "laplace", "--t-sept", "1"],
        "the RV bridge needs the TV and PV markers": uvc + ["--bridges", "rv"],
        "apex must be three finite numbers": uvc + ["--apex", "nan", "0", "0"],
    }
    for message, argv in cases.items():
        code, err = _bad(argv, capsys)
        assert code == 2, message
        if MPI.COMM_WORLD.rank == 0:
            assert "Traceback" not in err, message
            assert message in err, (message, err)


@pytest.mark.mpi
def test_cli_lv_points(lv_ellipsoid, shared_tmp, capsys):
    """``--septum-point`` and ``--anterior-point`` reach `uvc.compute` on an LV-only mesh and land
    in the saved ``options``; the septum point anchors φ (clue ``"user"``)."""
    path = _write(shared_tmp, lv_ellipsoid)
    mfile = _write_json(shared_tmp / "m.json", _markers_json(lv_ellipsoid))
    out = shared_tmp / "uvc_lv.vtkhdf"
    argv = [str(path), "-o", str(out), "--markers", str(mfile), "--method", "uvc"]
    argv += ["--names", "lv_endo=ENDO", "--septum-point", "-5", "8", "0"]
    argv += ["--anterior-point", "-5", "0", "8"]
    assert main(argv) == 0
    printed = capsys.readouterr().out
    if MPI.COMM_WORLD.rank == 0:
        assert "uvc on" in printed and "bridges: none" in printed
    got = load(out, MPI.COMM_WORLD)
    assert got.options["septum_point"] == [-5.0, 8.0, 0.0]
    assert got.options["anterior_point"] == [-5.0, 0.0, 8.0]
    assert got.info["geometry"] == "lv"
    assert got.info["phi_anchor"]["clue"] == "user"
    assert got.info["phi_anchor"]["sign_rule"] == "anterior_point"


@pytest.mark.skipif(not linalg.HAS_PETSC, reason="PETSc options (without PETSc solves are direct)")
@pytest.mark.mpi
def test_cli_solve_not_converged(biv_flat, shared_tmp, capsys):
    """A solve that does not converge (caller's options, no retry): exit 1, a message, no
    traceback, on every rank (the convergence reason is collective)."""
    path = _write(shared_tmp, biv_flat)
    mfile = str(_write_json(shared_tmp / "m.json", _markers_json(biv_flat)))
    argv = [str(path), "-o", str(shared_tmp / "o.vtkhdf"), "--markers", mfile]
    argv += ["--petsc-option", "ksp_type=cg", "--petsc-option", "pc_type=none"]
    argv += ["--petsc-option", "ksp_max_it=1"]
    code, err = _bad(argv, capsys)
    assert code == 1
    if MPI.COMM_WORLD.rank == 0:
        assert "did not converge" in err and "Traceback" not in err


def test_cli_output_not_writable(biv_flat, shared_tmp, capsys, monkeypatch):
    """An OSError when writing (serial): exit 1 and a message, no traceback."""
    import cardiac_coordinates.cli as cli

    if MPI.COMM_WORLD.size > 1:
        pytest.skip("on more than one rank this aborts (the error may be on one rank only)")

    def fail(*args, **kwargs):
        raise PermissionError("[Errno 13] Permission denied: 'o.vtkhdf'")

    monkeypatch.setattr(cli, "save", fail)
    path = _write(shared_tmp, biv_flat)
    mfile = str(_write_json(shared_tmp / "m.json", _markers_json(biv_flat)))
    code, err = _bad([str(path), "-o", str(shared_tmp / "o.vtkhdf"), "--markers", mfile], capsys)
    assert code == 1
    assert "Permission denied" in err and "Traceback" not in err


@pytest.mark.mpi
def test_cli_input_options_of_the_other_kind(biv_flat, shared_tmp, capsys):
    """--input-backend and --meshtags-name for a folder, --case for a file: rejected (were
    silently ignored)."""
    path = _write(shared_tmp, biv_flat)
    out = str(shared_tmp / "out.vtkhdf")
    code, err = _bad([str(path), "-o", out, "--case", "x"], capsys)
    assert code == 2
    if MPI.COMM_WORLD.rank == 0:
        assert "--case applies to an authors' folder" in err
    folder = shared_tmp / "a_folder"
    if MPI.COMM_WORLD.rank == 0:
        folder.mkdir(exist_ok=True)
    MPI.COMM_WORLD.barrier()
    for opt in ("--input-backend", "--meshtags-name"):
        code, err = _bad([str(folder), "-o", out, opt, "x"], capsys)
        assert code == 2, opt
        if MPI.COMM_WORLD.rank == 0:
            assert f"{opt} applies to an input file" in err, err
