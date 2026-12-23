import contextlib
import os
import shutil

# One thread for OpenMP and the threaded BLAS (set before numpy, PETSc or MUMPS load them):
# threaded MUMPS/BLAS round-off is not reproducible run to run, and on the UKB mean mesh that is
# enough to change whether a bridge path needs its fallback (test_bridge_fallback_ukb failed
# about one run in three with 18 threads). A value set by the caller is kept.
os.environ.setdefault("OMP_NUM_THREADS", "1")


def _simulate_no_petsc() -> None:
    """``CARDIAC_COORDINATES_SIMULATE_NO_PETSC=1``: run the tests as on a DOLFINx built without
    PETSc (Windows) where petsc4py is installed: petsc4py and the DOLFINx PETSc modules cannot be
    imported and ``dolfinx.has_petsc4py`` is False. Must run before cardiac_coordinates (and
    anything else that checks for PETSc) is imported."""
    import importlib.abc
    import sys

    blocked = ("dolfinx.fem.petsc", "dolfinx.la.petsc", "dolfinx.nls.petsc")

    class _BlockPETSc(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name.split(".")[0] == "petsc4py" or name in blocked:
                raise ImportError(f"{name} is blocked (CARDIAC_COORDINATES_SIMULATE_NO_PETSC)")
            return None

    # DOLFINx >= 0.12 built with PETSc imports petsc4py when its C++ extension loads, so it cannot
    # be imported with petsc4py blocked: import it first, then block petsc4py and drop the copies
    # already loaded, so that later imports of petsc4py (and the DOLFINx PETSc modules) fail.
    import dolfinx
    import dolfinx.common

    sys.meta_path.insert(0, _BlockPETSc())
    for name in list(sys.modules):
        if name.split(".")[0] == "petsc4py" or name in blocked:
            del sys.modules[name]

    dolfinx.has_petsc4py = dolfinx.common.has_petsc4py = False  # type: ignore[misc]


if os.environ.get("CARDIAC_COORDINATES_SIMULATE_NO_PETSC"):
    _simulate_no_petsc()

from mpi4py import MPI

import pytest


def geometry_file(folder):
    """The geometry file cardiac-geometriesx wrote to `folder`: ``geometry.h5``, else
    ``geometry.bp`` (what the deprecated ``Geometry.from_folder`` looked for)."""
    from pathlib import Path

    for name in ("geometry.h5", "geometry.bp"):
        if (path := Path(folder) / name).exists():
            return path
    raise FileNotFoundError(f"no geometry.h5 or geometry.bp in {folder}")


def import_or_skip(name: str):
    """``pytest.importorskip`` that also skips when the module exists but cannot be imported:
    cardiac-geometriesx (through scifem) needs PETSc, which DOLFINx on Windows does not have."""
    return pytest.importorskip(name, exc_type=ImportError)


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run the slow reference tests"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: reference comparison (needs --runslow)")
    config.addinivalue_line("markers", "mpi: must also pass under mpirun -n 2")
    # pytest-xdist's marker, set by `_xdist_groups` (registered here for runs without xdist)
    config.addinivalue_line("markers", "xdist_group(name): run on one pytest-xdist worker")


#: test modules whose slow tests of a case share one computation (`cobivecox_reference`)
_SHARED_CASES = {"test_cobivecox": "cobivecox", "test_regions": "cobivecox"}


def _xdist_groups(items):
    """Put the slow tests of one mesh (parameter ``case`` or ``name``) of a module in one
    pytest-xdist group, so that with ``--dist loadgroup`` the mesh is read and computed once (the
    modules cache per mesh) rather than on every worker; modules in `_SHARED_CASES` share a
    group per case."""
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is None or "slow" not in item.keywords:
            continue
        mesh = callspec.params.get("case", callspec.params.get("name"))
        if not isinstance(mesh, str):
            continue
        module = item.module.__name__.rsplit(".", 1)[-1]
        item.add_marker(pytest.mark.xdist_group(f"{_SHARED_CASES.get(module, module)}:{mesh}"))


@pytest.hookimpl(tryfirst=True)  # before pytest-xdist's own hook reads the groups
def pytest_collection_modifyitems(config, items):
    _xdist_groups(items)
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


_RENAME = {"LV": "LV_ENDO", "RV": "RV_ENDO"}


def _facet_markers(geo):
    return {_RENAME.get(k, k): v for k, v in geo.markers.items() if v[1] == 2}


@pytest.fixture(scope="session")
def _biv_flat_geo(tmp_path_factory):
    biv_ellipsoid = import_or_skip("cardiac_geometries.mesh").biv_ellipsoid

    # every rank must write to the same folder (mktemp differs per rank under mpirun)
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmp_path_factory.mktemp("biv_flat") if comm.rank == 0 else None, root=0)
    geo = biv_ellipsoid(outdir, char_length=0.4, comm=comm)
    return geo, outdir


@pytest.fixture(scope="session")
def biv_flat(_biv_flat_geo):
    """Coarse BiV ellipsoid: (mesh, ffun, markers) with LV_ENDO, RV_ENDO, EPI, BASE."""
    geo, _ = _biv_flat_geo
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def biv_flat_serial(_biv_flat_geo):
    """The same mesh as `biv_flat`, whole on every rank (MPI.COMM_SELF): the serial reference."""
    Geometry = import_or_skip("cardiac_geometries.geometry").Geometry

    _, outdir = _biv_flat_geo
    geo = Geometry.from_file(MPI.COMM_SELF, geometry_file(outdir))
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def _lv_ellipsoid_geo(tmp_path_factory):
    lv_ellipsoid = import_or_skip("cardiac_geometries.mesh").lv_ellipsoid

    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmp_path_factory.mktemp("lv_ellipsoid") if comm.rank == 0 else None, root=0)
    geo = lv_ellipsoid(outdir, psize_ref=3, comm=comm)
    return geo, outdir


@pytest.fixture(scope="session")
def lv_ellipsoid(_lv_ellipsoid_geo):
    """LV ellipsoid (psize_ref 3; long axis x, apex at x = -20, base at x = 5): (mesh, ffun,
    markers) with the facet markers ENDO, EPI, BASE."""
    geo, _ = _lv_ellipsoid_geo
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def lv_ellipsoid_serial(_lv_ellipsoid_geo):
    """The same mesh as `lv_ellipsoid`, whole on every rank (MPI.COMM_SELF)."""
    Geometry = import_or_skip("cardiac_geometries.geometry").Geometry

    _, outdir = _lv_ellipsoid_geo
    geo = Geometry.from_file(MPI.COMM_SELF, geometry_file(outdir))
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def lv_ellipsoid_p2(_lv_ellipsoid_geo, tmp_path_factory):
    """The `lv_ellipsoid` with geometry degree 2 (the same vertices plus mid-edge nodes)."""
    lv_ellipsoid = import_or_skip("cardiac_geometries.mesh").lv_ellipsoid

    comm = MPI.COMM_WORLD
    outdir = comm.bcast(
        tmp_path_factory.mktemp("lv_ellipsoid_p2") if comm.rank == 0 else None, root=0
    )
    geo = lv_ellipsoid(outdir, psize_ref=3, order=2, comm=comm)
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def _biv_fine_geo(tmp_path_factory):
    biv_ellipsoid = import_or_skip("cardiac_geometries.mesh").biv_ellipsoid

    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmp_path_factory.mktemp("biv_fine") if comm.rank == 0 else None, root=0)
    geo = biv_ellipsoid(outdir, char_length=0.25, comm=comm)
    return geo, outdir


@pytest.fixture(scope="session")
def biv_fine(_biv_fine_geo):
    """Finer BiV ellipsoid with free (interior) vertices around the septal staircase."""
    geo, _ = _biv_fine_geo
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def biv_fine_serial(_biv_fine_geo):
    """The same mesh as `biv_fine`, whole on every rank (MPI.COMM_SELF)."""
    Geometry = import_or_skip("cardiac_geometries.geometry").Geometry

    _, outdir = _biv_fine_geo
    geo = Geometry.from_file(MPI.COMM_SELF, geometry_file(outdir))
    return geo.mesh, geo.ffun, _facet_markers(geo)


# biv_fine (char_length 0.25) with geometry degree 1 and 2, meshed once with gmsh 4.15.2 and
# published as a release asset: other gmsh versions give a slightly different mesh, and
# test_compute_p2_mesh's masks are measured on this one.
PINNED_MESHES_URL = (
    "https://github.com/ComputationalPhysiology/cardiac-coordinates/releases/download/"
    "test-data-v1/biv_fine_meshes.tar.gz"
)
PINNED_MESHES_SIZE = 1_655_738
PINNED_MESHES_SHA256 = "4fd1a9cbcc2a1f6b3c5bf1646cba6f0aabab4a46400c687e21bc6f61564f1a98"


def _release_asset(name, url, size, sha256):
    """Path of a release asset in ``~/.cache/cardiac-coordinates``, downloaded once and checked
    for size and sha256. Raises when it cannot be had (the caller decides to skip or fail)."""
    import hashlib
    import urllib.request
    from pathlib import Path

    def check(p):
        data = p.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"{p}: size or sha256 differs from the pinned {name}")

    target = Path.home() / ".cache" / "cardiac-coordinates" / Path(url).name
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        # a part file per process: test processes running side by side (pytest-xdist) may fetch
        # the same asset at once; the rename is atomic, so each finds a whole file
        part = target.with_name(f"{target.name}.{os.getpid()}.part")
        try:
            urllib.request.urlretrieve(url, part)  # noqa: S310 (fixed https URL)
            check(part)
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
    check(target)
    return target


# The UKB mean shape (ED, mode -1) at char_length 3 mm, meshed once with gmsh 4.15.2 and
# published as a release asset: gmsh does
# not mesh it identically on every run, and on about 3 of 20 runs the LV bridge cannot be cut.
PINNED_UKB_URL = (
    "https://github.com/ComputationalPhysiology/cardiac-coordinates/releases/download/"
    "test-data-v3/ukb_mean_3mm_mesh.tar.gz"
)
PINNED_UKB_SIZE = 1_117_255
PINNED_UKB_SHA256 = "1b629c62d4cd30702d362145a748acf9b67f5e676973b3ed16ab3583b946486e"


def _pinned_meshes_archive():
    """Path of the pinned-mesh archive in ``~/.cache/cardiac-coordinates``, downloaded once and
    checked for size and sha256. Skips when it cannot be downloaded, except on CI (``CI`` set),
    where a missing archive is an error rather than a silently skipped test."""
    try:
        return _release_asset(
            "biv_fine meshes", PINNED_MESHES_URL, PINNED_MESHES_SIZE, PINNED_MESHES_SHA256
        )
    except Exception as e:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"pinned biv_fine meshes not available: {e}")


# The results of Cobiveco's ``@uvc`` (Octave) on geo1, biv_fine and the ten CobivecoX patients (the
# UKB mean shape is not in it: its 3 mm run is in docs/results only), made by
# scripts/uvc_reference/compare_all.py --archive: per mesh ``<mesh>.npz`` with the point data tv
# (uint8), tm, ab, rt (float32) of ``@uvc``'s result.vtu in the vertex order of the mesh
# (``mesh.geometry.x``), and ``points_sha256``, the sha256 of those vertices (float64 bytes).
UVC_REFERENCE_URL = (
    "https://github.com/ComputationalPhysiology/cardiac-coordinates/releases/download/"
    "test-data-v2/uvc_reference.tar.gz"
)
UVC_REFERENCE_SIZE = 16_101_942
UVC_REFERENCE_SHA256 = "f12171a5a7e75ba74bea4b49c4e0c4b327419d1b4d0c9bb057009487d5a59668"


@pytest.fixture(scope="session")
def uvc_reference(tmp_path_factory):
    """Folder with the ``@uvc`` reference results ``<mesh>.npz`` (`UVC_REFERENCE_URL`). Rank 0
    fetches and unpacks it and broadcasts the folder or the error, so that every rank skips (or
    fails on CI, ``CI`` set) alike."""
    import tarfile

    comm = MPI.COMM_WORLD
    folder, error = None, None
    if comm.rank == 0:
        try:
            archive = _release_asset(
                "@uvc reference results",
                UVC_REFERENCE_URL,
                UVC_REFERENCE_SIZE,
                UVC_REFERENCE_SHA256,
            )
            out = tmp_path_factory.mktemp("uvc_reference")
            with tarfile.open(archive) as t:
                t.extractall(out, filter="data")
            folder = str(out)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
    folder, error = comm.bcast((folder, error), root=0)
    if error is not None:
        if os.environ.get("CI"):
            raise RuntimeError(f"@uvc reference results not available: {error}")
        pytest.skip(f"@uvc reference results not available: {error}")
    from pathlib import Path

    return Path(folder)


@pytest.fixture(scope="session")
def biv_fine_pinned_pair(tmp_path_factory):
    """The pinned biv_fine meshes, serial: ((mesh, ffun, markers) for degree 1, the same for
    degree 2)."""
    import tarfile

    utils = import_or_skip("cardiac_geometries.utils")

    if MPI.COMM_WORLD.size > 1:
        pytest.skip("serial comparison")
    outdir = tmp_path_factory.mktemp("biv_fine_pinned")
    with tarfile.open(_pinned_meshes_archive()) as t:
        t.extractall(outdir, filter="data")
    out = []
    for name in ("biv_fine.msh", "biv_fine_p2.msh"):
        geo = utils.gmsh2dolfin(comm=MPI.COMM_SELF, msh_file=outdir / name)
        out.append((geo.mesh, geo.ffun, _facet_markers(geo)))
    return tuple(out)


def _unpack_msh(tmp_path_factory, archive, member):
    """Path of ``member`` of the archive that ``archive()`` returns. Rank 0 fetches and unpacks it
    and broadcasts the path or the error, so that every rank skips (or fails on CI, ``CI`` set)
    alike."""
    import tarfile

    comm = MPI.COMM_WORLD
    path, error = None, None
    if comm.rank == 0:
        try:
            out = tmp_path_factory.mktemp("pinned_msh")
            with tarfile.open(archive()) as t:
                t.extract(member, out, filter="data")
            path = str(out / member)
        except (Exception, pytest.skip.Exception) as e:  # `_pinned_meshes_archive` skips
            error = f"{type(e).__name__}: {e}"
    path, error = comm.bcast((path, error), root=0)
    if error is not None:
        if os.environ.get("CI"):
            raise RuntimeError(f"pinned {member} not available: {error}")
        pytest.skip(f"pinned {member} not available: {error}")
    return path


@pytest.fixture(scope="session")
def _biv_fine_pinned_msh(tmp_path_factory):
    """Path of the pinned ``biv_fine.msh`` (gmsh 4.15.2)."""
    return _unpack_msh(tmp_path_factory, _pinned_meshes_archive, "biv_fine.msh")


@pytest.fixture(scope="session")
def _ukb_mean_3mm_pinned_msh(tmp_path_factory):
    """Path of the pinned ``ukb_mean_3mm.msh`` (gmsh 4.15.2)."""

    def archive():
        return _release_asset("UKB mean mesh", PINNED_UKB_URL, PINNED_UKB_SIZE, PINNED_UKB_SHA256)

    return _unpack_msh(tmp_path_factory, archive, "ukb_mean_3mm.msh")


def _read_pinned(comm, path):
    utils = import_or_skip("cardiac_geometries.utils")

    geo = utils.gmsh2dolfin(comm=comm, msh_file=path)
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def biv_fine_pinned(_biv_fine_pinned_msh):
    """The `biv_fine` BiV on the pinned mesh (4553 vertices), distributed."""
    return _read_pinned(MPI.COMM_WORLD, _biv_fine_pinned_msh)


@pytest.fixture(scope="session")
def biv_fine_pinned_serial(_biv_fine_pinned_msh, tmp_path_factory):
    """The same mesh as `biv_fine_pinned`, whole on every rank (MPI.COMM_SELF). Each rank reads its
    own copy: ``gmsh2dolfin`` writes files next to the mesh."""
    out = tmp_path_factory.mktemp(f"biv_fine_pinned_serial_{MPI.COMM_WORLD.rank}_")
    path = shutil.copy(_biv_fine_pinned_msh, out)
    return _read_pinned(MPI.COMM_SELF, path)


def _int_tags(mesh, ffun, markers):
    return mesh, ffun, {k: [int(v[0])] for k, v in markers.items()}


@pytest.fixture(scope="session")
def ukb_mean_3mm_pinned(_ukb_mean_3mm_pinned_msh):
    """The UKB mean shape at 3 mm on the pinned mesh, distributed: ``(mesh, ffun, markers)``,
    markers ``name -> [tag]``. Both valve bridges can be cut on it."""
    return _int_tags(*_read_pinned(MPI.COMM_WORLD, _ukb_mean_3mm_pinned_msh))


@pytest.fixture(scope="session")
def ukb_mean_3mm_pinned_serial(_ukb_mean_3mm_pinned_msh, tmp_path_factory):
    """The same mesh as `ukb_mean_3mm_pinned`, whole on every rank (MPI.COMM_SELF), each rank from
    its own copy."""
    out = tmp_path_factory.mktemp(f"ukb_mean_3mm_pinned_serial_{MPI.COMM_WORLD.rank}_")
    path = shutil.copy(_ukb_mean_3mm_pinned_msh, out)
    return _int_tags(*_read_pinned(MPI.COMM_SELF, path))


@pytest.fixture(scope="session")
def biv_fine_p2(_biv_fine_geo, tmp_path_factory):
    """The `biv_fine` BiV with geometry degree 2 (the same vertices plus mid-edge nodes)."""
    biv_ellipsoid = import_or_skip("cardiac_geometries.mesh").biv_ellipsoid

    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmp_path_factory.mktemp("biv_fine_p2") if comm.rank == 0 else None, root=0)
    geo = biv_ellipsoid(outdir, char_length=0.25, order=2, comm=comm)
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def reference_zip():
    """Path of the CobivecoX data zip; skips when it is not available (offline, no env var)."""
    from cardiac_coordinates import datasets

    try:
        return datasets.cobivecox_zip()
    except Exception as e:  # no env var / cache and no network
        pytest.skip(f"CobivecoX data not available: {e}")


#: the warning of the lambda optimisation on the reference meshes (docs/differences.md)
LAMBDA_WARNING = "Optimization of lambda failed"


@pytest.fixture(scope="session")
def cobivecox_reference(reference_zip, tmp_path_factory):
    """``case -> (case_dir, ours, coords)``: a CobivecoX reference case with the package defaults,
    ``ours`` from `compare.coordinates_for_case` and ``coords`` its `result.Coordinates`; shared by
    test_cobivecox and test_regions, so that each case is computed once. Only the latest case is
    kept (its mesh and functions are large): run a case's tests together, as pytest-xdist does
    with ``--dist loadgroup`` (`_xdist_groups`). A failure is kept too."""
    import warnings

    from cardiac_coordinates import datasets, inputs
    from cardiac_coordinates.compare import coordinates_for_case

    comm = MPI.COMM_WORLD
    root = comm.bcast(
        str(tmp_path_factory.mktemp("cobivecox_reference")) if comm.rank == 0 else None, root=0
    )
    latest: dict = {}

    def compute(case):
        case_dir = os.path.join(root, case)
        if comm.rank == 0 and not os.path.isdir(case_dir):
            datasets.extract_case(reference_zip, case, root)
        comm.barrier()
        mesh, ffun, markers = inputs.from_cobiveco_folder(case_dir, comm, case=case)
        result: dict = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=LAMBDA_WARNING)
            ours = coordinates_for_case(mesh, ffun, markers, result=result)
        return case_dir, ours, result["coordinates"]

    def get(case):
        if case not in latest:
            latest.clear()
            try:
                latest[case] = compute(case)
            except Exception as e:
                latest[case] = e
        if isinstance(latest[case], Exception):
            raise latest[case]
        return latest[case]

    return get


@contextlib.contextmanager
def _xdist_lock(path):
    """Hold an exclusive lock on the file ``path`` in a pytest-xdist worker, so that workers do
    not write the same cached files at once (POSIX ``flock``). Nothing otherwise: a run without
    xdist (also under mpirun) is one process per rank."""
    try:
        import fcntl
    except ImportError:  # Windows
        fcntl = None
    if fcntl is None or not os.environ.get("PYTEST_XDIST_WORKER"):
        yield
        return
    with open(path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _ukb_mean_geometry(request, tmp_path_factory, char_length, geometry="biv", cell_type=None):
    """The UKB mean shape (ED) meshed at ``char_length`` mm with cardiac-geometriesx and ukb-atlas,
    generated once and cached in the pytest cache (folder ``ukb_mean_ed_<char_length>``, or
    ``ukb_<geometry>_ed_<char_length>`` for another ``geometry`` such as ``"lv"``):
    (geometry, folder); the folder also holds ukb-atlas's ``landmarks_ED.json``."""
    cg_mesh = import_or_skip("cardiac_geometries.mesh")
    try:
        import ukb.cli  # noqa: F401
    except ImportError as e:
        pytest.skip(f"ukb-atlas is not installed: {e}")
    if shutil.which("gmsh") is None:
        try:
            import gmsh  # noqa: F401
        except ImportError:
            pytest.skip("gmsh is not available to mesh the UKB atlas")
    comm = MPI.COMM_WORLD
    outdir = None
    if comm.rank == 0:
        try:
            name = "mean" if geometry == "biv" else geometry
            if cell_type is not None:
                name = f"{name}_{cell_type}"
            outdir = str(request.config.cache.mkdir(f"ukb_{name}_ed_{char_length:g}"))
        except Exception:
            outdir = str(tmp_path_factory.mktemp("ukb_mean"))
    outdir = comm.bcast(outdir, root=0)
    kwargs = dict(
        char_length_max=char_length, char_length_min=char_length, create_fibers=False, comm=comm
    )
    if geometry != "biv":
        kwargs["geometry"] = geometry
    if cell_type is not None:
        kwargs["cell_type"] = cell_type
    with _xdist_lock(outdir.rstrip(os.sep) + ".lock"):
        # rank 0 decides for all: ranks that disagree (one reading the cached mesh, one meshing
        # anew, as when another session is still writing it) wait in different collectives forever
        reuse = comm.bcast(
            os.path.isfile(os.path.join(outdir, "info.json")) if comm.rank == 0 else None, root=0
        )
        try:
            geo = cg_mesh.ukb(outdir, reuse_mesh=reuse, **kwargs)
        except (ValueError, FileNotFoundError):  # an incompatible or incomplete earlier mesh
            geo = cg_mesh.ukb(outdir, reuse_mesh=False, **kwargs)
    return geo, outdir


@pytest.fixture(scope="session")
def ukb_mean_geo(request, tmp_path_factory):
    """The UKB mean shape (ED) with outflow tracts and valves at its default size
    (``char_length`` 5 mm, mean edge length 4.8 mm): (geometry, folder), see
    `_ukb_mean_geometry`. (On some fresh meshes the authors' start search of a CobivecoX bridge
    path fails and the fallback runs; docs/differences.md.)"""
    return _ukb_mean_geometry(request, tmp_path_factory, 5.0)


@pytest.fixture(scope="session")
def ukb_mean_3mm_geo(request, tmp_path_factory):
    """The UKB mean shape at ``char_length`` 3 mm: (geometry, folder), see `_ukb_mean_geometry`."""
    return _ukb_mean_geometry(request, tmp_path_factory, 3.0)


@pytest.fixture(scope="session")
def ukb_mean_3mm(ukb_mean_3mm_geo):
    """The UKB mean shape at ``char_length`` 3 mm (about 10 000 vertices, h 3.3 mm): the size at
    which the UVC runs (it needs at most 3.5 mm, docs/uvc.md). ``(mesh, ffun, markers)``."""
    geo, _ = ukb_mean_3mm_geo
    markers = {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}
    return geo.mesh, geo.ffun, markers


@pytest.fixture(scope="session")
def _ukb_lv_3mm_geo(request, tmp_path_factory):
    return _ukb_mean_geometry(request, tmp_path_factory, 3.0, geometry="lv")


@pytest.fixture(scope="session")
def ukb_lv_3mm(_ukb_lv_3mm_geo):
    """The UKB mean shape, LV only (``geometry="lv"``: LV_ENDO, EPI, RV_SEPTUM, SEPTAL_BRIDGE, MV,
    AV), at ``char_length`` 3 mm (about 5 800 vertices). ``(mesh, ffun, markers)``, markers
    ``name -> [tag]``."""
    geo, _ = _ukb_lv_3mm_geo
    markers = {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}
    return geo.mesh, geo.ffun, markers


@pytest.fixture(scope="session")
def ukb_lv_3mm_serial(_ukb_lv_3mm_geo):
    """The same mesh as `ukb_lv_3mm` (the same folder, not meshed again), whole on every rank
    (MPI.COMM_SELF): the serial reference."""
    Geometry = import_or_skip("cardiac_geometries.geometry").Geometry

    _, outdir = _ukb_lv_3mm_geo
    geo = Geometry.from_file(MPI.COMM_SELF, geometry_file(outdir))
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def ukb_mean(ukb_mean_geo):
    """The UKB mean shape: (mesh, ffun, markers) with markers ``name -> [tag]``."""
    geo, _ = ukb_mean_geo
    markers = {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}
    return geo.mesh, geo.ffun, markers


# Cobiveco's example geo1 (Apache 2.0, https://github.com/KIT-IBT/Cobiveco), pinned to a commit:
# heart.vtu (tetrahedra) and heart_for_UVC.vtp (its surface, point data ``class``: 1 base, 2 epi,
# 3 LV endo, 4 RV endo, 5 apex, 6 RV septum), the input of Cobiveco's own ``@uvc``.
GEO1_COMMIT = "e66790bb42442d06d2bf43250a422d6a15d3d4fc"
GEO1_URL = f"https://raw.githubusercontent.com/KIT-IBT/Cobiveco/{GEO1_COMMIT}/examples/geo1/"
GEO1_SHA256 = {
    "heart.vtu": "0db7eaa62bd346d67662f8e1d2f0bb1e6c9df1cc22f8bc0a2c6ad77cf3d03d08",
    "heart_for_UVC.vtp": "04bae9f1a9b2e5b56f893f7e51e91d59128e975c1faa3afde321d99c2af21b25",
}
GEO1_TAGS = {"LV_ENDO": 1, "RV_ENDO": 2, "EPI": 3, "BASE": 4}


def _geo1_folder():
    """Folder with Cobiveco's geo1 files: ``CARDIAC_COORDINATES_GEO1`` (a folder) if set, else
    ``~/.cache/cardiac-coordinates/cobiveco_geo1``, downloaded once and checked for sha256.
    Raises when the files cannot be had (the caller decides to skip or fail, on every rank)."""
    import hashlib
    import urllib.request
    from pathlib import Path

    def ok(p):
        return p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == GEO1_SHA256[p.name]

    env = os.environ.get("CARDIAC_COORDINATES_GEO1")
    if env:
        bad = [n for n in GEO1_SHA256 if not ok(Path(env) / n)]
        if bad:
            raise ValueError(
                f"CARDIAC_COORDINATES_GEO1={env}: {bad} missing or with a sha256 other than the "
                "pinned geo1 files"
            )
        return Path(env)
    folder = Path.home() / ".cache" / "cardiac-coordinates" / "cobiveco_geo1"
    folder.mkdir(parents=True, exist_ok=True)
    for name in GEO1_SHA256:
        if not ok(folder / name):
            part = folder / f"{name}.{os.getpid()}.part"  # one per process, as `_release_asset`
            urllib.request.urlretrieve(GEO1_URL + name, part)  # noqa: S310 (fixed https URL)
            digest = hashlib.sha256(part.read_bytes()).hexdigest()
            if digest != GEO1_SHA256[name]:
                part.unlink()
                raise ValueError(f"{name}: sha256 {digest} differs from the pinned geo1 file")
            part.replace(folder / name)
    return folder


def _geo1_folder_collective(comm):
    """`_geo1_folder` on rank 0, its folder or error broadcast: every rank skips (or fails on CI,
    ``CI`` set) with the same decision, so no rank waits in a collective alone."""
    folder, error = None, None
    if comm.rank == 0:
        try:
            folder = str(_geo1_folder())
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
    folder, error = comm.bcast((folder, error), root=0)
    if error is not None:
        if os.environ.get("CI"):
            raise RuntimeError(f"Cobiveco geo1 not available: {error}")
        pytest.skip(f"Cobiveco geo1 not available: {error}")
    return folder


def _load_geo1(comm, folder):
    """Cobiveco's geo1 on ``comm`` as (mesh, ffun, markers, septum): facet tags LV_ENDO,
    RV_ENDO (with the septal part), EPI, BASE from the surface classes, and ``septum`` the owned
    facets of class 6 (Cobiveco's RV septum, the reference). A facet's class is the class of its
    three vertices; a facet with mixed classes (on a rim) takes the largest (6 counts as 4 there,
    5 as 2): the lower class wins at a rim vertex in Cobiveco, so the largest is the facet's own
    surface."""
    import basix.ufl
    import dolfinx
    import numpy as np
    import ufl
    from scipy.spatial import cKDTree

    vtk = pytest.importorskip("vtk")  # the same outcome on every rank
    from vtk.util.numpy_support import vtk_to_numpy

    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(os.path.join(folder, "heart.vtu"))
    r.Update()
    grid = r.GetOutput()
    s = vtk.vtkXMLPolyDataReader()
    s.SetFileName(os.path.join(folder, "heart_for_UVC.vtp"))
    s.Update()
    surf = s.GetOutput()
    surf_x = vtk_to_numpy(surf.GetPoints().GetData()).astype(np.float64)
    surf_class = vtk_to_numpy(surf.GetPointData().GetArray("class")).astype(np.int64)

    if comm.rank == 0:
        x = vtk_to_numpy(grid.GetPoints().GetData()).astype(np.float64)
        cells = vtk_to_numpy(grid.GetCells().GetConnectivityArray()).astype(np.int64)
        cells = cells.reshape(-1, 4)
    else:
        x, cells = np.empty((0, 3)), np.empty((0, 4), dtype=np.int64)
    element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    mesh = dolfinx.mesh.create_mesh(comm, cells, ufl.Mesh(element), x)

    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    geom = dolfinx.mesh.entities_to_geometry(mesh, fdim, facets)
    dist, idx = cKDTree(surf_x).query(mesh.geometry.x[geom.ravel()])
    # the vtp points are float32 copies of the vtu points
    worst = comm.allreduce(float(dist.max()) if dist.size else 0.0, op=MPI.MAX)
    if worst > 1e-3:
        raise ValueError(f"geo1: a boundary vertex is {worst} from the surface points")
    vclass = surf_class[idx].reshape(-1, 3)
    septum = facets[(vclass == 6).all(axis=1)]
    fclass = np.where(vclass == 6, 4, np.where(vclass == 5, 2, vclass)).max(axis=1)
    to_tag = {3: GEO1_TAGS["LV_ENDO"], 4: GEO1_TAGS["RV_ENDO"], 2: GEO1_TAGS["EPI"]}
    to_tag[1] = GEO1_TAGS["BASE"]
    values = np.array([to_tag[c] for c in fclass], dtype=np.int32)
    order = np.argsort(facets)
    ffun = dolfinx.mesh.meshtags(mesh, fdim, facets[order], values[order])
    n_owned = mesh.topology.index_map(fdim).size_local
    markers = {k: (v, 2) for k, v in GEO1_TAGS.items()}
    return mesh, ffun, markers, np.sort(septum[septum < n_owned]).astype(np.int32)


@pytest.fixture(scope="session")
def _geo1_folder_path():
    return _geo1_folder_collective(MPI.COMM_WORLD)


@pytest.fixture(scope="session")
def geo1(_geo1_folder_path):
    """Cobiveco's geo1 on COMM_WORLD: (mesh, ffun, markers, septum), see `_load_geo1`."""
    return _load_geo1(MPI.COMM_WORLD, _geo1_folder_path)


@pytest.fixture(scope="session")
def geo1_serial(_geo1_folder_path):
    """The same mesh as `geo1`, whole on every rank (MPI.COMM_SELF): the serial reference."""
    return _load_geo1(MPI.COMM_SELF, _geo1_folder_path)


def _geo1_apex_point(folder):
    """geo1's own apex point (class 5 of heart_for_UVC.vtp, the apex of ``@uvc``'s input), (3,):
    the vertex of heart.vtu nearest it (the vtp points are float32 copies)."""
    import numpy as np
    from scipy.spatial import cKDTree

    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy

    s = vtk.vtkXMLPolyDataReader()
    s.SetFileName(os.path.join(folder, "heart_for_UVC.vtp"))
    s.Update()
    surf = s.GetOutput()
    sx = vtk_to_numpy(surf.GetPoints().GetData()).astype(np.float64)
    cls = vtk_to_numpy(surf.GetPointData().GetArray("class"))
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(os.path.join(folder, "heart.vtu"))
    r.Update()
    x = vtk_to_numpy(r.GetOutput().GetPoints().GetData()).astype(np.float64)
    (apex,) = sx[cls == 5]
    return x[cKDTree(x).query(apex)[1]]


@pytest.fixture(scope="session")
def geo1_apex(_geo1_folder_path):
    """geo1's own apex point (3,), see `_geo1_apex_point`."""
    return _geo1_apex_point(_geo1_folder_path)


def _geo1_uvc_inputs(comm, folder):
    """geo1 as the inputs of the ``@uvc`` comparison: ``(mesh, ffun, markers, apex)`` with
    ``@uvc``'s own septum (class 6) tagged RV_SEPTUM (5) and geo1's own apex (`_geo1_apex_point`),
    so that both codes get the same septum and apex."""
    import dolfinx
    import numpy as np

    mesh, ffun, markers, septum = _load_geo1(comm, folder)
    values = ffun.values.copy()
    values[np.isin(ffun.indices, septum)] = 5
    tags = dolfinx.mesh.meshtags(mesh, ffun.dim, ffun.indices, values)
    return mesh, tags, {**markers, "RV_SEPTUM": (5, 2)}, _geo1_apex_point(folder)


@pytest.fixture(scope="session")
def geo1_uvc(_geo1_folder_path):
    """geo1 for the ``@uvc`` comparison, see `_geo1_uvc_inputs`."""
    return _geo1_uvc_inputs(MPI.COMM_WORLD, _geo1_folder_path)


# --- hexahedral meshes (cardiac-geometriesx >= 0.27, cell_type="hexahedron") --------------------


def _hex_geo(tmp_path_factory, name, make):
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmp_path_factory.mktemp(name) if comm.rank == 0 else None, root=0)
    return make(outdir, comm), outdir


def _serial(outdir, markers):
    Geometry = import_or_skip("cardiac_geometries.geometry").Geometry
    geo = Geometry.from_file(MPI.COMM_SELF, geometry_file(outdir))
    return geo.mesh, geo.ffun, markers(geo)


@pytest.fixture(scope="session")
def _hex_biv_geo(tmp_path_factory):
    cg = import_or_skip("cardiac_geometries.mesh")
    return _hex_geo(
        tmp_path_factory,
        "hex_biv",
        lambda d, comm: cg.biv_ellipsoid(
            d, char_length=0.25, cell_type="hexahedron", create_fibers=False, comm=comm
        ),
    )


@pytest.fixture(scope="session")
def hex_biv(_hex_biv_geo):
    """Hexahedral BiV ellipsoid (char_length 0.25): (mesh, ffun, markers) with LV_ENDO, RV_ENDO,
    EPI, BASE."""
    geo, _ = _hex_biv_geo
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def hex_biv_serial(_hex_biv_geo):
    """The same mesh as `hex_biv`, whole on every rank (MPI.COMM_SELF)."""
    return _serial(_hex_biv_geo[1], _facet_markers)


@pytest.fixture(scope="session")
def _hex_lv_geo(tmp_path_factory):
    cg = import_or_skip("cardiac_geometries.mesh")
    return _hex_geo(
        tmp_path_factory,
        "hex_lv",
        lambda d, comm: cg.lv_ellipsoid(
            d, psize_ref=3, cell_type="hexahedron", create_fibers=False, comm=comm
        ),
    )


@pytest.fixture(scope="session")
def hex_lv(_hex_lv_geo):
    """Hexahedral LV ellipsoid (psize_ref 3): (mesh, ffun, markers) with ENDO, EPI, BASE."""
    geo, _ = _hex_lv_geo
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def hex_lv_serial(_hex_lv_geo):
    return _serial(_hex_lv_geo[1], _facet_markers)


def _ukb_markers(geo):
    return {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}


@pytest.fixture(scope="session")
def _hex_ukb_geo(request, tmp_path_factory):
    return _ukb_mean_geometry(request, tmp_path_factory, 5.0, cell_type="hexahedron")


@pytest.fixture(scope="session")
def hex_ukb(_hex_ukb_geo):
    """The UKB mean shape (ED) with valves, hexahedral: (mesh, ffun, markers), markers
    ``name -> [tag]``."""
    geo, _ = _hex_ukb_geo
    return geo.mesh, geo.ffun, _ukb_markers(geo)


@pytest.fixture(scope="session")
def hex_ukb_serial(_hex_ukb_geo):
    return _serial(_hex_ukb_geo[1], _ukb_markers)


@pytest.fixture(scope="session")
def _hex_ukb_order2_geo(request, tmp_path_factory):
    cg = import_or_skip("cardiac_geometries.mesh")
    try:
        import ukb.cli  # noqa: F401
    except ImportError as e:
        pytest.skip(f"ukb-atlas is not installed: {e}")
    return _hex_geo(
        tmp_path_factory,
        "hex_ukb_order2",
        lambda d, comm: cg.ukb(d, cell_type="hexahedron", order=2, create_fibers=False, comm=comm),
    )


@pytest.fixture(scope="session")
def hex_ukb_order2(_hex_ukb_order2_geo):
    """The UKB mean shape with valves, hexahedral, geometry order 2."""
    geo, _ = _hex_ukb_order2_geo
    return geo.mesh, geo.ffun, _ukb_markers(geo)


@pytest.fixture(scope="session")
def hex_lv_order2(tmp_path_factory):
    """Hexahedral LV ellipsoid (psize_ref 3) with geometry order 2: (mesh, ffun, markers)."""
    cg = import_or_skip("cardiac_geometries.mesh")
    geo, _ = _hex_geo(
        tmp_path_factory,
        "hex_lv_order2",
        lambda d, comm: cg.lv_ellipsoid(
            d, psize_ref=3, order=2, cell_type="hexahedron", create_fibers=False, comm=comm
        ),
    )
    return geo.mesh, geo.ffun, _facet_markers(geo)
