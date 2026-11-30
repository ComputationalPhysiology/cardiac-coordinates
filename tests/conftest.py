import os
import shutil

from mpi4py import MPI

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run the slow reference tests"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: reference comparison (needs --runslow)")
    config.addinivalue_line("markers", "mpi: must also pass under mpirun -n 2")


def pytest_collection_modifyitems(config, items):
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
    from cardiac_geometries.mesh import biv_ellipsoid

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
    from cardiac_geometries.geometry import Geometry

    _, outdir = _biv_flat_geo
    geo = Geometry.from_folder(MPI.COMM_SELF, outdir)
    return geo.mesh, geo.ffun, _facet_markers(geo)


@pytest.fixture(scope="session")
def _biv_fine_geo(tmp_path_factory):
    from cardiac_geometries.mesh import biv_ellipsoid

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
    from cardiac_geometries.geometry import Geometry

    _, outdir = _biv_fine_geo
    geo = Geometry.from_folder(MPI.COMM_SELF, outdir)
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


def _pinned_meshes_archive():
    """Path of the pinned-mesh archive in ``~/.cache/cardiac-coordinates``, downloaded once and
    checked for size and sha256. Skips when it cannot be downloaded, except on CI (``CI`` set),
    where a missing archive is an error rather than a silently skipped test."""
    import hashlib
    import urllib.request
    from pathlib import Path

    def check(p):
        data = p.read_bytes()
        if (
            len(data) != PINNED_MESHES_SIZE
            or hashlib.sha256(data).hexdigest() != PINNED_MESHES_SHA256
        ):
            raise ValueError(f"{p}: size or sha256 differs from the pinned biv_fine meshes")

    target = Path.home() / ".cache" / "cardiac-coordinates" / "biv_fine_meshes.tar.gz"
    if not target.is_file():
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(".part")
            urllib.request.urlretrieve(PINNED_MESHES_URL, part)  # noqa: S310 (fixed https URL)
            check(part)
            part.replace(target)
        except Exception as e:
            if os.environ.get("CI"):
                raise
            pytest.skip(f"pinned biv_fine meshes not available: {e}")
    check(target)
    return target


@pytest.fixture(scope="session")
def biv_fine_pinned_pair(tmp_path_factory):
    """The pinned biv_fine meshes, serial: ((mesh, ffun, markers) for degree 1, the same for
    degree 2)."""
    import tarfile

    from cardiac_geometries import utils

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


@pytest.fixture(scope="session")
def biv_fine_p2(_biv_fine_geo, tmp_path_factory):
    """The `biv_fine` BiV with geometry degree 2 (the same vertices plus mid-edge nodes)."""
    from cardiac_geometries.mesh import biv_ellipsoid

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


@pytest.fixture(scope="session")
def ukb_mean_geo(request, tmp_path_factory):
    """The UKB mean shape (ED) with outflow tracts and valves, generated once with
    cardiac-geometriesx and ukb-atlas at its default size (``char_length`` 5 mm, mean edge length
    4.8 mm) and cached in the pytest cache: (geometry, folder); the folder also holds ukb-atlas's
    ``landmarks_ED.json``. (At 10 mm, h 6.0 mm, the CobivecoX bridge paths find no start vertex
    connected to the other valve: the wall is about one cell thick; docs/differences.md.)"""
    cg_mesh = pytest.importorskip("cardiac_geometries.mesh")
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
            outdir = str(request.config.cache.mkdir("ukb_mean_ed_5"))
        except Exception:
            outdir = str(tmp_path_factory.mktemp("ukb_mean"))
    outdir = comm.bcast(outdir, root=0)
    reuse = os.path.isfile(os.path.join(outdir, "info.json"))
    kwargs = dict(char_length_max=5.0, char_length_min=5.0, create_fibers=False, comm=comm)
    try:
        geo = cg_mesh.ukb(outdir, reuse_mesh=reuse, **kwargs)
    except (ValueError, FileNotFoundError):  # an incompatible or incomplete earlier mesh
        geo = cg_mesh.ukb(outdir, reuse_mesh=False, **kwargs)
    return geo, outdir


@pytest.fixture(scope="session")
def ukb_mean(ukb_mean_geo):
    """The UKB mean shape: (mesh, ffun, markers) with markers ``name -> [tag]``."""
    geo, _ = ukb_mean_geo
    markers = {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}
    return geo.mesh, geo.ffun, markers
