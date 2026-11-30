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
