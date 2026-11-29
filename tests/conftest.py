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


@pytest.fixture(scope="session")
def biv_flat(tmp_path_factory):
    """Coarse BiV ellipsoid: (mesh, ffun, markers) with LV_ENDO, RV_ENDO, EPI, BASE."""
    from cardiac_geometries.mesh import biv_ellipsoid

    outdir = tmp_path_factory.mktemp("biv_flat")
    geo = biv_ellipsoid(outdir, char_length=0.4, comm=MPI.COMM_WORLD)
    rename = {"LV": "LV_ENDO", "RV": "RV_ENDO"}
    markers = {rename.get(k, k): v for k, v in geo.markers.items() if v[1] == 2}
    return geo.mesh, geo.ffun, markers
