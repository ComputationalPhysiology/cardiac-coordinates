from mpi4py import MPI

import pytest

from cardiac_coordinates import datasets
from cardiac_coordinates.compare import compare_case

pytestmark = pytest.mark.slow

CASES = datasets.COBIVECOX_CASES


@pytest.fixture(scope="module")
def stats(reference_zip):
    cache: dict = {}

    def get(case):
        if case not in cache:
            cache[case] = compare_case(reference_zip, case, MPI.COMM_WORLD, cobivecox=False)
        return cache[case]

    return get


@pytest.mark.parametrize("case", CASES)
def test_reference_tv_exact(stats, case):
    assert stats(case)["tv_mismatch"] == 0


@pytest.mark.parametrize("case", CASES)
def test_reference_tm(stats, case):
    beyond = stats(case)["tm_beyond_2h"]
    assert beyond["n"] > 0
    print(f"{case}: tm beyond 2h {beyond}; bands {stats(case)['tm']['bands']}")
    assert beyond["median"] <= 1e-3
