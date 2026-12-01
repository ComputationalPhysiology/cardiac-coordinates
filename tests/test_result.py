import dataclasses
import warnings

import pytest

from cardiac_coordinates import CardiacCoordinates, Coordinates, compute
from cardiac_coordinates.result import METHODS

LAMBDA = "Optimization of lambda failed"


@pytest.fixture(scope="module")
def flat(biv_flat):
    mesh, ffun, markers = biv_flat
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=LAMBDA)
        return compute(mesh, ffun, markers)


def test_coordinates_is_cardiac_coordinates(flat):
    assert issubclass(Coordinates, CardiacCoordinates)
    assert isinstance(flat, CardiacCoordinates)
    assert Coordinates.method == "cobiveco"
    assert METHODS["cobiveco"] is Coordinates
    base = {f.name for f in dataclasses.fields(CardiacCoordinates)}
    assert base == {"mesh", "ffun", "markers", "laplace", "options", "version", "regions"}
    assert "variant" not in base
    assert "variant" in {f.name for f in dataclasses.fields(Coordinates)}
