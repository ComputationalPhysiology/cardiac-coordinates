import numpy as np
import pytest

from cardiac_coordinates.compare import error_stats


def test_error_stats_bands():
    theirs = np.zeros(6)
    ours = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    dist = np.array([0.1, 0.5, 1.5, 3.0, 5.0, 9.0])
    s = error_stats(ours, theirs, distance=dist, h=1.0)
    assert s["all"]["max"] == pytest.approx(0.6)
    assert s["all"]["median"] == pytest.approx(0.35)
    first = list(s["bands"].values())
    assert [b["n"] for b in first] == [1, 1, 1, 1, 2]
    assert first[4]["median"] == pytest.approx(0.55)


def test_error_stats_circular_and_empty():
    s = error_stats(np.array([0.95]), np.array([0.05]), circular=True)
    assert s["all"]["max"] == pytest.approx(0.1)
    s = error_stats(np.array([0.1]), np.array([0.0]), distance=np.array([0.0]), h=1.0)
    assert s["bands"]["[4h,inf)"]["n"] == 0


def test_error_stats_circular_beyond_one_period():
    s = error_stats(np.array([1.45, 1.0, 0.05]), np.array([0.05, 0.0, 1.05]), circular=True)
    assert s["all"]["max"] == pytest.approx(0.4)
    assert s["all"]["median"] == pytest.approx(0.0, abs=1e-12)
