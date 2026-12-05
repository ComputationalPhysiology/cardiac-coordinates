"""LV-only inputs: `LVBoundaries`, `lv_boundaries`, `is_lv_only`, `untagged_boundary_facets`."""

from mpi4py import MPI

import pytest

from cardiac_coordinates.uvc.inputs import (
    LV_NAMES,
    LVBoundaries,
    is_lv_only,
    lv_boundaries,
    untagged_boundary_facets,
)

UKB = {
    "LV_ENDO": (1, 2),
    "EPI": (2, 2),
    "RV_SEPTUM": (3, 2),
    "SEPTAL_BRIDGE": (4, 2),
    "MV": (5, 2),
    "AV": (6, 2),
}


def test_lv_names():
    assert list(LV_NAMES) == ["lv_endo", "epi", "base", "mv", "av", "rv_septum", "septal_bridge"]
    assert all(v == v.upper() for v in LV_NAMES.values())


def test_lv_boundaries_ukb_markers():
    b = lv_boundaries(UKB)
    assert isinstance(b, LVBoundaries)
    assert (b.lv_endo, b.epi, b.mv, b.av) == (1, 2, 5, 6)
    assert (b.rv_septum, b.septal_bridge, b.base) == (3, 4, None)
    assert set(b.valves) == {"mv", "av"}
    assert b.valves == {"mv": 5, "av": 6}
    assert sorted(b.rv_facing) == [3, 4]
    cb = b.cobiveco()
    assert cb.rv_endo is None
    assert (cb.lv_endo, cb.epi, cb.mv, cb.av, cb.base) == (1, 2, 5, 6, None)


def test_lv_boundaries_flat_base():
    b = lv_boundaries({"LV_ENDO": (1, 2), "EPI": (2, 2), "BASE": (3, 2)})
    assert b.base == 3
    assert b.valves == {}
    assert b.rv_facing == []
    assert b.cobiveco().base == 3


def test_lv_boundaries_names():
    markers = {"ENDO": [1], "EPI": [2], "BASE": [3], "SB": [4]}
    b = lv_boundaries(markers, {"lv_endo": "ENDO", "septal_bridge": "SB"})
    assert (b.lv_endo, b.septal_bridge, b.rv_facing) == (1, 4, [4])


def test_lv_boundaries_rejects():
    ok = {"LV_ENDO": (1, 2), "EPI": (2, 2), "BASE": (3, 2)}
    bad = [
        ({"EPI": (2, 2), "BASE": (3, 2)}, None),
        ({"LV_ENDO": (1, 2), "BASE": (3, 2)}, None),
        ({"LV_ENDO": (1, 2), "EPI": (2, 2)}, None),
        ({"LV_ENDO": (1, 2), "EPI": (2, 2), "MV": (5, 2)}, None),
        ({**ok, "TV": (7, 2)}, None),
        ({**ok, "PV": (7, 2)}, None),
        (ok, {"nonsense": "X"}),
    ]
    for markers, names in bad:
        with pytest.raises(ValueError):
            lv_boundaries(markers, names)
    with pytest.raises(ValueError, match="no RV_ENDO marker.*rv_endo"):
        lv_boundaries({**ok, "TV": (7, 2)})


def test_is_lv_only():
    assert not is_lv_only({**UKB, "RV_ENDO": (7, 2)})
    assert is_lv_only(UKB)
    assert not is_lv_only({"RVE": (7, 2)}, {"rv_endo": "RVE"})
    assert is_lv_only({"RV_ENDO": (7, 2)}, {"rv_endo": "RVE"})


@pytest.mark.mpi
def test_untagged_boundary_facets(lv_ellipsoid, lv_ellipsoid_serial):
    mesh, ffun, markers = lv_ellipsoid
    smesh, sffun, _ = lv_ellipsoid_serial
    m = {k: v[0] for k, v in markers.items()}
    assert set(m) == {"ENDO", "EPI", "BASE"}
    full = [m["ENDO"], m["EPI"], m["BASE"]]
    short = [m["ENDO"], m["EPI"]]
    assert untagged_boundary_facets(mesh, ffun, full) == 0
    n = untagged_boundary_facets(mesh, ffun, short)
    assert n > 0
    assert untagged_boundary_facets(smesh, sffun, short) == n
    assert untagged_boundary_facets(smesh, sffun, full) == 0
    assert MPI.COMM_WORLD.allreduce(n, op=MPI.MAX) == n


def test_lv_boundaries_unknown_key_lists_every_valid_key():
    """The message lists the BiV keys an LV-only mesh accepts too (rv_endo, tv, pv)."""
    ok = {"LV_ENDO": (1, 2), "EPI": (2, 2), "BASE": (3, 2)}
    with pytest.raises(ValueError, match=r"valid keys are \[.*'pv'.*'rv_endo'.*'tv'\]"):
        lv_boundaries(ok, {"nonsense": "X"})
