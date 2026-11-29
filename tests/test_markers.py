import pytest

from cardiac_coordinates.markers import (
    DEFAULT_NAMES,
    Boundaries,
    boundaries_from_markers,
    detect_variant,
)

BASIC = {"LV_ENDO": (1, 2), "RV_ENDO": (2, 2), "EPI": (3, 2)}
VALVES = {"MV": [4], "AV": [5], "TV": [6], "PV": [7]}


def test_detect_cobiveco():
    b = boundaries_from_markers({**BASIC, "BASE": (4, 2)})
    assert b == Boundaries(1, 2, 3, 4, None, None, None, None)
    assert b.valves == {}
    assert detect_variant(b) == "cobiveco"


def test_detect_cobivecox():
    b = boundaries_from_markers({**BASIC, **VALVES})
    assert b.base is None
    assert b.valves == {"mv": 4, "av": 5, "tv": 6, "pv": 7}
    assert detect_variant(b) == "cobivecox"
    b = boundaries_from_markers({**BASIC, **VALVES, "BASE": [8]})
    assert b.base == 8
    assert detect_variant(b) == "cobivecox"
    assert detect_variant(b, "cobiveco") == "cobiveco"


def test_partial_valves_error():
    markers = {**BASIC, "MV": [4], "AV": [5], "TV": [6]}
    with pytest.raises(ValueError, match="PV"):
        boundaries_from_markers(markers)


def test_cobiveco_needs_base():
    b = boundaries_from_markers(BASIC)
    with pytest.raises(ValueError, match="BASE"):
        detect_variant(b)
    b = boundaries_from_markers({**BASIC, **VALVES})
    with pytest.raises(ValueError, match="BASE"):
        detect_variant(b, "cobiveco")


def test_force_cobivecox_without_valves_error():
    b = boundaries_from_markers({**BASIC, "BASE": [4]})
    with pytest.raises(ValueError, match="valves"):
        detect_variant(b, "cobivecox")


def test_remap_names():
    markers = {"LV": (1, 2), "RV": (2, 2), "EPI": (3, 2), "BASE": (4, 2)}
    b = boundaries_from_markers(markers, names={"lv_endo": "LV", "rv_endo": "RV"})
    assert (b.lv_endo, b.rv_endo, b.epi, b.base) == (1, 2, 3, 4)
    assert DEFAULT_NAMES["lv_endo"] == "LV_ENDO"
    with pytest.raises(ValueError, match="unknown"):
        boundaries_from_markers(markers, names={"foo": "LV"})


def test_missing_required_error():
    with pytest.raises(ValueError, match=r"epi.*EPI"):
        boundaries_from_markers({"LV_ENDO": [1], "RV_ENDO": [2], "BASE": [4]})


def test_non_facet_marker_error():
    with pytest.raises(ValueError, match="facet"):
        boundaries_from_markers({**BASIC, "BASE": (4, 3)})
