import numpy as np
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


def test_list_tag_dim_from_a_geometry_folder():
    """cardiac-geometriesx's markers loaded from JSON are ``[tag, dim]`` lists."""
    b = boundaries_from_markers({"LV_ENDO": [1, 2], "RV_ENDO": [2, 2], "EPI": [3, 2]})
    assert (b.lv_endo, b.rv_endo, b.epi) == (1, 2, 3)


def test_bare_int_and_numpy_tags():
    import numpy as np

    b = boundaries_from_markers({"LV_ENDO": 1, "RV_ENDO": np.int32(2), "EPI": np.array([3])})
    assert (b.lv_endo, b.rv_endo, b.epi) == (1, 2, 3)


@pytest.mark.parametrize("value", [[3, 5], (3, 5), [3, 5, 6], np.array([3, 5, 6])])
def test_several_tags_per_surface_error(value):
    """Several tags for one surface are not supported: an error, not the first tag alone."""
    with pytest.raises(ValueError, match="one tag per surface"):
        boundaries_from_markers({**BASIC, "EPI": value})


@pytest.mark.parametrize("value", ["EPI", None, 2.5, []])
def test_malformed_marker_error(value):
    with pytest.raises(ValueError, match="'EPI'"):
        boundaries_from_markers({**BASIC, "EPI": value})
