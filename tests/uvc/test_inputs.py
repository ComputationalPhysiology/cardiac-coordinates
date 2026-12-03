import numpy as np
import pytest

from cardiac_coordinates.result import METHODS, CardiacCoordinates
from cardiac_coordinates.uvc import UVC, UVCBoundaries, boundaries
from cardiac_coordinates.uvc.inputs import RV_SEPTUM

BASE = {"LV_ENDO": (1, 2), "RV_ENDO": (2, 2), "EPI": (3, 2), "BASE": (4, 2)}
VALVES = {"MV": (5, 2), "AV": (6, 2), "TV": (7, 2), "PV": (8, 2)}
NO_BASE = {k: BASE[k] for k in ("LV_ENDO", "RV_ENDO", "EPI")}


def test_boundaries_without_septum():
    b = boundaries(BASE)
    assert isinstance(b, UVCBoundaries)
    assert (b.lv_endo, b.rv_endo, b.epi, b.base) == (1, 2, 3, 4)
    assert b.rv_septum is None
    assert b.valves == {}


def test_boundaries_with_septum():
    b = boundaries({**BASE, RV_SEPTUM: (9, 2)})
    assert b.rv_septum == 9


def test_boundaries_names_remap_septum_and_list_markers():
    b = boundaries({**BASE, "SEPT": [9]}, names={"rv_septum": "SEPT", "epi": "EPI"})
    assert b.rv_septum == 9


def test_boundaries_named_septum_missing_raises():
    # a septum name given explicitly must exist (the default name may be absent)
    with pytest.raises(ValueError, match="SEPT"):
        boundaries(BASE, names={"rv_septum": "SEPT"})


def test_boundaries_valves_without_base():
    b = boundaries({**NO_BASE, **VALVES})
    assert b.base is None
    assert b.valves == {"mv": 5, "av": 6, "tv": 7, "pv": 8}


def test_boundaries_neither_base_nor_valves_raises():
    with pytest.raises(ValueError, match="base"):
        boundaries(NO_BASE)


def test_boundaries_partial_valves_raise():
    with pytest.raises(ValueError, match="valve"):
        boundaries({**NO_BASE, "MV": (5, 2)})


def test_boundaries_unknown_name_key():
    with pytest.raises(ValueError, match="nonsense"):
        boundaries(BASE, names={"nonsense": "X"})


def test_boundaries_septum_dimension_must_be_facet():
    with pytest.raises(ValueError, match="dimension"):
        boundaries({**BASE, RV_SEPTUM: (9, 3)})


def test_uvc_is_registered():
    assert METHODS["uvc"] is UVC
    assert UVC.method == "uvc"
    assert issubclass(UVC, CardiacCoordinates)


def test_uvc_fields(biv_flat):
    import dolfinx

    mesh, ffun, markers = biv_flat
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    f = {k: dolfinx.fem.Function(V) for k in ("z", "rho", "phi", "nu", "phi_sin", "phi_cos")}
    kw = dict(
        mesh=mesh,
        ffun=ffun,
        markers=markers,
        laplace={},
        options={},
        version="0",
        septum_facets=np.zeros(0, dtype=np.int32),
        apex=np.zeros(3),
        info={},
        **f,
    )
    c = UVC(bridge=None, **kw)
    assert list(c.fields()) == ["z", "rho", "phi", "nu", "phi_sin", "phi_cos"]
    b = dolfinx.fem.Function(V)
    c = UVC(bridge=b, **kw)
    assert list(c.fields()) == ["z", "rho", "phi", "nu", "phi_sin", "phi_cos", "bridge"]
    assert c.fields()["bridge"] is b
