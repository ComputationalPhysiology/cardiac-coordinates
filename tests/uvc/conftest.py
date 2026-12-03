"""The UVC tests run `biv_fine` on the pinned mesh: the junction curves of this coarse BiV depend on
the gmsh that meshes it (two pieces each with gmsh 4.15.2, one on the CI image, 2026-12-02), so the
splits and bounds measured on it hold on this mesh only. They run the UKB mean shape at 3 mm on a
pinned mesh too, because on some gmsh runs a valve bridge cannot be cut (docs/uvc.md)."""

import pytest


@pytest.fixture(scope="session")
def biv_fine(biv_fine_pinned):
    return biv_fine_pinned


@pytest.fixture(scope="session")
def biv_fine_serial(biv_fine_pinned_serial):
    return biv_fine_pinned_serial


@pytest.fixture(scope="session")
def ukb_mean_3mm(ukb_mean_3mm_pinned):
    return ukb_mean_3mm_pinned


@pytest.fixture(scope="session")
def ukb_mean_3mm_serial(ukb_mean_3mm_pinned_serial):
    return ukb_mean_3mm_pinned_serial
