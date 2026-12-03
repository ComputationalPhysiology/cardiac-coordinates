"""The UVC tests run `biv_fine` on the pinned mesh: the junction curves of this coarse BiV depend on
the gmsh that meshes it (two pieces each with gmsh 4.15.2, one on the CI image, 2026-12-02), so the
splits and bounds measured on it hold on this mesh only."""

import pytest


@pytest.fixture(scope="session")
def biv_fine(biv_fine_pinned):
    return biv_fine_pinned


@pytest.fixture(scope="session")
def biv_fine_serial(biv_fine_pinned_serial):
    return biv_fine_pinned_serial
