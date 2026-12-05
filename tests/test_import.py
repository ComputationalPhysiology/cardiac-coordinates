from importlib.metadata import PackageNotFoundError, version

import pytest

import cardiac_coordinates

try:
    version("cardiac-coordinates")
    INSTALLED = True
except PackageNotFoundError:
    INSTALLED = False
installed = pytest.mark.skipif(not INSTALLED, reason="needs the installed distribution")


@installed
def test_version():
    assert cardiac_coordinates.__version__ == version("cardiac-coordinates")


@installed
def test_metadata():
    assert cardiac_coordinates.__program_name__ == "cardiac-coordinates"
    assert cardiac_coordinates.__author__ == "Henrik Finsberg"
    assert cardiac_coordinates.__email__ == "henriknf@simula.no"
    assert cardiac_coordinates.__license__ == "Apache-2.0"


def test_metadata_without_installed_distribution(monkeypatch):
    """The source tree on PYTHONPATH (no installed distribution) still imports."""

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(cardiac_coordinates, "metadata", missing)
    version, name, author, email, license_ = cardiac_coordinates._package_metadata()
    assert (version, name) == ("0.0.0+unknown", "cardiac-coordinates")
    assert (author, email, license_) == ("", "", "")
