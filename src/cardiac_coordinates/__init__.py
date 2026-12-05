"""Biventricular cardiac coordinates on FEniCSx (a port of Cobiveco and CobivecoX)."""

from email.utils import parseaddr
from importlib.metadata import PackageNotFoundError, metadata


def _package_metadata() -> tuple[str, str, str, str, str]:
    """Version, name, author, email and license from the installed package metadata. Without
    an installed distribution (the source tree on ``PYTHONPATH``) the version is
    ``0.0.0+unknown`` and the other fields are empty, so the package still imports."""
    try:
        meta = metadata("cardiac-coordinates")
    except PackageNotFoundError:
        return "0.0.0+unknown", "cardiac-coordinates", "", "", ""
    author, email = parseaddr(meta["Author-email"])
    return meta["Version"], meta["Name"], author, email, meta["License-Expression"]


__version__, __program_name__, __author__, __email__, __license__ = _package_metadata()

from . import aha, uvc  # noqa: E402, F401  (`aha`: template regions; `uvc` registers the UVC result class)
from .bridges import BridgePathError  # noqa: E402
from .inputs import from_cobiveco_folder, read  # noqa: E402
from .io import load, save  # noqa: E402
from .regions import region_markers, regions  # noqa: E402
from .result import CardiacCoordinates, Coordinates, compute  # noqa: E402

__all__ = [
    "BridgePathError",
    "CardiacCoordinates",
    "Coordinates",
    "__author__",
    "__email__",
    "__license__",
    "__program_name__",
    "__version__",
    "compute",
    "from_cobiveco_folder",
    "load",
    "read",
    "region_markers",
    "regions",
    "save",
]
