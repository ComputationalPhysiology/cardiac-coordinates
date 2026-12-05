"""Biventricular cardiac coordinates on FEniCSx (a port of Cobiveco and CobivecoX)."""

from email.utils import parseaddr
from importlib.metadata import metadata

_meta = metadata("cardiac-coordinates")
__version__ = _meta["Version"]
__program_name__ = _meta["Name"]
__author__, __email__ = parseaddr(_meta["Author-email"])
__license__ = _meta["License-Expression"]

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
