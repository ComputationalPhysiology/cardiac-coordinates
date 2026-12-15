"""The CobivecoX reference data (Zenodo 10.5281/zenodo.10577973, CC BY 4.0)."""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

__all__ = ["COBIVECOX_CASES", "cobivecox_zip", "extract_case"]

COBIVECOX_FILE = "CobivecoX_TOF_patient_specific_data.zip"
COBIVECOX_URL = f"https://zenodo.org/records/10577973/files/{COBIVECOX_FILE}?download=1"
COBIVECOX_SIZE = 195_883_497
#: seconds a blocking socket operation of the download may take before it fails
DOWNLOAD_TIMEOUT = 60.0
COBIVECOX_SHA256 = "88ebace8e53d800eb9ac569df10a8d7c1772718e7a2986428856cddbb7fae4f5"
COBIVECOX_CASES: tuple[str, ...] = (
    "CHD0017001",
    "CHD0033401",
    "CHD1055302",
    "CHD3568301",
    "CHD3667101",
    "CHD4918401",
    "CHD5287101",
    "CHD5762701",
    "CHD7552902",
    "CHD9100701",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _check(path: Path) -> None:
    size = path.stat().st_size
    if size != COBIVECOX_SIZE:
        raise ValueError(f"{path}: size {size}, expected {COBIVECOX_SIZE}")
    digest = _sha256(path)
    if digest != COBIVECOX_SHA256:
        raise ValueError(f"{path}: sha256 {digest}, expected {COBIVECOX_SHA256}")


def cobivecox_zip(cache: Path | None = None) -> Path:
    """Path of the CobivecoX data zip, checked for size and sha256.

    Looked up in the folder (or file) named by ``CARDIAC_COORDINATES_DATA``, then in ``cache``
    (default ``~/.cache/cardiac-coordinates``), and downloaded to ``cache`` otherwise.
    """
    env = os.environ.get("CARDIAC_COORDINATES_DATA")
    if env:
        p = Path(env)
        p = p if p.is_file() else p / COBIVECOX_FILE
        if p.is_file():
            _check(p)
            return p
    cache = Path(cache) if cache is not None else Path.home() / ".cache" / "cardiac-coordinates"
    target = cache / COBIVECOX_FILE
    if target.is_file():
        _check(target)
        return target
    cache.mkdir(parents=True, exist_ok=True)
    # a part file per process (processes side by side may download at once); the rename is atomic
    part = target.with_name(f"{target.name}.{os.getpid()}.part")
    try:
        # a timeout per blocking socket operation, so a stalled connection fails instead of hanging
        with urllib.request.urlopen(COBIVECOX_URL, timeout=DOWNLOAD_TIMEOUT) as response:  # noqa: S310
            with open(part, "wb") as f:
                shutil.copyfileobj(response, f)
        _check(part)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


def extract_case(zip_path: Path, case: str, folder: Path) -> Path:
    """Extract one case into ``folder / case`` (skipping ``__MACOSX`` and ``._*``); returns it."""
    folder = Path(folder)
    out = folder / case
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = Path(info.filename).parts
            if "__MACOSX" in parts or Path(info.filename).name.startswith("._"):
                continue
            if info.is_dir() or case not in parts[:-1]:
                continue
            target = out / Path(*parts[parts.index(case) + 1 :])
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
    if not out.is_dir():
        raise ValueError(f"case {case!r} not found in {zip_path}")
    return out
