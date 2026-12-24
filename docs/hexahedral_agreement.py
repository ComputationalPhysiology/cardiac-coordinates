"""The numbers in docs/hexahedral.md: coordinates on hexahedral meshes against the same meshes
split into tetrahedra.

Run (serial) from the repository root::

    python docs/hexahedral_agreement.py

Each hexahedral mesh of cardiac-geometriesx is also split into 24 tetrahedra per hexahedron
(`tests/hexsplit.py`; this script puts `tests/` on `sys.path`), which covers the same domain and
keeps every hexahedral node. The coordinates are computed on both, Q1 on the hexahedra and P1 on
the tetrahedra, and compared node by node at the hexahedral nodes (`tests/agreement.py`; ``rt``
and ``phi`` on the circle). It prints a markdown table of the median and 95th percentile of the
differences, and the versions used.
"""

from __future__ import annotations

import importlib.metadata
import sys
import tempfile
import time
from pathlib import Path

from mpi4py import MPI

import cardiac_geometries

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from agreement import agreement  # noqa: E402

comm = MPI.COMM_SELF
HEX = {"cell_type": "hexahedron", "create_fibers": False, "comm": comm}
RENAME = {"LV": "LV_ENDO", "RV": "RV_ENDO"}

#: (case, method, mesh generator, compute options)
CASES = [
    (
        "BiV ellipsoid",
        "cobiveco",
        lambda d: cardiac_geometries.mesh.biv_ellipsoid(d, char_length=0.25, **HEX),
        {},
    ),
    (
        "BiV ellipsoid",
        "uvc",
        lambda d: cardiac_geometries.mesh.biv_ellipsoid(d, char_length=0.25, **HEX),
        {},
    ),
    (
        "LV ellipsoid",
        "uvc",
        lambda d: cardiac_geometries.mesh.lv_ellipsoid(d, psize_ref=3, **HEX),
        {"names": {"lv_endo": "ENDO"}},
    ),
    ("UKB mean shape", "cobivecox", lambda d: cardiac_geometries.mesh.ukb(d, **HEX), {}),
    # finer: UVC's discrete choices (apex vertex, base rim, side of single nodes) converge
    (
        "BiV ellipsoid, finer",
        "uvc",
        lambda d: cardiac_geometries.mesh.biv_ellipsoid(d, char_length=0.18, **HEX),
        {},
    ),
    (
        "LV ellipsoid, finer",
        "uvc",
        lambda d: cardiac_geometries.mesh.lv_ellipsoid(d, psize_ref=1.5, **HEX),
        {"names": {"lv_endo": "ENDO"}},
    ),
]


def markers(geo) -> dict[str, list[int]]:
    return {RENAME.get(k, k): [int(v[0])] for k, v in geo.markers.items() if v[1] == 2}


def main() -> None:
    rows = []
    for case, method, make, kwargs in CASES:
        t0 = time.perf_counter()
        geo = make(tempfile.mkdtemp())
        n = geo.mesh.topology.index_map(3).size_global
        res = agreement(method, geo.mesh, geo.ffun, markers(geo), **kwargs)
        for name, (med, p95) in res.items():
            rows.append((case, method, n, name, med, p95))
        print(f"{case} / {method}: {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)
    print("| Mesh | Method | Hexahedra | Coordinate | Median | 95th percentile |")
    print("|---|---|---|---|---|---|")
    for case, method, n, name, med, p95 in rows:
        print(f"| {case} | {method} | {n} | `{name}` | {med:.2g} | {p95:.2g} |")
    print()
    for pkg in ("cardiac-coordinates", "cardiac-geometriesx", "ukb-atlas", "fenics-dolfinx"):
        try:
            print(f"- {pkg} {importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            pass


if __name__ == "__main__":
    main()
