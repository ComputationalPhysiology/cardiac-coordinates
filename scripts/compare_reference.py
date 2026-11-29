"""Compare our coordinates with the CobivecoX reference data (``result.vtu``) per case.

    mpirun -n 4 python3 scripts/compare_reference.py --cases all --out results.json

Writes, per case, the number of ``tv`` mismatches and the ``tm`` error statistics overall and by
distance to the septum (bands of the mean edge length h). The data comes from
``CARDIAC_COORDINATES_DATA`` or is downloaded (see ``cardiac_coordinates.datasets``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mpi4py import MPI

from cardiac_coordinates import datasets
from cardiac_coordinates.compare import compare_case


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", default=["all"], help="case names, or 'all'")
    parser.add_argument("--out", type=Path, required=True, help="JSON file for the statistics")
    args = parser.parse_args(argv)
    cases = list(datasets.COBIVECOX_CASES) if args.cases == ["all"] else args.cases

    comm = MPI.COMM_WORLD
    zip_path = comm.bcast(datasets.cobivecox_zip() if comm.rank == 0 else None, root=0)
    results = []
    for case in cases:
        stats = compare_case(zip_path, case, comm)
        if comm.rank == 0:
            assert stats is not None
            beyond = stats["tm"]["bands"]["[2h,4h)"], stats["tm"]["bands"]["[4h,inf)"]
            print(
                f"{case}: tv mismatches {stats['tv_mismatch']}, tm median |d| "
                f"all {stats['tm']['all']['median']:.2e}, [2h,4h) {beyond[0]['median']:.2e}, "
                f"[4h,inf) {beyond[1]['median']:.2e}",
                flush=True,
            )
            results.append(stats)
            args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
