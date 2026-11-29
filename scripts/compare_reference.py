"""Compare our coordinates with the CobivecoX reference data (``result.vtu``) per case.

    mpirun -n 4 python3 scripts/compare_reference.py --cases all --out results.json

Writes, per case, the number of ``tv`` mismatches and the ``tm`` error statistics overall and by
distance to the septum (bands of the mean edge length h); for CobivecoX cases also the ``rt``,
``rtSin``, ``rtCos`` and ``ab`` statistics on the ventricles and each bridge, by distance to the
nearest internal boundary (septum, ridge, bridge cut faces; see ``compare.region_stats``).
The data comes from ``CARDIAC_COORDINATES_DATA`` or is downloaded (see
``cardiac_coordinates.datasets``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mpi4py import MPI

from cardiac_coordinates import datasets
from cardiac_coordinates.compare import compare_case

#: ``--solver``: PETSc options for every solve (``default``: the package defaults)
SOLVERS: dict[str, dict | None] = {
    "default": None,
    "hypre": {"ksp_type": "cg", "pc_type": "hypre", "ksp_rtol": 1e-10,
              "ksp_error_if_not_converged": True},
    "mumps": {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"},
}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", default=["all"], help="case names, or 'all'")
    parser.add_argument("--out", type=Path, required=True, help="JSON file for the statistics")
    parser.add_argument("--solver", choices=sorted(SOLVERS), default="default",
                        help="PETSc options for every solve")  # fmt: skip
    args = parser.parse_args(argv)
    cases = list(datasets.COBIVECOX_CASES) if args.cases == ["all"] else args.cases

    comm = MPI.COMM_WORLD
    zip_path = comm.bcast(datasets.cobivecox_zip() if comm.rank == 0 else None, root=0)
    results = []
    for case in cases:
        try:
            stats = compare_case(zip_path, case, comm, petsc_options=SOLVERS[args.solver])
        except Exception as e:  # record and go on (a solver failure is raised on every rank)
            if comm.rank == 0:
                print(f"{case}: FAILED {type(e).__name__}: {str(e)[-200:]}", flush=True)
                results.append({"case": case, "solver": args.solver, "error": str(e)[-2000:]})
                args.out.write_text(json.dumps(results, indent=2))
            continue
        if comm.rank == 0:
            assert stats is not None
            beyond = stats["tm"]["bands"]["[2h,4h)"], stats["tm"]["bands"]["[4h,inf)"]
            print(
                f"{case}: tv mismatches {stats['tv_mismatch']}, tm median |d| "
                f"all {stats['tm']['all']['median']:.2e}, [2h,4h) {beyond[0]['median']:.2e}, "
                f"[4h,inf) {beyond[1]['median']:.2e}",
                flush=True,
            )
            cx = stats.get("cobivecox")
            if cx is not None:
                print(f"  bridge label mismatches {cx['label_mismatch']}", flush=True)
                for region in ("ventricles", "lv_bridge", "rv_bridge"):
                    for k in ("rt", "ab"):
                        a = cx[region][k]["all"]
                        if a["n"]:
                            print(
                                f"  {region:10s} {k:2s} n={a['n']} median {a['median']:.2e} "
                                f"p95 {a['p95']:.2e} p99 {a['p99']:.2e} max {a['max']:.2e}",
                                flush=True,
                            )
            stats["solver"] = args.solver
            results.append(stats)
            args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
