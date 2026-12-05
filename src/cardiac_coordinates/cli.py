"""The command-line tool ``cardiac-coordinates``: read a mesh, compute, save.

::

    cardiac-coordinates INPUT -o OUTPUT [--backend vtkhdf] [--markers FILE] [--names KEY=NAME]
        [--petsc-option KEY=VALUE]
        [--method cobiveco] [--variant cobiveco|cobivecox] [--fiber-methods bayer|doste]
            [--regions [--levels ab|short-axis] [--rv-septum-fraction F]]
            [--trajectory-petsc-option KEY=VALUE]
        --method uvc [--apex X Y Z] [--septum-method laplace|normals [--septum-seed X Y Z]
            [--t-sept T]] [--bridges lv [rv] | --no-bridges] [--z-fronts single|per_source]
            [--septum-point X Y Z] [--anterior-point X Y Z]

``--method cobiveco`` (the default) computes Cobiveco or CobivecoX (`result.compute`), ``--method
uvc`` the Universal Ventricular Coordinates of Bayer et al. 2018 (`uvc.compute`, defaults as
there: bridges on a mesh with the four valves; a mesh without an RV endocardium marker is
LV-only, which takes ``--septum-point`` and ``--anterior-point`` but not the septum options). An
option of the other method is an error.

``--names``, ``--fiber-methods``, ``--petsc-option`` and ``--trajectory-petsc-option`` take one
item each and can be repeated, before or after INPUT. PETSc options are ``KEY=VALUE`` without the
leading dash (``--petsc-option ksp_type=cg``; argparse reads ``-ksp_type=cg`` as an option of its
own, while ``--petsc-option=-ksp_type=cg`` works).

INPUT is a file io4dolfinx reads (`inputs.read`) or a folder in the authors' Cobiveco/CobivecoX
layout (`inputs.from_cobiveco_folder`). Runs under ``mpirun``; only rank 0 prints. Bad input
(a missing file, missing or misnamed markers, a malformed option) ends with exit code 2 and a
message on every rank's behalf, without a traceback. With ``--regions`` the AHA, Zhong and LVOT
regions (`regions.regions`) go into the output file as cell tags.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

from mpi4py import MPI

from . import __version__
from .inputs import SUFFIX_BACKENDS, from_cobiveco_folder, infer_backend, read
from .io import BACKENDS, backend_from_suffix, save
from .regions import regions
from .result import FIBER_METHODS, compute
from .solvers import SolveError
from .uvc import compute as uvc_compute
from .uvc.compute import BRIDGES

__all__ = ["METHODS", "build_parser", "main", "parse_option"]

#: the coordinate methods of ``--method``
METHODS = ("cobiveco", "uvc")
#: per method, the destinations of the options only it takes, with their flags for the message
_METHOD_OPTIONS = {
    "cobiveco": {
        "variant": "--variant",
        "fiber_methods": "--fiber-methods",
        "regions": "--regions",
        "levels": "--levels",
        "rv_septum_fraction": "--rv-septum-fraction",
        "trajectory_petsc_option": "--trajectory-petsc-option",
    },
    "uvc": {
        "apex": "--apex",
        "septum_seed": "--septum-seed",
        "septum_method": "--septum-method",
        "t_sept": "--t-sept",
        "bridges": "--bridges",
        "no_bridges": "--no-bridges",
        "z_fronts": "--z-fronts",
        "septum_point": "--septum-point",
        "anterior_point": "--anterior-point",
    },
}

#: backends of the output: what `save` accepts
OUTPUT_BACKENDS = BACKENDS + tuple(f"{b}-serial" for b in BACKENDS)


class InputError(ValueError):
    """Bad input on the command line: exit code 2."""


class _Parser(argparse.ArgumentParser):
    """Prints (usage, help, errors) on rank 0 only; every rank exits with the same code."""

    def _print_message(self, message: str, file: Any = None) -> None:
        if MPI.COMM_WORLD.rank == 0:
            super()._print_message(message, file)

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: error: {message}\n")


def parse_option(text: str) -> tuple[str, Any]:
    """``KEY=VALUE`` as a PETSc option: the key without a leading ``-``; the value a bool
    (``true``/``false``, any case), an int, a float, else the string; empty (``KEY=``) is None,
    a flag such as ``ksp_view``."""
    key, sep, value = text.partition("=")
    key = key.strip().lstrip("-")
    if not sep or not key:
        raise InputError(f"PETSc option {text!r} is not KEY=VALUE")
    value = value.strip()
    parsed: Any
    if value == "":
        parsed = None
    elif value.lower() in ("true", "false"):
        parsed = value.lower() == "true"
    else:
        try:
            parsed = int(value)
        except ValueError:
            try:
                parsed = float(value)
            except ValueError:
                parsed = value
    return key, parsed


def _options(items: Sequence[str] | None) -> dict[str, Any] | None:
    # None (no option given) keeps the defaults of `compute`, including the retry
    return None if not items else dict(parse_option(t) for t in items)


def _names(items: Sequence[str] | None) -> dict[str, str] | None:
    out = {}
    for t in items or ():
        key, sep, name = t.partition("=")
        if not sep or not key or not name:
            raise InputError(f"--names {t!r} is not KEY=NAME (e.g. lv_endo=LV)")
        out[key] = name
    return out or None


def build_parser() -> argparse.ArgumentParser:
    """The argument parser (one group per concern, so later options slot in)."""
    p = _Parser(
        prog="cardiac-coordinates",
        description="Biventricular Cobiveco/CobivecoX coordinates or Universal Ventricular "
        "Coordinates (UVC) of a mesh, saved to a file that cardiac_coordinates.load reads (and "
        "ParaView opens, for VTKHDF).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "input",
        type=Path,
        help="a mesh file io4dolfinx reads, with facet tags (e.g. .vtkhdf, .bp, .h5), or a "
        "folder in the authors' layout (<case>.vtu or result.vtu plus <case>_<surface>.ply)",
    )
    p.add_argument("-o", "--output", type=Path, required=True, help="the result file")
    p.add_argument(
        "--backend",
        choices=OUTPUT_BACKENDS,
        help="io4dolfinx backend of the output (default: adios2 for .bp, h5py for .h5, "
        "else vtkhdf)",
    )

    inp = p.add_argument_group("input")
    inp.add_argument(
        "--input-backend",
        help="io4dolfinx backend of the input file (default from the suffix: "
        + ", ".join(f"{k} {v}" for k, v in SUFFIX_BACKENDS.items())
        + ")",
    )
    inp.add_argument(
        "--markers",
        type=Path,
        help="JSON file name -> [tag, dim] (default: the file's markers attributes, else "
        "markers_<stem>.json or markers.json next to the input)",
    )
    inp.add_argument(
        "--meshtags-name",
        help="name of the facet tags in the input file (default facet_tags, then 'Facet tags')",
    )
    inp.add_argument("--case", help="case name in an authors' folder (default: from the files)")
    inp.add_argument(
        "--names",
        action="append",
        metavar="KEY=NAME",
        help="remap a marker name, e.g. --names lv_endo=LV --names rv_endo=RV (repeatable; keys: "
        "lv_endo, rv_endo, epi, base, mv, av, tv, pv, and rv_septum, septal_bridge with "
        "--method uvc)",
    )

    p.add_argument(
        "--method",
        choices=METHODS,
        default="cobiveco",
        help="the coordinates: cobiveco (default; Cobiveco or CobivecoX, see --variant) or uvc "
        "(Bayer et al. 2018)",
    )

    comp = p.add_argument_group("cobiveco (--method cobiveco)")
    comp.add_argument(
        "--variant",
        choices=("cobiveco", "cobivecox"),
        help="default: cobivecox when all four valves are marked, else cobiveco",
    )
    comp.add_argument(
        "--fiber-methods",
        action="append",
        choices=FIBER_METHODS,
        default=[],
        help="also solve the Laplace problems of this rule-based fiber method (repeatable)",
    )
    comp.add_argument(
        "--regions",
        action="store_true",
        help="also compute the AHA (1-17), Zhong (18-32) and LVOT (33) regions and save them as "
        "cell tags 'regions'",
    )
    comp.add_argument(
        "--levels",
        choices=("ab", "short-axis"),
        help="levels of the regions: from ab (default) or planes perpendicular to the long axis",
    )
    comp.add_argument(
        "--rv-septum-fraction",
        type=float,
        help="the RV's share of the septum in [0, 1] (default 0.5)",
    )

    uvc = p.add_argument_group("uvc (--method uvc)")
    uvc.add_argument(
        "--apex",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="the apex point z starts from (default: Cobiveco's apex)",
    )
    uvc.add_argument(
        "--septum-method",
        choices=("laplace", "normals"),
        help="how the RV septum is found without an RV_SEPTUM marker: laplace (default, the "
        "ridge Laplace above 0.5) or normals (Bayer's region growing)",
    )
    uvc.add_argument(
        "--septum-seed",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="a point inside the RV septum, the seed of --septum-method normals (default: the RV "
        "endocardial vertex nearest the LV endocardium)",
    )
    uvc.add_argument(
        "--t-sept",
        type=float,
        help="threshold of --septum-method normals on 1 - n.n' of neighbouring facets (default "
        "0.005)",
    )
    bridges = uvc.add_mutually_exclusive_group()
    bridges.add_argument(
        "--bridges",
        nargs="+",
        choices=BRIDGES,
        help="the valve bridges to cut off: lv (needs MV, AV), rv (needs TV, PV) or both "
        "(default: those whose valves the mesh has)",
    )
    bridges.add_argument(
        "--no-bridges",
        action="store_true",
        help="no valve bridges: every valve facet is the base (as Cobiveco's @uvc)",
    )
    uvc.add_argument(
        "--z-fronts",
        choices=("single", "per_source"),
        help="single (default): z from the true distance to the base; per_source: @uvc's one "
        "front per base vertex",
    )
    uvc.add_argument(
        "--septum-point",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="LV-only meshes: a point whose direction from the straight LV long axis through the "
        "endocardial centre is phi = 0 (default: the centre of the first of RV_SEPTUM, "
        "SEPTAL_BRIDGE, AV that is present, else the fixed global x or y axis; docs/uvc.md)",
    )
    uvc.add_argument(
        "--anterior-point",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="LV-only meshes: a point on the side of phi > 0 (default: the anterior side by the "
        "hearts' chirality)",
    )

    solver = p.add_argument_group("solvers")
    solver.add_argument(
        "--petsc-option",
        action="append",
        metavar="KEY=VALUE",
        help="a PETSc option of the Laplace and extrapolation solves, without the leading dash, "
        "e.g. --petsc-option ksp_type=cg (repeatable; replace the defaults); values true/false, "
        "ints and floats are converted, others are strings",
    )
    solver.add_argument(
        "--trajectory-petsc-option",
        action="append",
        metavar="KEY=VALUE",
        help="a PETSc option of the trajectory-distance solves, without the leading dash "
        "(repeatable; replace the defaults)",
    )
    return p


def _check_paths(args: argparse.Namespace, comm: MPI.Comm) -> bool:
    """Checks on rank 0, the outcome (input is a folder) or the error on every rank."""

    def check() -> tuple[bool, str | None]:
        if not args.input.exists():
            return False, f"input {args.input} does not exist"
        folder = args.input.is_dir() and args.input.suffix != ".bp"  # ADIOS2 files are folders
        if folder and args.markers is not None:
            return folder, "--markers applies to an input file; a folder's markers are its surfaces"
        if folder:
            for opt, value in (
                ("--input-backend", args.input_backend),
                ("--meshtags-name", args.meshtags_name),
            ):
                if value is not None:
                    return folder, f"{opt} applies to an input file, not to a folder"
        elif args.case is not None:
            return folder, "--case applies to an authors' folder, not to an input file"
        parent = args.output.resolve().parent
        if not parent.is_dir():
            return folder, f"the folder of the output, {parent}, does not exist"
        if args.output.resolve() == args.input.resolve():
            return folder, "the output would overwrite the input"
        return folder, None

    folder, error = comm.bcast(check() if comm.rank == 0 else None, root=0)
    if error is not None:
        raise InputError(error)
    return folder


def _check_input_backend(backend: str) -> None:
    import importlib.util

    from io4dolfinx.backends import BUILTIN_BACKENDS

    # io4dolfinx also takes a module name as a backend
    if backend not in BUILTIN_BACKENDS and importlib.util.find_spec(backend) is None:
        raise InputError(
            f"--input-backend {backend!r} is no io4dolfinx backend ({', '.join(BUILTIN_BACKENDS)}) "
            "and no module"
        )


def _check_method(args: argparse.Namespace) -> None:
    """An option of the other method is an error (argparse leaves unset options None, False or
    [])."""
    for method, options in _METHOD_OPTIONS.items():
        if method == args.method:
            continue
        given = [
            flag for dest, flag in options.items() if getattr(args, dest) not in (None, False, [])
        ]
        if given:
            raise InputError(
                f"{', '.join(given)} {'applies' if len(given) == 1 else 'apply'} to --method "
                f"{method}, not {args.method}"
            )
    if args.method == "uvc" and args.septum_method != "normals":
        given = [
            f for f, v in (("--septum-seed", args.septum_seed), ("--t-sept", args.t_sept)) if v
        ]
        if given:
            verb = "needs" if len(given) == 1 else "need"
            raise InputError(f"{' and '.join(given)} {verb} --septum-method normals")


def _uvc_options(args: argparse.Namespace) -> dict[str, Any]:
    """The keyword arguments of `uvc.compute` that were given (the others keep its defaults)."""
    out: dict[str, Any] = {}
    if args.apex is not None:
        out["apex"] = args.apex
    if args.septum_seed is not None:
        out["septum_seed"] = args.septum_seed
    if args.septum_method is not None:
        out["septum_method"] = args.septum_method
    if args.t_sept is not None:
        out["t_sept"] = args.t_sept
    if args.no_bridges:
        out["bridges"] = ()
    elif args.bridges:
        out["bridges"] = tuple(args.bridges)
    if args.z_fronts is not None:
        out["z_fronts"] = args.z_fronts
    if args.septum_point is not None:
        out["septum_point"] = args.septum_point
    if args.anterior_point is not None:
        out["anterior_point"] = args.anterior_point
    return out


def _region_options(args: argparse.Namespace) -> dict[str, Any] | None:
    """The keyword arguments of `regions.regions`, or None without ``--regions``."""
    if not args.regions:
        if args.levels is not None or args.rv_septum_fraction is not None:
            raise InputError("--levels and --rv-septum-fraction need --regions")
        return None
    fraction = 0.5 if args.rv_septum_fraction is None else args.rv_septum_fraction
    if not 0.0 <= fraction <= 1.0:
        raise InputError(
            f"--rv-septum-fraction: rv_septum_fraction must be in [0, 1], got {fraction}"
        )
    return {"levels": args.levels or "ab", "rv_septum_fraction": fraction}


def _summary(
    coords: Any,
    args: argparse.Namespace,
    backend: str,
    seconds: float,
    region_info: tuple[dict[str, Any], list[str]] | None = None,
) -> str:
    mesh = coords.mesh
    tdim = mesh.topology.dim
    markers = ", ".join(
        f"{k}={v[0]}" for k, v in coords.markers.items() if tuple(v[1:]) in ((2,), ())
    )
    what = getattr(coords, "variant", coords.method)  # UVC has no variant
    lines = [
        f"cardiac-coordinates {__version__}: {what} on "
        f"{mesh.topology.index_map(0).size_global} vertices, "
        f"{mesh.topology.index_map(tdim).size_global} cells, {mesh.comm.size} MPI rank(s)",
        f"  input:   {args.input}",
        f"  markers: {markers}",
        f"  fields:  {', '.join(coords.fields())}; {len(coords.laplace)} Laplace solutions",
    ]
    if coords.method == "uvc":
        built = sorted(coords.info.get("bridges", {}))
        failed = sorted(coords.info.get("bridge_fallback", {}))
        lines.append(
            f"  bridges: {', '.join(built) if built else 'none'}"
            + (f"; could not be cut: {', '.join(failed)}" if failed else "")
        )
    if region_info is not None:
        opts, empty = region_info
        lines.append(
            f"  regions: levels {opts['levels']}, rv_septum_fraction {opts['rv_septum_fraction']:g}"
            f"; empty: {', '.join(empty) if empty else 'none'}"
        )
    lines.append(f"  output:  {args.output} ({backend}) in {seconds:.1f} s")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit code (0; 2 for bad input; 1 for a solve that did
    not converge, an output that cannot be written or another runtime error). Collective on
    ``MPI.COMM_WORLD``."""
    parser = build_parser()
    args = parser.parse_args(argv)  # the same argv on every rank: exits 2 on all of them
    comm = MPI.COMM_WORLD
    try:
        _check_method(args)
        petsc_options = _options(args.petsc_option)
        trajectory_petsc_options = _options(args.trajectory_petsc_option)
        names = _names(args.names)
        region_options = _region_options(args)
        backend = args.backend or backend_from_suffix(args.output)
        folder = _check_paths(args, comm)
        input_backend = args.input_backend
        if input_backend is not None:
            _check_input_backend(input_backend)
        elif not folder:
            try:
                input_backend = infer_backend(args.input)
            except ValueError as e:
                raise InputError(f"{e} with --input-backend") from None
        start = time.perf_counter()
        if folder:
            mesh, ffun, markers = from_cobiveco_folder(args.input, comm, case=args.case)
        else:
            mesh, ffun, markers = read(
                args.input,
                comm,
                markers=args.markers,
                backend=input_backend,
                meshtags_name=args.meshtags_name or "facet_tags",
            )
        coords: Any
        if args.method == "uvc":
            coords = uvc_compute(
                mesh,
                ffun,
                markers,
                names=names,
                petsc_options=petsc_options,
                **_uvc_options(args),
            )
        else:
            coords = compute(
                mesh,
                ffun,
                markers,
                names=names,
                variant=args.variant,
                fiber_methods=args.fiber_methods,
                petsc_options=petsc_options,
                trajectory_petsc_options=trajectory_petsc_options,
            )
        region_info = None
        result = None
        if region_options is not None:
            result = regions(coords, **region_options)
            region_info = (region_options, result[2])
        save(coords, args.output, backend=backend, regions=result)
        seconds = comm.allreduce(time.perf_counter() - start, op=MPI.MAX)
    except (ValueError, FileNotFoundError, ImportError) as e:
        # raised on every rank: the checks are made on rank 0 and broadcast, or are collective
        if comm.rank == 0:
            # compute's messages name its arguments; say the options
            message = str(e).replace("use `names`", "use --names KEY=NAME")
            print(f"{parser.prog}: error: {message}", file=sys.stderr)
        return 1 if isinstance(e, ImportError) else 2
    except SolveError as e:
        # raised on every rank (the convergence reason is collective)
        if comm.rank == 0:
            print(f"{parser.prog}: error: {e}", file=sys.stderr)
        return 1
    except (RuntimeError, OSError) as e:
        # e.g. the output cannot be written: a message, no traceback
        where = f" (rank {comm.rank})" if comm.size > 1 else ""
        print(f"{parser.prog}: error{where}: {e}", file=sys.stderr)
        if comm.size == 1:
            return 1
        # possibly on some ranks only: the others could wait forever in a collective
        sys.stderr.flush()
        comm.Abort(1)
        raise  # not reached
    except Exception:
        if comm.size == 1:
            raise
        # possibly on some ranks only: the others could wait forever in a collective
        traceback.print_exc()
        sys.stderr.flush()
        comm.Abort(1)
        raise  # not reached
    if comm.rank == 0:
        print(_summary(coords, args, backend, seconds, region_info))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
