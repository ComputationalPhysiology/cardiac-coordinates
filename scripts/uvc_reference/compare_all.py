"""Compare `cardiac_coordinates.uvc.compute` with Cobiveco's ``@uvc`` (Octave) on the meshes of the
reference comparison, one after the other; see README.md.

    python3 compare_all.py --work <work folder> --out ../../docs/results/uvc_reference.json

Per mesh: our UVC, the inputs for ``@uvc`` (`export_inputs`), ``run_uvc.sh``, then
`compare.uvc_error_stats`. A mesh that fails (ours or ``@uvc``) is recorded with its error and the
others go on. ``--archive`` packs the ``@uvc`` outputs the slow test needs. Serial.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

from mpi4py import MPI

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tests"))

from export_inputs import export_inputs, inputs_for  # noqa: E402

from cardiac_coordinates import datasets, uvc  # noqa: E402
from cardiac_coordinates.compare import uvc_error_stats  # noqa: E402
from cardiac_coordinates.parallel import mean_edge_length  # noqa: E402

COMM = MPI.COMM_SELF
MESHES = ("geo1", "biv_fine", "ukb_mean", *datasets.COBIVECOX_CASES)
#: the point data of ``@uvc``'s result.vtu the slow test compares
RESULT_FIELDS = ("tv", "tm", "ab", "rt")


def load(name: str, work: Path):
    """``(mesh, ffun, markers, apex)`` of a mesh by name (apex None: Cobiveco's)."""
    import conftest

    if name == "geo1":
        return conftest._geo1_uvc_inputs(COMM, str(conftest._geo1_folder()))
    if name == "biv_fine":  # the pinned mesh (release test-data-v1), not a fresh gmsh run
        from cardiac_geometries import utils

        folder = work / "_pinned"
        with tarfile.open(conftest._pinned_meshes_archive()) as t:
            t.extractall(folder, filter="data")
        geo = utils.gmsh2dolfin(comm=COMM, msh_file=folder / "biv_fine.msh")
        return geo.mesh, geo.ffun, conftest._facet_markers(geo), None
    if name == "ukb_mean":  # as the `ukb_mean_3mm` fixture: 3 mm (5 mm has no UVC, docs/uvc.md)
        from cardiac_geometries import mesh as cg_mesh

        folder = work / "_ukb_mean_ed_3"
        reuse = (folder / "info.json").is_file()
        geo = cg_mesh.ukb(
            folder,
            reuse_mesh=reuse,
            char_length_max=3.0,
            char_length_min=3.0,
            create_fibers=False,
            comm=COMM,
        )
        return (
            geo.mesh,
            geo.ffun,
            {k: [int(v[0])] for k, v in geo.markers.items() if v[1] == 2},
            None,
        )
    from cardiac_coordinates.inputs import from_cobiveco_folder

    folder = datasets.extract_case(datasets.cobivecox_zip(), name, work / "_cases")
    return (*from_cobiveco_folder(folder, COMM), None)


def one(name: str, work: Path, reuse: bool = False) -> dict:
    """Our UVC, ``@uvc`` on the same inputs and their comparison for one mesh. Each code can fail
    on its own: ``@uvc`` runs on the inputs `export_inputs.inputs_for` finds even if ours fails."""
    entry: dict = {"mesh": name}
    stage = "load"
    ours = None
    try:
        mesh, ffun, markers, apex = load(name, work)
        h = mean_edge_length(mesh)
        entry["h"] = h
        entry["n_vertices"] = int(mesh.geometry.x.shape[0])
        stage = "ours"
        tic = time.perf_counter()
        try:
            ours = uvc.compute(mesh, ffun, markers, apex=apex, bridges=())
        except Exception as e:
            entry["error"] = {"stage": stage, "type": type(e).__name__, "message": str(e)[-2000:]}
            traceback.print_exc()
        entry["seconds_ours"] = time.perf_counter() - tic
        if ours is not None:
            entry["info"] = ours.info  # JSON-able
        stage = "export"
        folder = work / name
        entry["classes"] = export_inputs(
            ours if ours is not None else inputs_for(mesh, ffun, markers, apex), folder
        )["counts"]
        stage = "@uvc"
        result = folder / "result" / "result.vtu"
        if reuse and result.is_file():  # the earlier @uvc run (same inputs: they are rewritten)
            log = (folder / "octave.log").read_text()
        else:
            result.unlink(missing_ok=True)
            tic = time.perf_counter()
            run = subprocess.run(
                [str(HERE / "run_uvc.sh"), str(folder)], capture_output=True, text=True
            )
            entry["seconds_uvc"] = time.perf_counter() - tic
            log = run.stdout
            if run.returncode:
                raise RuntimeError(log[-1500:] + run.stderr[-500:])
        entry["octave_warnings"] = sorted(
            {
                ln.strip()
                for ln in log.splitlines()
                if ln.startswith("warning:") and "shadows a core" not in ln
            }
        )
        if ours is not None:
            stage = "compare"
            entry["stats"] = uvc_error_stats(ours, result, h)
    except Exception as e:
        entry["error_" + stage if "error" in entry else "error"] = {
            "stage": stage,
            "type": type(e).__name__,
            "message": str(e)[-2000:],
        }
        traceback.print_exc()
    return entry


def pack(archive: Path, work: Path, names: list[str]) -> None:
    """The reference values of every mesh that ran: ``<mesh>.npz`` with ``@uvc``'s point data
    ``tv`` (uint8), ``tm``, ``ab``, ``rt`` (float32, as in the file) in the vertex order of the
    exported ``heart.vtu`` (which ``result.vtu`` keeps), ``points``: those vertices (float64), so
    that the test matches them to its mesh by position (the vertex order of ``mesh.geometry.x``
    changes between DOLFINx versions), and ``points_sha256``: their sha256 as float64 bytes. Not
    the full results: they are 150 MB."""
    import hashlib
    import io

    import pyvista

    with tarfile.open(archive, "w:gz") as t:
        for name in names:
            full = pyvista.read(work / name / "result" / "result.vtu")
            heart = pyvista.read(work / name / "heart.vtu")
            points = np.ascontiguousarray(full.points, dtype=np.float64)
            if not np.array_equal(points, np.asarray(heart.points, dtype=np.float64)):
                raise ValueError(f"{name}: result.vtu does not keep the vertex order of heart.vtu")
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                tv=np.asarray(full.point_data["tv"]).astype(np.uint8),
                tm=np.asarray(full.point_data["tm"], dtype=np.float32),
                ab=np.asarray(full.point_data["ab"], dtype=np.float32),
                rt=np.asarray(full.point_data["rt"], dtype=np.float32),
                points=points,
                points_sha256=np.array(hashlib.sha256(points.tobytes()).hexdigest()),
            )
            info = tarfile.TarInfo(f"{name}.npz")
            info.size = buf.tell()
            buf.seek(0)
            t.addfile(info, buf)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--work",
        type=Path,
        required=True,
        help="work folder (the Octave container must see it)",
    )
    parser.add_argument("--out", type=Path, help="JSON file for the statistics (needed to run)")
    parser.add_argument("--meshes", nargs="+", default=["all"], help="mesh names, or 'all'")
    parser.add_argument("--reuse", action="store_true", help="keep an existing @uvc result")
    parser.add_argument("--archive", type=Path, help="write the uvc_reference.tar.gz")
    parser.add_argument(
        "--pack-only",
        action="store_true",
        help="only write --archive from the @uvc results already in --work (no runs, no --out)",
    )
    args = parser.parse_args(argv)
    names = list(MESHES) if args.meshes == ["all"] else args.meshes
    if args.pack_only:
        if args.archive is None:
            parser.error("--pack-only needs --archive")
        # the asset holds the meshes of the slow test: not the UKB mean shape (docs/results only)
        done = [
            n
            for n in names
            if n != "ukb_mean" and (args.work / n / "result" / "result.vtu").is_file()
        ]
        pack(args.archive, args.work, done)
        print(f"packed {len(done)} meshes: {', '.join(done)}")
        return
    if args.out is None:
        parser.error("--out is needed unless --pack-only")
    args.work.mkdir(parents=True, exist_ok=True)
    results = []
    for name in names:
        entry = one(name, args.work.resolve(), args.reuse)
        results.append(entry)
        args.out.write_text(json.dumps(results, indent=2))
        for k in [k for k in entry if k.startswith("error")]:
            print(f"{name}: FAILED at {entry[k]['stage']}: {entry[k]['message'][-200:]}")
        if "stats" in entry:
            s = entry["stats"]
            print(
                f"{name}: n={s['n_nodes']} nu mismatch {s['nu_mismatch']}; max |d| "
                + ", ".join(f"{k} {s[k]['all']['max']:.2e}" for k in ("z", "rho", "phi")),
                flush=True,
            )
    if args.archive:
        pack(args.archive, args.work, [e["mesh"] for e in results if "stats" in e])


if __name__ == "__main__":
    main()
