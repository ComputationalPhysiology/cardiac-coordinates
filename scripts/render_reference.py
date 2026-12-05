"""Render ``docs/reference.md`` from the statistics of ``scripts/compare_reference.py``.

    mpirun -n 4 python3 scripts/compare_reference.py --cases all --out docs/results/reference.json
    python3 -m pytest -q -s --runslow tests/test_regions.py::test_ukb_vs_template \
        > docs/results/ukb_regions_dice.txt
    python3 scripts/render_reference.py

The tables are generated; the prose is in this script.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INTRO = """\
# Reference comparison

Pankewitz et al. (2024) published ten patients with tetralogy of Fallot together with their
CobivecoX coordinates, computed by the authors' MATLAB code (Zenodo,
[10.5281/zenodo.10577973](https://doi.org/10.5281/zenodo.10577973), CC BY 4.0). Their
`result.vtu` is on the same mesh as the input, so we compare vertex by vertex.

**On the ventricles, `rt` and `ab` agree with the authors' to a median of {rt_med} and {ab_med}
per case, and the errors do not concentrate at the internal boundaries.** `tv` agrees on every
vertex of every case. `tm` differs most within two cells of the septum, where our staircase sits up
to half a cell from the authors' remeshed isosurface: its 95th percentile is {tm_p95} over the
whole mesh and {tm_p95_2h} at least 2h from the septum
([Method](method.md#no-remeshing-staircase-boundaries)). On the bridges the per-case medians of
`rt` and `ab` are at most {bridge_med}. We and the authors put {lm} vertices per case in different
parts (ventricles, LV bridge, RV bridge), out of 120 000 to 230 000.

The numbers below are |ours − theirs| per vertex. `rt` on the ventricles is compared as a circular
quantity (0 and 1 are the same place). "Ventricles" and the bridges are the vertices both results
put there (the reference's bridge vertices are those with `ab > 1` or `rt > 1`); "label mismatches"
counts the vertices that we and the authors put in different parts. h is the mean edge length.
Run with the package defaults on {ranks} MPI ranks ({solver} solver options), package version
{version}.

Regression thresholds (`tests/test_cobivecox.py`, slow tests, every case; author's decision
2026-11-30): ventricles `rt` median < 0.005 and p95 < 0.025; ventricles `ab` median < 0.01 and
p95 < 0.06; bridges `rt` median < 0.005 and `ab` median < 0.025.
"""

DICE_INTRO = """\
## Regions on the UK Biobank mean shape

There is no reference parcellation from the authors' code. As an independent check, the regions of
the UK Biobank mean shape (5 mm, `levels="short-axis"`) are compared cell by cell with
cardiac-geometriesx's template-based regions (`biv_regions`, from the atlas's own landmarks). The
two methods define the regions differently (the template method is `cardiac_coordinates.aha`, see
[Regions](regions.md); it needs the atlas's landmarks, `regions` does not), so the overlap is
expected to be partial: the Dice
overlap is 0.27 to 0.81 per region. The apex cap is where they differ most: ours takes the lowest
tenth of the apex-to-base extent, about six times the template's apex region. All 33 regions are
non-empty in both. Output of `tests/test_regions.py::test_ukb_vs_template`:
"""


def fmt(v: float | None) -> str:
    return "–" if v is None else f"{v:.1e}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def render(stats: list[dict], dice: str | None, ranks: int, version: str) -> str:
    cases = [s for s in stats if "error" not in s]
    failed = [s["case"] for s in stats if "error" in s]
    solver = ", ".join(sorted({s.get("solver", "default") for s in stats}))

    def span(values: list[float]) -> str:
        return f"{min(values):.3f} to {max(values):.3f}"

    def span_int(values: list[int]) -> str:
        return f"{min(values)} to {max(values)}"

    cx = [s["cobivecox"] for s in cases]
    bridge = [
        c[b][k]["all"]["median"]
        for c in cx
        for b in ("lv_bridge", "rv_bridge")
        for k in ("rt", "ab")
    ]
    summary = {
        "rt_med": span([c["ventricles"]["rt"]["all"]["median"] for c in cx]),
        "ab_med": span([c["ventricles"]["ab"]["all"]["median"] for c in cx]),
        "tm_p95": span([s["tm"]["all"]["p95"] for s in cases]),
        "tm_p95_2h": span([s["tm_beyond_2h"]["p95"] for s in cases]),
        "bridge_med": f"{max(b for b in bridge if b is not None):.3f}",
        "lm": span_int([c["label_mismatch"] for c in cx]),
    }
    out = [INTRO.format(ranks=ranks, solver=solver, version=version, **summary)]
    if failed:
        out.append(f"\nFailed cases: {', '.join(failed)}.\n")

    out.append("\n## Whole mesh: `tv` and `tm`\n\n")
    rows = []
    for s in cases:
        tm = s["tm"]["all"]
        rows.append(
            [
                s["case"],
                str(s["n_nodes"]),
                f"{s['h']:.2f}",
                str(s["tv_mismatch"]),
                fmt(tm["median"]),
                fmt(tm["p95"]),
                fmt(s["tm_beyond_2h"]["median"]),
                fmt(s["tm_beyond_2h"]["p95"]),
            ]
        )
    out.append(
        table(
            [
                "case",
                "vertices",
                "h (mm)",
                "`tv` mismatches",
                "`tm` median",
                "`tm` p95",
                "`tm` median, ≥ 2h from septum",
                "`tm` p95, ≥ 2h from septum",
            ],
            rows,
        )
    )

    out.append("\n## Ventricles: `rt` and `ab`\n\n")
    rows = []
    for s in cases:
        v = s["cobivecox"]["ventricles"]
        rows.append(
            [
                s["case"],
                str(v["rt"]["all"]["n"]),
                fmt(v["rt"]["all"]["median"]),
                fmt(v["rt"]["all"]["p95"]),
                fmt(v["ab"]["all"]["median"]),
                fmt(v["ab"]["all"]["p95"]),
                str(s["cobivecox"]["label_mismatch"]),
            ]
        )
    out.append(
        table(
            [
                "case",
                "vertices",
                "`rt` median",
                "`rt` p95",
                "`ab` median",
                "`ab` p95",
                "label mismatches",
            ],
            rows,
        )
    )

    out.append("\n## Bridges: `rt` and `ab`\n\n")
    rows = []
    for s in cases:
        row = [s["case"]]
        for bridge in ("lv_bridge", "rv_bridge"):
            b = s["cobivecox"][bridge]
            row += [
                str(b["rt"]["all"]["n"]),
                fmt(b["rt"]["all"]["median"]),
                fmt(b["rt"]["all"]["p95"]),
                fmt(b["ab"]["all"]["median"]),
                fmt(b["ab"]["all"]["p95"]),
            ]
        rows.append(row)
    header = ["case"]
    for name in ("LV", "RV"):
        header += [
            f"{name} vertices",
            f"{name} `rt` median",
            f"{name} `rt` p95",
            f"{name} `ab` median",
            f"{name} `ab` p95",
        ]
    out.append(table(header, rows))

    out.append("\n## Ventricles by distance to the nearest internal boundary\n\n")
    out.append(
        "The largest per-case median and 95th percentile of |Δ| on the ventricles in each band "
        "of distance to the nearest internal boundary (septum, ridge or cut face; in units of "
        "h, `[lo, hi)`): about the same in every band.\n\n"
    )
    bands = list(cases[0]["cobivecox"]["ventricles"]["rt"]["bands"]) if cases else []
    rows = []
    for band in bands:
        row = [f"`{band}`"]
        for k in ("rt", "ab"):
            meds = [s["cobivecox"]["ventricles"][k]["bands"][band]["median"] for s in cases]
            p95s = [s["cobivecox"]["ventricles"][k]["bands"][band]["p95"] for s in cases]
            meds = [m for m in meds if m is not None]
            p95s = [p for p in p95s if p is not None]
            row += [fmt(max(meds) if meds else None), fmt(max(p95s) if p95s else None)]
        rows.append(row)
    out.append(
        table(["band", "`rt` max median", "`rt` max p95", "`ab` max median", "`ab` max p95"], rows)
    )

    if dice:
        out.append("\n" + DICE_INTRO + "\n```text\n" + dice.strip("\n") + "\n```\n")
    return "".join(out)


def _dice_block(text: str) -> str | None:
    m = re.search(r"^region\s+ours\s+template\s+dice$.*?^agreement.*?$", text, re.S | re.M)
    return None if m is None else m.group(0)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--json", type=Path, default=ROOT / "docs" / "results" / "reference.json")
    p.add_argument("--dice", type=Path, default=ROOT / "docs" / "results" / "ukb_regions_dice.txt")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "reference.md")
    p.add_argument("--ranks", type=int, default=4, help="MPI ranks of the run")
    args = p.parse_args(argv)
    stats = json.loads(args.json.read_text())
    dice = _dice_block(args.dice.read_text()) if args.dice.is_file() else None
    from cardiac_coordinates import __version__

    args.out.write_text(render(stats, dice, args.ranks, __version__))


if __name__ == "__main__":
    main()
