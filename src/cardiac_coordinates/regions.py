# Region names and tags from cardiac-geometriesx 0.20 (`aha.biv_region_markers`, the author's own
# MIT code); the LV thresholds after Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco),
# examples/example_aha_parcellation.m and examples/README_AHA_parcellation.md.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: rewritten in Python on cell midpoints; RV regions of Zhong et al. (2012) instead of the
# authors' AHA-like RV regions.
"""`regions`: the AHA segments of the LV and the RV regions of Zhong et al. (2012) as cell tags,
derived from the coordinates.

Tags and names are those of cardiac-geometriesx 0.20 ``biv_region_markers()`` (`region_markers`):
AHA 1-17, Zhong 18-32 (17 + Zhong's number; 31 RV outlet, 32 RV inlet) and the LVOT 33. The
authors' own parcellation numbers its RV regions 18-34 in an AHA-like layout: the same tag means a
different region there.

Every owned cell gets one tag from the coordinates at its midpoint (the P1 fields interpolated to
DG0: the mean of the vertex values; ``rt`` across the 0/1 seam is averaged after unwrapping):

- **Bridges** (CobivecoX): a cell with a vertex where ``bridge`` is 1 is in the LV bridge (the
  LVOT, 33), else a cell with a vertex where ``bridge`` is 2 in the RV bridge (as
  `bridges.split_bridges` labels the cells: a bridge cell has a cut-off vertex, the LV wins). The
  RV bridge is split by ``rt`` (1 at the tricuspid valve, 1.5 at the pulmonary valve, see
  `cobivecox.cobivecox_coordinates`), averaged over the cell's RV-bridge vertices (the others
  carry ventricle values): inlet (32) for ``rt`` < `RV_BRIDGE_CUT`, outlet (31) otherwise.
- **LV or RV:** from the transventricular Laplace solution ``laplace["tv"]`` (0 LV_ENDO, 1
  RV_ENDO). A septal cell (``rt`` in [2/3, 1)) is RV when ``tv > 1 - rv_septum_fraction``
  (0 gives the whole septum to the LV, 1 all of it to the RV); a free-wall cell when
  ``tv >= 0.5``.
- **Levels** from ``ab`` (default) or, with ``levels="short-axis"``, from
  ``s = (x - apex) . (-long_axis) / L`` (``long_axis`` points from base to apex; ``L`` the
  largest ``s`` numerator over the ventricle vertices), with the fractions and ends of the
  authors' script: apex ``<= 1/10``, apical ``(1/10, 4/10]``, mid ``(4/10, 7/10]``, basal
  ``> 7/10``. The RV has no apex cap: its apex cells join the apical level.
- **Sectors** from ``rt`` (free wall [0, 2/3), septum [2/3, 1), ``rt = 1`` counts as 0), see
  `AHA_SECTORS`, `AHA_APICAL_SECTORS`, `ZHONG_SECTORS` and `ZHONG_APICAL_SECTORS`.
"""

from __future__ import annotations

from typing import Literal

from mpi4py import MPI

import dolfinx
import numpy as np

from .parallel import dof_coordinates, num_dofs
from .result import Coordinates

__all__ = [
    "AHA_APICAL_SECTORS",
    "AHA_SECTORS",
    "LEVELS",
    "RV_BRIDGE_CUT",
    "ZHONG_APICAL_SECTORS",
    "ZHONG_SECTORS",
    "region_markers",
    "regions",
]

#: level cuts (fractions of ``ab`` or of the short-axis position): apex <= 1/10 < apical <= 4/10
#: < mid <= 7/10 < basal (``example_aha_parcellation.m``)
LEVELS = (1 / 10, 4 / 10, 7 / 10)
#: the RV bridge ``rt`` (in [1, 1.5]) cut between inlet (below) and outlet: the middle
RV_BRIDGE_CUT = 1.25
#: the septum is ``rt`` in [SEPTUM_START, 1)
SEPTUM_START = 2 / 3

#: basal and mid LV sectors: (lower bound, inclusive; AHA sector name); ``rt`` = 1 is inferior
AHA_SECTORS = (
    (0.0, "INFERIOR"),
    (1 / 6, "POSTERIOR"),  # inferolateral
    (1 / 3, "LATERAL"),  # anterolateral
    (1 / 2, "ANTERIOR"),
    (2 / 3, "ANTEROSEPTAL"),
    (5 / 6, "SEPTAL"),  # inferoseptal
)
#: apical LV sectors (centred): inferior [23/24, 1] and [0, 5/24)
AHA_APICAL_SECTORS = (
    (0.0, "INFERIOR"),
    (5 / 24, "LATERAL"),
    (11 / 24, "ANTERIOR"),
    (17 / 24, "SEPTAL"),
    (23 / 24, "INFERIOR"),
)
#: basal and mid RV sectors (Zhong): free wall [0, 2/3) in thirds, septum [2/3, 1) in halves
ZHONG_SECTORS = (
    (0.0, "INFERIOR"),
    (2 / 9, "LATERAL"),
    (4 / 9, "ANTERIOR"),
    (2 / 3, "ANTEROSEPTAL"),
    (5 / 6, "INFEROSEPTAL"),
)
#: apical RV sectors (Zhong): free wall in halves, one septal sector
ZHONG_APICAL_SECTORS = ((0.0, "INFERIOR"), (1 / 3, "ANTERIOR"), (2 / 3, "SEPTAL"))

_AHA_ORDER = ("ANTERIOR", "ANTEROSEPTAL", "SEPTAL", "INFERIOR", "POSTERIOR", "LATERAL")
_AHA_APICAL_ORDER = ("ANTERIOR", "SEPTAL", "INFERIOR", "LATERAL")
_ZHONG = (
    "RV-BASAL-ANTERIOR",
    "RV-BASAL-LATERAL",
    "RV-BASAL-INFERIOR",
    "RV-BASAL-INFEROSEPTAL",
    "RV-BASAL-ANTEROSEPTAL",
    "RV-MID-ANTERIOR",
    "RV-MID-LATERAL",
    "RV-MID-INFERIOR",
    "RV-MID-INFEROSEPTAL",
    "RV-MID-ANTEROSEPTAL",
    "RV-APICAL-ANTERIOR",
    "RV-APICAL-INFERIOR",
    "RV-APICAL-SEPTAL",
    "RV-OUTLET",
    "RV-INLET",
)


def region_markers() -> dict[str, tuple[int, int]]:
    """Region name -> (tag, 3), as cardiac-geometriesx 0.20 ``biv_region_markers()``: the 17 AHA
    segments (1-17; ``SEPTAL`` is inferoseptal, ``POSTERIOR`` inferolateral, ``LATERAL``
    anterolateral), the 15 RV regions of Zhong et al. (2012) (18-32, Doste et al. 2019's
    numbering) and the ``LVOT`` (33)."""
    markers: dict[str, tuple[int, int]] = {}
    i = 1
    for level in ("BASAL", "MID"):
        for sector in _AHA_ORDER:
            markers[f"{level}-{sector}"] = (i, 3)
            i += 1
    for sector in _AHA_APICAL_ORDER:
        markers[f"APICAL-{sector}"] = (i, 3)
        i += 1
    markers["APEX"] = (17, 3)
    for k, name in enumerate(_ZHONG, start=1):
        markers[name] = (17 + k, 3)
    markers["LVOT"] = (33, 3)
    return markers


def _sector_tags(rt: np.ndarray, sectors, prefix: str) -> np.ndarray:
    """Tag of each ``rt`` value by the sector table (lower bounds inclusive), ``rt`` = 1 as 0."""
    m = region_markers()
    bounds = np.array([b for b, _ in sectors])
    tags = np.array([m[f"{prefix}{name}"][0] for _, name in sectors], dtype=np.int32)
    r = np.where(rt >= 1.0, 0.0, rt)
    return tags[np.searchsorted(bounds, r, side="right") - 1]


def classify(
    tv: np.ndarray,
    level: np.ndarray,
    rt: np.ndarray,
    bridge: np.ndarray,
    rv_septum_fraction: float = 0.5,
) -> np.ndarray:
    """Region tag per cell from its values at the midpoint: ``tv`` (transventricular Laplace,
    0 LV, 1 RV), ``level`` (``ab`` or the short-axis position, [0, 1]), ``rt`` (ventricles
    [0, 1], RV bridge [1, 1.5]) and ``bridge`` (the cell's part: 0 ventricles, 1 LV bridge, 2 RV
    bridge). See the module docstring for the rules."""
    if not 0.0 <= rv_septum_fraction <= 1.0:
        raise ValueError(f"rv_septum_fraction must be in [0, 1], got {rv_septum_fraction}")
    tv, level, rt = (np.asarray(a, dtype=float) for a in (tv, level, rt))
    bridge = np.asarray(bridge)
    septal = (rt >= SEPTUM_START) & (rt < 1.0)
    if rv_septum_fraction == 1.0:
        rv_septum = septal
    else:
        rv_septum = septal & (tv > 1.0 - rv_septum_fraction)
    rv = np.where(septal, rv_septum, tv >= 0.5)

    apex, apical, mid = level <= LEVELS[0], level <= LEVELS[1], level <= LEVELS[2]
    lv_basal = _sector_tags(rt, AHA_SECTORS, "BASAL-")
    lv = np.where(
        apex,
        17,
        np.where(
            apical,
            _sector_tags(rt, AHA_APICAL_SECTORS, "APICAL-"),
            np.where(mid, lv_basal + 6, lv_basal),
        ),
    )
    rv_basal = _sector_tags(rt, ZHONG_SECTORS, "RV-BASAL-")
    rv_apical = _sector_tags(rt, ZHONG_APICAL_SECTORS, "RV-APICAL-")
    rvt = np.where(apical, rv_apical, np.where(mid, rv_basal + 5, rv_basal))
    tags = np.where(rv, rvt, lv)
    m = region_markers()
    tags = np.where(bridge == 1, m["LVOT"][0], tags)
    rv_bridge = np.where(rt < RV_BRIDGE_CUT, m["RV-INLET"][0], m["RV-OUTLET"][0])
    tags = np.where(bridge == 2, rv_bridge, tags)
    return tags.astype(np.int32)


def _cell_mean(values: np.ndarray) -> np.ndarray:
    """Row means of (n, 4) values, independent of the order within a row: sorted, then summed
    pairwise (exact for equal values)."""
    v = np.sort(values, axis=1)
    if v.shape[1] == 4:
        return ((v[:, 0] + v[:, 1]) + (v[:, 2] + v[:, 3])) / 4.0
    return v.sum(axis=1) / v.shape[1]


def _cell_rt(rt: np.ndarray) -> np.ndarray:
    """Midpoint ``rt`` of (n, k) vertex values in [0, 1]: a cell spanning more than half the
    circle straddles the 0/1 seam; its values below 1/2 are unwrapped by +1 before averaging,
    and a mean above 1 is wrapped back (a mean of exactly 1 stays 1, which the sectors read
    as 0)."""
    seam = (rt.max(axis=1) - rt.min(axis=1)) > 0.5
    v = np.where(seam[:, None] & (rt < 0.5), rt + 1.0, rt)
    mean = _cell_mean(v)
    return np.where(mean > 1.0, mean - 1.0, mean)


def _owned_cells(mesh: dolfinx.mesh.Mesh) -> np.ndarray:
    return np.arange(mesh.topology.index_map(mesh.topology.dim).size_local, dtype=np.int32)


def _short_axis(coords: Coordinates, vertex_bridge: np.ndarray) -> np.ndarray:
    """``s`` at every local P1 dof: the position along the long axis from the apex, divided by
    the largest such position over the ventricle vertices (collective)."""
    V = coords.tv.function_space
    x = dof_coordinates(V)[: num_dofs(V)]
    e = -np.asarray(coords.axes.long_axis, dtype=float)
    e = e / np.linalg.norm(e)
    d = (x - np.asarray(coords.axes.apex, dtype=float)) @ e
    n = V.dofmap.index_map.size_local
    vent = vertex_bridge[:n] == 0
    local = float(d[:n][vent].max()) if np.any(vent) else -np.inf
    length = V.mesh.comm.allreduce(local, op=MPI.MAX)
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("short-axis levels: the ventricles do not extend from the apex")
    return d / length


def regions(
    coords: Coordinates,
    levels: Literal["ab", "short-axis"] = "ab",
    rv_septum_fraction: float = 0.5,
) -> tuple[dolfinx.mesh.MeshTags, dict[str, tuple[int, int]], list[str]]:
    """AHA (LV, 1-17), Zhong (RV, 18-32) and LVOT (33) regions as cell tags. Collective.

    Parameters
    ----------
    coords
        A result of `compute` (or `load`); needs ``laplace["tv"]``.
    levels
        ``"ab"`` (default): levels from the apicobasal coordinate, as Cobiveco defines position;
        ``"short-axis"``: from planes perpendicular to the long axis (``coords.axes``), with the
        same fractions of the apex-to-base extent of the ventricles. The sectors come from ``rt``
        either way.
    rv_septum_fraction
        The RV's share of the septum in [0, 1], in the transventricular Laplace solution: 0.5
        (default) splits it where ``tv`` does, 1/3 approximates Doste et al. (2019).

    Returns
    -------
    tuple
        The tags of the owned cells (`dolfinx.mesh.MeshTags`, every owned cell tagged), the markers
        (`region_markers`) and the names of the regions without a cell on any rank (on a flat-base
        mesh at least ``RV-OUTLET``, ``RV-INLET`` and ``LVOT``), in tag order. Tags read back by
        `io.load` (``Coordinates.regions``) cover the ghost cells too.

    Raises
    ------
    ValueError
        For an unknown ``levels``, ``rv_septum_fraction`` outside [0, 1], ``coords`` that are not
        a Cobiveco or CobivecoX result (e.g. UVC), or ``coords`` without ``laplace["tv"]``.
    """
    if not isinstance(coords, Coordinates):
        raise ValueError(
            "regions need a Cobiveco or CobivecoX result (`compute` or `load`), got "
            f"{type(coords).__name__}"
        )
    if levels not in ("ab", "short-axis"):
        raise ValueError(f"levels must be 'ab' or 'short-axis', got {levels!r}")
    if not 0.0 <= rv_septum_fraction <= 1.0:
        raise ValueError(f"rv_septum_fraction must be in [0, 1], got {rv_septum_fraction}")
    if "tv" not in coords.laplace:
        raise ValueError("regions need the transventricular Laplace solution laplace['tv']")
    V = coords.tv.function_space
    mesh = V.mesh
    cells = _owned_cells(mesh)
    dofs = V.dofmap.list[cells]
    vb = np.zeros(num_dofs(V)) if coords.bridge is None else coords.bridge.x.array
    vb = np.rint(vb).astype(np.int8)
    b = vb[dofs]
    cell_bridge = np.where((b == 1).any(axis=1), 1, np.where((b == 2).any(axis=1), 2, 0))

    rt_v = coords.rt.x.array[dofs]
    rt = _cell_rt(np.clip(rt_v, 0.0, 1.0))
    # bridge cells: the mean over their own bridge vertices (the others carry ventricle values)
    on = b == cell_bridge[:, None]
    br = cell_bridge > 0
    if np.any(br):
        vals = np.where(on[br], rt_v[br], 0.0)
        rt[br] = np.sort(vals, axis=1).sum(axis=1) / on[br].sum(axis=1)
    tv = _cell_mean(coords.laplace["tv"].x.array[dofs])
    if levels == "ab":
        level = _cell_mean(coords.ab.x.array[dofs])
    else:
        level = _cell_mean(_short_axis(coords, vb)[dofs])

    values = classify(tv, level, rt, cell_bridge, rv_septum_fraction)
    tags = dolfinx.mesh.meshtags(mesh, mesh.topology.dim, cells, values)
    markers = region_markers()
    counts = np.zeros(34, dtype=np.int64)
    np.add.at(counts, values, 1)
    counts = mesh.comm.allreduce(counts, op=MPI.SUM)
    empty = [k for k, v in sorted(markers.items(), key=lambda kv: kv[1][0]) if counts[v[0]] == 0]
    return tags, markers, empty
