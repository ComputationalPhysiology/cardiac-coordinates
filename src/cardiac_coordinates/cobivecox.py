# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), computeRotationalBridges.m.
# Also computeApicobasalBridges.m, computeRotationalVentricles.m, computeApicobasalVentricles.m and
# functions/createBoundarySurfacesAB.m, createBoundarySurfacesRT.m,
# createBoundarySurfaceRVLVOnVentricle.m, mapSurfaceClassesOnToBridge.m,
# prepareMeshVentricularVolume.m, prepareSeptalSurface.m, mapCoordinateFromMeshToSubmeshBary.m and
# baryInterpMat.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
"""CobivecoX rotational and apicobasal coordinates on the intervalvular bridges and the ventricles.

Call order of ``computeAllCobivecoX`` after the bridges are split off (`bridges.split_bridges`):

1. Bridges (``computeRotationalBridges.m``, ``computeApicobasalBridges.m``), each on its own cells.
   Boundary classes: 1 the outflow valve (AV/PV), 2 the inflow valve (MV/TV), 3 and 4 the two cut
   faces towards the ventricles (``createBoundarySurfacesAB.m``: the two largest connected parts of
   the interface; 4 is the one further towards the septum, MATLAB's variable names say the
   opposite, the code wins). Laplace solutions ``abLaplace`` (0 on class 3, 1 on class 4) and
   ``rtLaplace`` (0 on class 1, 1 on class 2); with ``T_rt = grad tm x grad abLaplace`` and
   ``T_ab = grad tm x grad rtLaplace`` (normalised), trajectory distances give
   ``rt = 1 + (1 - d1/(d1 + d2))/2`` (``d1`` from class 1 along ``T_rt``, ``d2`` from class 2
   along ``-T_rt``) and ``ab = 1 + d3/(d3 + d4)/2`` (from classes 3 and 4 along ``+-T_ab``).
   The ratios are clipped to [0, 1], so ``rt`` and ``ab`` stay in [1, 1.5] (not in the authors'
   code; author's decision, 2026-12-03): next to the class where a distance is 0, its
   discretisation error can flip its sign, and the ratio then leaves [0, 1] at a few vertices
   (``ab`` up to 1.67 and ``rt`` down to 0.35 measured on fresh UKB meshes). The largest change is
   recorded (``bridge_clipped``), and one above `BRIDGE_CLIPPED_WARN` is logged as a warning.
2. Ventricles (``computeRotationalVentricles.m``, ``computeApicobasalVentricles.m``), on the
   cells that are no bridge cell: the transventricular Laplace solution and the septum again on
   these cells (``prepareSeptalSurface.m`` remeshes it), the ridge Laplace solution (0 on EPI,
   without BASE, 1 on the septum), then `rotational.rotational_on` and
   `apicobasal.apicobasal_on` with the base = the valves and the cut faces (classes 5 to 10).
   The vertices of the cut faces that are not on the input surface take the class of the
   nearest input-surface vertex (MATLAB ``vtkArrayMapperNearestNeighbor``).
3. Result: on the bridge vertices (`Bridges.boundary_dofs` ``lv_bridge``/``rv_bridge``) the bridge
   values, elsewhere the ventricle values. A ventricle vertex without a ventricle cell takes the
   barycentric extrapolation from the ventricle cell with the nearest centroid (``baryInterpMat``),
   with ``rt = atan2(rtSin, rtCos)/2 pi`` from the clipped extrapolated sine and cosine.

MATLAB remeshes the ventricles twice (``m1Ventricles`` along the transventricular, ``m2Ventricles``
along the ridge 0.5 level set); here the cell sets are staircases on the input mesh, as in
`transventricular` and `rotational`. Every class and component is computed from gathered data in a
partition-independent order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from mpi4py import MPI

import dolfinx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .apicobasal import _hex_weights, apicobasal_on, solve_3x3
from .axes import HeartAxes
from .bridges import LV_BRIDGE, RV_BRIDGE, Bridges
from .cells import is_hex
from .markers import Boundaries
from .parallel import (
    TIE_RTOL,
    Submesh,
    canonical_ids,
    dof_coordinates,
    gather,
    global_dofs,
    nearest,
    num_dofs,
    or_reduce,
    owned_to_ghosts,
    submesh,
)
from .rotational import TRAJECTORY_REGULARIZATION, _to_parent, rotational_on
from .solvers import laplace, normalized_gradient, trajectory_distance
from .transmural import Transmural
from .transventricular import Septum, boundary_dofs
from .virtual import virtual_tets

__all__ = [
    "SURFACE_CLASSES",
    "bridge_field",
    "cobivecox_coordinates",
    "extrapolate_from",
    "flag_components",
]

#: MATLAB surface classes (``prepareMesh0.m``); a vertex on several surfaces takes the lowest
SURFACE_CLASSES: dict[str, int] = {
    "base": 1,
    "epi": 2,
    "lv_endo": 3,
    "rv_endo": 4,
    "mv": 5,
    "tv": 6,
    "av": 7,
    "pv": 8,
}

#: per bridge: cell label, outflow valve (class 1), inflow valve (class 2), the sign of
#: ``left_right`` pointing to the septum (``createBoundarySurfacesAB`` ``referenceVectorSeptum``)
_BRIDGES = {
    "lv": (LV_BRIDGE, "av", "mv", 1.0),
    "rv": (RV_BRIDGE, "pv", "tv", -1.0),
}

#: a clipping of bridge ``rt`` or ``ab`` larger than this (10 % of [1, 1.5]) is logged as a warning:
#: the discretisation error next to the classes stays below it (0.027 on the reference cases)
BRIDGE_CLIPPED_WARN = 0.05

logger = logging.getLogger("cardiac_coordinates")


# --- helpers ----------------------------------------------------------------------------------


def _cell_flags(V: dolfinx.fem.FunctionSpace, cells: np.ndarray) -> np.ndarray:
    """Dofs of the given local cells (bool per dof), or-reduced over the ranks."""
    flags = np.zeros(num_dofs(V), dtype=bool)
    flags[V.dofmap.list[cells]] = True
    return or_reduce(V, flags)


def _mask(V: dolfinx.fem.FunctionSpace, dofs: np.ndarray) -> np.ndarray:
    m = np.zeros(num_dofs(V), dtype=bool)
    m[np.asarray(dofs, dtype=np.int64)] = True
    return m


def _dofs(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(mask).astype(np.int32)


def _owned_points(V: dolfinx.fem.FunctionSpace, mask: np.ndarray, *values: np.ndarray):
    """Coordinates (and ``values``) of the owned dofs in ``mask``, gathered on every rank and
    sorted by coordinates (a partition-independent order)."""
    n = V.dofmap.index_map.size_local
    own = np.flatnonzero(mask[:n])
    x = dof_coordinates(V)[:n]
    comm = V.mesh.comm
    pts = gather(comm, x[own]).reshape(-1, 3)
    order = np.lexsort(pts.T[::-1])
    out = [pts[order]]
    out += [gather(comm, np.asarray(v)[own])[order] for v in values]
    return out


def flag_components(
    V: dolfinx.fem.FunctionSpace, flags: np.ndarray, cells: np.ndarray
) -> np.ndarray:
    """Connected parts of the flagged dofs, linked when they share one of ``cells``.

    ``flags``: bool per local dof, the same on every rank that holds the dof; ``cells``: bool per
    local cell. Returns the part number per local dof (-1 when not flagged), numbered by decreasing
    size, ties by the lowest coordinates, so the numbering does not depend on the partition.
    Collective.
    """
    comm = V.mesh.comm
    cd = V.dofmap.list
    gd = global_dofs(V).astype(np.int64)
    n = V.dofmap.index_map.size_local
    x = dof_coordinates(V)[: num_dofs(V)]
    flags = np.asarray(flags, dtype=bool)
    own = np.flatnonzero(flags[:n])
    g = gather(comm, gd[own])
    px = gather(comm, x[own]).reshape(-1, 3)
    fc = flags[cd] & np.asarray(cells, dtype=bool)[:, None]
    rows, cols = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
    for i in range(cd.shape[1]):
        for j in range(i + 1, cd.shape[1]):
            m = fc[:, i] & fc[:, j]
            rows.append(gd[cd[m, i]])
            cols.append(gd[cd[m, j]])
    a = gather(comm, np.concatenate(rows))
    b = gather(comm, np.concatenate(cols))
    out = np.full(num_dofs(V), -1, dtype=np.int64)
    if g.size == 0:
        return out
    order = np.argsort(g)
    gs = g[order]
    ia = order[np.searchsorted(gs, a)]
    ib = order[np.searchsorted(gs, b)]
    graph = coo_matrix((np.ones(ia.size), (ia, ib)), shape=(g.size, g.size))
    _, comp = connected_components(graph, directed=False)
    sizes = np.bincount(comp)
    # the lexicographically smallest point of each part
    o = np.lexsort(px.T[::-1])
    first = np.full(sizes.size, -1, dtype=np.int64)
    rank_of = np.empty(g.size, dtype=np.int64)
    rank_of[o] = np.arange(g.size)
    first_rank = np.full(sizes.size, np.iinfo(np.int64).max)
    np.minimum.at(first_rank, comp, rank_of)
    first[:] = first_rank
    new = np.empty(sizes.size, dtype=np.int64)
    new[np.lexsort((first, -sizes))] = np.arange(sizes.size)
    local = np.flatnonzero(flags)
    out[local] = new[comp[order[np.searchsorted(gs, gd[local])]]]
    return out


def extrapolate_from(
    V: dolfinx.fem.FunctionSpace, sm: Submesh, values: list[np.ndarray], target: np.ndarray
) -> list[np.ndarray]:
    """Submesh P1 ``values`` at the parent dofs in ``target`` (bool per local dof, the same on
    every rank), by ``baryInterpMat``: the barycentric interpolation in the submesh cell holding
    the point, else extrapolation from the cell with the nearest centroid. Returns arrays over the
    parent's local dofs (NaN outside ``target``). Collective.
    """
    comm = V.mesh.comm
    n = V.dofmap.index_map.size_local
    gd = global_dofs(V).astype(np.int64)
    x = dof_coordinates(V)[: num_dofs(V)]
    target = np.asarray(target, dtype=bool)
    own = np.flatnonzero(target[:n])
    pts = gather(comm, x[own]).reshape(-1, 3)
    g = gather(comm, gd[own])
    outs = [np.full(num_dofs(V), np.nan) for _ in values]
    if g.size == 0:
        return outs
    acc = _bary_values(sm, pts, values)
    order = np.argsort(g)
    local = np.flatnonzero(target)
    pos = order[np.searchsorted(g[order], gd[local])]
    for j, out in enumerate(outs):
        out[local] = acc[pos, j]
    return outs


def _bary_values(sm: Submesh, pts: np.ndarray, values: list[np.ndarray], k: int = 16):
    """``baryInterpMat`` rows at ``pts`` (the same on every rank) applied to ``values``.

    A point in a submesh cell (barycentric coordinates >= -1e-10) is interpolated there; else the
    cell with the nearest centroid is used (extrapolating). Ties (within `TIE_RTOL`) go to the
    lexicographically smallest centroid, over all ranks, so the choice does not depend on the
    partition (MATLAB takes the first cell). Returns a (len(pts), len(values)) array on every rank.
    """
    Vs = sm.V
    mesh = Vs.mesh
    comm = mesh.comm
    tdim = mesh.topology.dim
    owned = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    npts, nval = len(pts), len(values)
    vt = virtual_tets(Vs, canonical_ids(Vs)) if is_hex(mesh) else None  # collective
    dist = np.full(npts, np.inf)
    cen = np.full((npts, 3), np.inf)
    val = np.zeros((npts, nval))
    if owned.size:
        xs = dof_coordinates(Vs)[: num_dofs(Vs)]
        # centroids independent of the local vertex order of a cell (sorted before summing)
        mid = np.sort(xs[Vs.dofmap.list[owned]], axis=1).sum(axis=1) / Vs.dofmap.list.shape[1]
        kk = min(k, owned.size)
        d, idx = cKDTree(mid).query(pts, k=kk)
        d, idx = d.reshape(npts, kk), idx.reshape(npts, kk)
        cdofs = Vs.dofmap.list[owned[idx]]  # (npts, kk, w)
        if vt is None:
            X = xs[cdofs]
            T = np.transpose(X[:, :, 1:] - X[:, :, :1], (0, 1, 3, 2))
            lam = solve_3x3(T, (pts[:, None, :] - X[:, :, 0])[..., None])[..., 0]
            bary = np.concatenate([1.0 - lam.sum(axis=2, keepdims=True), lam], axis=2)
            inside = bary.min(axis=2) >= -1e-10
        else:  # hexahedra: the weights of their virtual tets on the corners (`_hex_weights`)
            score, wts = _hex_weights(
                vt, owned[idx].ravel(), np.repeat(pts, kk, axis=0), cdofs.reshape(-1, 8), tol=1e-10
            )
            bary = wts.reshape(npts, kk, 8)
            inside = score.reshape(npts, kk) >= -1e-10
        d = np.where(inside, 0.0, d)  # a containing cell wins
        tied = d <= d.min(axis=1, keepdims=True) * (1.0 + TIE_RTOL) + 1e-300
        c = mid[idx]
        key = np.where(tied[..., None], c, np.inf)
        best = np.lexsort((key[..., 2].T, key[..., 1].T, key[..., 0].T), axis=0)[0]
        r = np.arange(npts)
        dist = d.min(axis=1)
        cen = c[r, best]
        for j, v in enumerate(values):
            val[:, j] = (bary[r, best] * np.asarray(v)[cdofs[r, best]]).sum(axis=1)
    all_d = np.stack(comm.allgather(dist))
    all_c = np.stack(comm.allgather(cen))
    all_v = np.stack(comm.allgather(val))
    dmin = all_d.min(axis=0)
    tied = all_d <= dmin * (1.0 + TIE_RTOL) + 1e-300
    key = np.where(tied[..., None], all_c, np.inf)
    win = np.lexsort((key[..., 2], key[..., 1], key[..., 0]), axis=0)[0]
    return all_v[win, np.arange(npts)]


def bridge_field(V: dolfinx.fem.FunctionSpace, bridges: Bridges) -> dolfinx.fem.Function:
    """The ``bridge`` field: 0 ventricles, 1 LV bridge, 2 RV bridge, from the point labels
    `Bridges.boundary_dofs` ``lv_bridge``/``rv_bridge`` (the LV overwriting, as MATLAB)."""
    f = dolfinx.fem.Function(V, name="bridge")
    v = np.zeros(num_dofs(V))
    v[or_reduce(V, _mask(V, bridges.boundary_dofs["rv_bridge"]))] = RV_BRIDGE
    v[or_reduce(V, _mask(V, bridges.boundary_dofs["lv_bridge"]))] = LV_BRIDGE
    f.x.array[:] = v
    return f


def _surface_class(V, ffun, b: Boundaries) -> np.ndarray:
    """The MATLAB surface class of each local dof (0 inside), the lowest class on rims."""
    cls = np.zeros(num_dofs(V), dtype=np.int8)
    for key, c in sorted(SURFACE_CLASSES.items(), key=lambda kv: -kv[1]):
        tag = getattr(b, key)
        if tag is not None:
            cls[boundary_dofs(V, ffun, [tag])] = c
    return cls


def _nearest_class(V, surface_class: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Class of the nearest input-surface vertex for the dofs in ``query`` (0 elsewhere)."""
    pts, cls = _owned_points(V, surface_class > 0, surface_class)
    n = V.dofmap.index_map.size_local
    out = np.zeros(n)
    q = np.flatnonzero(query[:n])
    if q.size and len(pts):
        x = dof_coordinates(V)[:n]
        out[q] = cls[nearest(pts, x[q])]
    return np.rint(owned_to_ghosts(V, out)).astype(np.int8)


def _nearest_surface(V, surface: np.ndarray, valve: np.ndarray) -> np.ndarray:
    """``createBoundarySurfacesRT.m``: the ``surface`` dofs (bool) that are the nearest surface
    vertex of some ``valve`` vertex (``knnsearch`` from the valve points)."""
    gd = global_dofs(V).astype(np.int64)
    spts, sg = _owned_points(V, surface, gd)
    (vpts,) = _owned_points(V, valve)
    if len(spts) == 0 or len(vpts) == 0:
        return np.zeros(num_dofs(V), dtype=bool)
    hit = np.unique(nearest(spts, vpts))
    return np.isin(gd, sg[hit]) & surface


def _require(comm, name: str, dofs: np.ndarray, owned: int) -> None:
    if comm.allreduce(int(np.sum(dofs < owned))) == 0:
        raise ValueError(f"CobivecoX: no {name} vertices")


@dataclass(frozen=True)
class _Bridge:
    sm: Submesh
    rt: np.ndarray
    ab: np.ndarray
    ab_laplace: np.ndarray
    rt_laplace: np.ndarray
    clipped: dict[str, float]  # largest change of rt and ab by the clipping (all ranks)


def _bridge(
    V, sm: Submesh, tm, classes: dict[str, np.ndarray], petsc_options, trajectory_options, name
) -> _Bridge:
    """rt and ab on one bridge (``computeRotationalBridges.m``, ``computeApicobasalBridges.m``).
    ``classes``: dof masks of the bridge's P1 space for ``ot``, ``it``, ``fw``, ``sept``."""
    Vs = sm.V
    comm = Vs.mesh.comm
    ns = Vs.dofmap.index_map.size_local
    d = {k: _dofs(v) for k, v in classes.items()}
    for k, v in d.items():
        _require(comm, f"{name} bridge {k}", v, ns)
    tm_s = dolfinx.fem.Function(Vs)
    tm_s.x.array[:] = tm.x.array[sm.parent_dofs]
    abl = laplace(Vs, [(d["fw"], 0.0), (d["sept"], 1.0)], petsc_options, f"ab_{name}_bridge")
    rtl = laplace(Vs, [(d["ot"], 0.0), (d["it"], 1.0)], petsc_options, f"rt_{name}_bridge")
    t_tm = normalized_gradient(tm_s)
    eps = TRAJECTORY_REGULARIZATION

    def ratio(other: dolfinx.fem.Function, start: np.ndarray, end: np.ndarray, label: str):
        t_o = normalized_gradient(other)
        T = dolfinx.fem.Function(t_tm.function_space)
        T.x.array[:] = np.cross(t_tm.x.array.reshape(-1, 3), t_o.x.array.reshape(-1, 3)).ravel()
        d1 = trajectory_distance(Vs, T, start, trajectory_options, f"{label}_{name}_1", eps)
        T.x.array[:] = -T.x.array
        d2 = trajectory_distance(Vs, T, end, trajectory_options, f"{label}_{name}_2", eps)
        a, b = d1.x.array, d2.x.array
        total = a + b
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(total != 0.0, a / total, 0.0)

    raw = {"rt": ratio(abl, d["ot"], d["it"], "rt"), "ab": ratio(rtl, d["fw"], d["sept"], "ab")}
    clipped = {}
    for k, r in raw.items():
        c = np.clip(r, 0.0, 1.0)
        # the change of rt or ab is half the change of the ratio
        change = 0.5 * float(np.max(np.abs(r - c)[:ns], initial=0.0))
        clipped[k] = float(comm.allreduce(change, op=MPI.MAX))
        raw[k] = c
    rt = 1.0 + 0.5 * (1.0 - raw["rt"])
    ab = 1.0 + 0.5 * raw["ab"]
    return _Bridge(
        sm=sm,
        rt=rt,
        ab=ab,
        ab_laplace=abl.x.array.copy(),
        rt_laplace=rtl.x.array.copy(),
        clipped=clipped,
    )


def _function(V, values: np.ndarray, name: str) -> dolfinx.fem.Function:
    f = dolfinx.fem.Function(V, name=name)
    f.x.array[:] = values
    return f


# --- driver -----------------------------------------------------------------------------------


def cobivecox_coordinates(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    septum: Septum,
    transmural: Transmural,
    axes: HeartAxes,
    bridges: Bridges,
    petsc_options: dict | None = None,
    trajectory_petsc_options: dict | None = None,
    *,
    info: dict | None = None,
) -> dict[str, dolfinx.fem.Function]:
    """CobivecoX ``rt``, ``rtSin``, ``rtCos``, ``ab`` and ``bridge`` on the P1 space ``V``.
    Collective.

    ``transmural`` must be the CobivecoX one (``tm`` with BASE epicardial). BASE is optional:
    without it EPI is the whole epicardium (the ridge's zero set as with BASE) and the spline
    misfit of ``ab`` is measured from the ventricles' base (valves and cut faces) instead of from
    BASE. Returns P1 functions
    under ``rt``, ``rtSin``, ``rtCos``, ``ab``, ``bridge`` and the Laplace solutions under
    ``laplace/<name>`` (``tv_ventricles``, ``ridge_ventricles``, ``ab_ventricles``,
    ``ab_lv_bridge``, ``rt_lv_bridge``, ``ab_rv_bridge``, ``rt_rv_bridge``; 0 outside their part).
    Conventions as the code: ventricles ``rt`` in [0, 1] (free wall [0, 2/3], septum [2/3, 1]) and
    ``ab`` in [0, 1]; bridges ``rt = 1 + (1 - ratio)/2`` (1.5 at the outflow valve, 1 at the inflow
    valve) and ``ab = 1 + ratio/2`` (1 at the cut face away from the septum), the ratios clipped to
    [0, 1] (see the module docstring).
    ``trajectory_petsc_options`` governs the trajectory-distance solves (default
    `solvers.default_trajectory_petsc_options`, a direct solve), ``petsc_options`` all others.

    ``info`` (optional dict) receives ``ab_extrapolation`` (see `apicobasal.extrapolate`) and the
    internal boundaries as local dof arrays: ``septal_dofs`` (the ventricles' septum),
    ``ridge_dofs`` (the ventricles' ridge) and ``cut_dofs`` (the cut faces, classes 3/4 of the
    bridges = 9/10 of the ventricles) and ``extrapolated_dofs`` (ventricle vertices without a
    ventricle cell, see above), and ``bridge_clipped``: per bridge (``lv``, ``rv``) the largest
    change of ``rt`` and ``ab`` by the clipping to [1, 1.5], over all ranks (0 where nothing was
    clipped).
    """
    missing = [k for k in ("mv", "av", "tv", "pv") if getattr(b, k) is None]
    if missing:
        raise ValueError(f"CobivecoX coordinates need all four valves; missing {missing}")
    mesh = V.mesh
    comm = mesh.comm
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    label = np.asarray(bridges.cell_label)
    if label.shape != (ncells,):
        raise ValueError(f"bridges.cell_label has shape {label.shape}, expected ({ncells},)")
    cells = np.arange(ncells, dtype=np.int32)

    surface_class = _surface_class(V, ffun, b)
    on_surface = surface_class > 0
    valve = {k: _mask(V, boundary_dofs(V, ffun, [getattr(b, k)])) for k in ("mv", "av", "tv", "pv")}
    vent_vertices = _cell_flags(V, label == 0)

    # --- bridges: cut faces (createBoundarySurfacesAB), valve classes (createBoundarySurfacesRT,
    # mapSurfaceClassesOnToBridge), rt and ab
    cut = np.zeros(num_dofs(V), dtype=bool)
    results: dict[str, _Bridge] = {}
    for name, (lab, ot_valve, it_valve, side) in _BRIDGES.items():
        in_bridge = _cell_flags(V, label == lab)
        others = _cell_flags(V, label != lab)
        interface = in_bridge & vent_vertices
        comp = flag_components(V, interface, label == lab)
        if comm.allreduce(int(comp.max(initial=-1)), op=MPI.MAX) < 1:
            raise ValueError(
                f"CobivecoX: the {name.upper()} bridge has fewer than two cut faces towards the "
                "ventricles"
            )
        means = []
        for c in (0, 1):
            (pts,) = _owned_points(V, comp == c)
            means.append(pts.mean(axis=0))
        ref = side * axes.left_right
        # the cut face further towards the septum is class 4 (MATLAB's "Septum" boundary)
        sept_c = 1 if float((means[1] - means[0]) @ ref) > 0 else 0
        fw, sept = comp == 1 - sept_c, comp == sept_c
        cut |= fw | sept
        surface = in_bridge & (on_surface | others)
        ot = _nearest_surface(V, surface, valve[ot_valve])
        it = _nearest_surface(V, surface, valve[it_valve]) & ~ot
        fw &= ~(ot | it)
        sept &= ~(ot | it)
        sm = submesh(mesh, cells[label == lab])
        pd = sm.parent_dofs
        classes = {"ot": ot[pd], "it": it[pd], "fw": fw[pd], "sept": sept[pd]}
        results[name] = _bridge(
            V, sm, transmural.tm, classes, petsc_options, trajectory_petsc_options, name
        )
        large = {k: c for k, c in results[name].clipped.items() if c > BRIDGE_CLIPPED_WARN}
        if large and comm.rank == 0:  # the same values on every rank: log once
            logger.warning(
                "%s bridge: clipping the trajectory-distance ratio to [0, 1] changed %s; the "
                "distances are unreliable near this bridge's valves (often a coarse mesh); "
                "see docs/differences.md",
                name.upper(),
                ", ".join(f"{k} by up to {c:.3g}" for k, c in large.items()),
            )

    # --- ventricles: classes of the cut-face vertices (nearest input-surface vertex)
    # vertices of the ventricles' cut faces (all parts) that are not on the input surface
    near = _nearest_class(
        V, surface_class, vent_vertices & _cell_flags(V, label != 0) & ~on_surface
    )

    def cls(key: str) -> np.ndarray:
        c = SURFACE_CLASSES[key]
        tag = getattr(b, key)
        return _mask(V, boundary_dofs(V, ffun, [tag])) | (near == c)

    epi = cls("epi")
    # the spline misfit's base: BASE (class 1) as the code; without BASE (UKB meshes) the
    # ventricles' base itself (valves and cut faces, ``base_v``)
    base_class1 = cls("base") if b.base is not None else None
    lv_endo, rv_endo = cls("lv_endo"), cls("rv_endo")
    base_ab = valve["mv"] | valve["av"] | valve["tv"] | valve["pv"] | cut

    smv = submesh(mesh, cells[label == 0])
    Vv = smv.V
    pd = smv.parent_dofs
    nv_owned = Vv.dofmap.index_map.size_local

    # transventricular Laplace and septum on the ventricles (prepareSeptalSurface.m)
    lv_d = _dofs(lv_endo[pd])
    rv_d = _dofs(rv_endo[pd] & ~lv_endo[pd])
    _require(comm, "ventricular LV_ENDO", lv_d, nv_owned)
    _require(comm, "ventricular RV_ENDO", rv_d, nv_owned)
    tv_l = laplace(Vv, [(lv_d, 0.0), (rv_d, 1.0)], petsc_options, "tv_ventricles")
    rv_cells = tv_l.x.array[Vv.dofmap.list].mean(axis=1) >= 0.5
    sept_v = _cell_flags(Vv, rv_cells) & _cell_flags(Vv, ~rv_cells)
    sept_d = _dofs(sept_v)
    _require(comm, "ventricular septal", sept_d, nv_owned)

    # ridge Laplace on the ventricles: 0 on EPI (class 2 only), 1 on the septum
    zero = _dofs(epi[pd] & ~sept_v)
    ridge = laplace(Vv, [(zero, 0.0), (sept_d, 1.0)], petsc_options, "ridge_ventricles")

    tm_v = dolfinx.fem.Function(Vv)
    tm_v.x.array[:] = transmural.tm.x.array[pd]
    base_v = _dofs(base_ab[pd])
    _require(comm, "ventricular base (valves and cut faces)", base_v, nv_owned)
    rot = rotational_on(
        Vv,
        rv_cells,
        tm_v,
        ridge,
        base_v,
        _dofs(epi[pd]),
        axes,
        petsc_options,
        trajectory_petsc_options,
    )
    ab_info: dict = {}
    ab_v = apicobasal_on(
        Vv,
        tm_v,
        rot.ab_laplace,
        rot.rt_sin,
        rot.rt_cos,
        base_v,
        axes.apex,
        petsc_options=petsc_options,
        info=ab_info,
        misfit_base_dofs=None if base_class1 is None else _dofs(base_class1[pd]),
    )

    # --- result on the input mesh
    bf = bridge_field(V, bridges)
    bridge = bf.x.array
    rt_v, has_v = _to_parent(V, smv, rot.rt.x.array)
    sin_v, _ = _to_parent(V, smv, rot.rt_sin.x.array)
    cos_v, _ = _to_parent(V, smv, rot.rt_cos.x.array)
    abv, _ = _to_parent(V, smv, ab_v.x.array)
    lost = (bridge == 0) & ~has_v
    if comm.allreduce(int(np.sum(lost[: V.dofmap.index_map.size_local]))):
        s_e, c_e, a_e = extrapolate_from(
            V, smv, [rot.rt_sin.x.array, rot.rt_cos.x.array, ab_v.x.array], lost
        )
        s_e, c_e = np.clip(s_e[lost], -1.0, 1.0), np.clip(c_e[lost], -1.0, 1.0)
        rt_v[lost] = np.mod(np.arctan2(s_e, c_e) / (2 * np.pi), 1.0)
        sin_v[lost], cos_v[lost] = s_e, c_e
        abv[lost] = np.clip(a_e[lost], 0.0, 1.0)

    rt = np.where(bridge == 0, rt_v, 0.0)
    sin = np.where(bridge == 0, sin_v, 0.0)
    cos = np.where(bridge == 0, cos_v, 0.0)
    ab = np.where(bridge == 0, abv, 0.0)
    laplace_out: dict[str, np.ndarray] = {}
    for name, (lab, *_rest) in _BRIDGES.items():
        r = results[name]
        rt_b, has_b = _to_parent(V, r.sm, r.rt)
        ab_b, _ = _to_parent(V, r.sm, r.ab)
        on = bridge == lab
        if mesh.comm.allreduce(int(not np.all(has_b[on])), op=MPI.MAX):
            raise RuntimeError(f"a {name.upper()} bridge vertex without a bridge cell")
        rt[on] = rt_b[on]
        ab[on] = ab_b[on]
        sin[on] = np.sin(2 * np.pi * rt_b[on])
        cos[on] = np.cos(2 * np.pi * rt_b[on])
        for key, vals in (("ab", r.ab_laplace), ("rt", r.rt_laplace)):
            v, has = _to_parent(V, r.sm, vals)
            laplace_out[f"{key}_{name}_bridge"] = np.where(has, v, 0.0)
    for key, fn in (("tv", tv_l), ("ridge", ridge), ("ab", rot.ab_laplace)):
        v, has = _to_parent(V, smv, fn.x.array)
        laplace_out[f"{key}_ventricles"] = np.where(has, v, 0.0)

    if info is not None:
        ridge_v = np.zeros(num_dofs(Vv), dtype=bool)
        ridge_v[rot.ridge_ant_dofs] = True
        ridge_v[rot.ridge_post_dofs] = True

        def up(mask_v: np.ndarray) -> np.ndarray:
            m = np.zeros(num_dofs(V), dtype=bool)
            m[pd[mask_v]] = True
            return _dofs(or_reduce(V, m))

        info.update(
            bridge_clipped={name: dict(r.clipped) for name, r in results.items()},
            ab_extrapolation=ab_info,
            septal_dofs=up(sept_v),
            ridge_dofs=up(ridge_v),
            cut_dofs=_dofs(cut),
            extrapolated_dofs=_dofs(lost),
        )

    out = {
        "rt": _function(V, rt, "rt"),
        "rtSin": _function(V, sin, "rtSin"),
        "rtCos": _function(V, cos, "rtCos"),
        "ab": _function(V, ab, "ab"),
        "bridge": bf,
    }
    for k, v in laplace_out.items():
        out[f"laplace/{k}"] = _function(V, v, k)
    return out
