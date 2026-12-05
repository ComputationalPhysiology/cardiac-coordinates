"""The valve bridges of UVC (Bayer 2018 §2.9.2, Fig. 9): the LV bridge (MV-AV) and the RV bridge
(TV-PV).

On a mesh with valve openings the wall between the inflow and the outflow valve of a ventricle is a
*bridge*: in the LV the mitral-aortic continuity with the outflow tract, in the RV the wall between
the tricuspid and the pulmonary valve with the RV outflow tract. Bayer et al. place a ring by hand
around the base of each bridge, solve z in the bridge with 1.0 on the part of the ring touching the
free wall and 1.25 on the part touching the septum, and φ with -π on the mitral and tricuspid and
+π on the aortic and pulmonary side; the bridge values replace the ventricle's, so z > 1 only in
the bridges. No implementation of this is public (``@uvc`` has no bridges), so the rules below are
ours (docs/differences.md). Both bridges follow the same rules (`valve_bridge`, ``ventricle``
``"lv"`` or ``"rv"``); "inflow" is the MV / TV, "outflow" the AV / PV:

1. **The bridge** is the CobivecoX cut of the ventricle (`bridges.split_bridge`, its two valves
   only, the same cut as `bridges.split_bridges` makes on the same inputs), the cells with a
   cut-off vertex, grown by the **outflow collar**: every cell with a vertex on the AV / PV facets
   joins it (author's decision: the outflow valve belongs to the bridge; the cut alone holds only
   the part of the outflow rim between its two paths, about 60 % of the AV on the UKB mean
   shape). The collar is one cell layer around the outflow rim, so it cannot reach into the
   ventricle. The bridge's vertices are the vertices of its cells (``UVC.bridge`` = 1 for the LV,
   2 for the RV).
2. **The ring** is the bridge's boundary inside the mesh: the vertices of bridge cells that are
   also on a cell outside the bridge. It separates the bridge from the ventricle.
3. **Septal and free-wall ring.** The cut surface (the ring of the cut before the collar) falls
   into connected parts (vertices linked through the cut's bridge cells,
   `cobivecox.flag_components`): the two cut faces, one where each path of the cut ran, and
   sometimes small islands. Of the two largest parts, the one with the smaller mean
   distance (Euclidean, exact sums) of its vertices to the septal surface is the septal ring, the
   other the free-wall ring; a vertex of a smaller part joins the part of its nearest vertex of the
   two (ties to the lowest canonical id). Septal surface: BiV (`biv_septal_surface`), the vertices
   of the RV septum facets and of the ventricle's own side of the LV/RV interface (the boundary of
   its submesh inside the mesh, `split.Split.interface_lv` / ``interface_rv``); LV-only, the
   vertices of the facets facing the RV (RV_SEPTUM, SEPTAL_BRIDGE). A rule per vertex (septal
   when nearer to the septal surface than to the epicardium) labels no ring vertex septal on the
   UKB mean shape: the cut faces reach the epicardium all along (docs/differences.md). Every step
   works on gathered data with the exact input coordinates, so every partition gives the same
   split.
4. **z in the bridge**: a Laplace solution on the bridge cells with 1.0 on the free-wall ring and
   1.25 on the septal ring (`RING_FREE_WALL`, `RING_SEPTUM`); the valve rims and the collar's
   part of the ring are free (a label there would switch from 1 to 1.25 inside the one-cell
   collar). It is clipped to [1, 1.25]: on obtuse tetrahedra the discrete maximum principle fails
   (as for ρ), and the largest excursion is recorded (``info["z_clipped"]``, ``"phi_clipped"``
   for φ).
5. **φ in the bridge**: a Laplace solution on the bridge cells with -π on the bridge's vertices on
   the inflow valve and +π on those on the outflow valve (`PHI_INFLOW`, `PHI_OUTFLOW`); a vertex
   on both valves is in neither set; the ring is free; clipped to [-π, π].
6. **ρ in the bridge** (`bridge_rho`): a Laplace solution on the bridge cells with 0 on the
   ventricle's endocardium (LV_ENDO; RV_ENDO and RV_SEPTUM), 1 on the bridge's outer surface (EPI,
   and BASE where the mesh tags it so) and the ventricle's ρ on the ring, clipped to [0, 1].

The ventricles' side (in `compute`): z with the base = the rings and the valve rims outside the
bridges (the MV and TV outside them; the valves of a bridge that is not cut); ρ and φ as without
the bridges, on the same submeshes (the bridge cells stay in them), then replaced on the bridges;
ν = -1 on the LV bridge, +1 on the RV bridge. A cut that fails (`bridges.BridgePathError`, also
for a bridge without a vertex on one of its valves, a band that does not cut the mesh, fewer than
two cut faces, or a connected part of the bridge without a ring or valve vertex) is a fallback in
`compute` for that bridge only: one warning, its valve facets as the base.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np
import ufl
from scipy.spatial import cKDTree

from ..bridges import VENTRICLE_VALVES, BridgePathError, split_bridge
from ..markers import Boundaries
from ..parallel import (
    canonical_ids,
    dof_coordinates,
    exact_sum,
    gather,
    nearest,
    num_dofs,
    or_reduce,
    owned_to_ghosts,
    submesh,
)
from ..solvers import _solve
from ..solvers import laplace as _laplace
from .inputs import cobiveco_tags
from .split import Split, _facet_mask, _owned_facets

__all__ = [
    "PHI_INFLOW",
    "PHI_OUTFLOW",
    "RING_FREE_WALL",
    "RING_SEPTUM",
    "CutInputs",
    "ValveBridge",
    "biv_bridge",
    "biv_cut_inputs",
    "biv_lv_bridge",
    "biv_rv_bridge",
    "biv_septal_surface",
    "bridge_rho",
    "lv_bridge",
    "lv_long_axis",
    "rv_bridge",
    "septal_ring",
    "valve_bridge",
]

#: z on the ring touching the free wall and on the ring touching the septum (Bayer 2018 §2.9.2)
RING_FREE_WALL = 1.0
RING_SEPTUM = 1.25
#: φ on the inflow (mitral) and outflow (aortic) side of the bridge (Bayer 2018 §2.9.2)
PHI_INFLOW = -np.pi
PHI_OUTFLOW = np.pi


@dataclass(frozen=True)
class ValveBridge:
    """A valve bridge of UVC (`valve_bridge`). Masks are bool per local dof of the P1 space of the
    mesh (owned and ghost, the same on every rank that holds the vertex).

    - ``ventricle``: ``"lv"`` or ``"rv"``.
    - ``cells``: per local cell (owned and ghost), True in the bridge (the cut and the outflow
      collar).
    - ``vertices``: the vertices of the bridge cells (``UVC.bridge`` = 1 LV, 2 RV).
    - ``ring``: the bridge's boundary inside the mesh (vertices of bridge cells also on a cell
      outside the bridge); ``ring_septal``, ``ring_free_wall``: its parts on the two cut faces
      (z = 1.25 and 1.0); the rest of the ring borders the outflow collar (z free there).
    - ``inflow_rim``, ``outflow_rim``: the bridge's vertices on the MV / TV and on the AV / PV.
    - ``z``, ``phi``: the bridge solutions on ``vertices`` (NaN elsewhere).
    - ``info``: counts (JSON-able): ``cut_cells``, ``cut_vertices`` (the cut alone), ``cells``,
      ``vertices``, ``ring``, ``ring_septal``, ``ring_free_wall``, ``ring_collar``, ``inflow_rim``,
      ``outflow_rim``, ``outflow_rim_total`` (all outflow vertices), ``rim_shared`` (vertices
      on both valves, in neither φ set), those of `septal_ring` (``parts``, ``islands``, ``joined``,
      ``septal_distance``, ``free_wall_distance``), ``z_clipped``, ``phi_clipped`` (the
      largest change by the clipping to [1, 1.25] and [-π, π]), and ``start_fallbacks`` (the
      records of the cut's paths that took the fallback start search, `bridges.Bridge.fallbacks`;
      empty when the authors' search worked).
    """

    ventricle: str
    cells: np.ndarray
    vertices: np.ndarray
    ring: np.ndarray
    ring_septal: np.ndarray
    ring_free_wall: np.ndarray
    inflow_rim: np.ndarray
    outflow_rim: np.ndarray
    z: np.ndarray
    phi: np.ndarray
    info: dict[str, Any]


def _mask(V: dolfinx.fem.FunctionSpace, dofs: np.ndarray) -> np.ndarray:
    out = np.zeros(num_dofs(V), dtype=bool)
    out[np.asarray(dofs, dtype=np.int64)] = True
    return out


def septal_ring(
    V: dolfinx.fem.FunctionSpace,
    ring: np.ndarray,
    cells: np.ndarray,
    septal_surface: np.ndarray,
    final_ring: np.ndarray | None = None,
    ventricle: str = "lv",
) -> tuple[np.ndarray, dict[str, Any]]:
    """The septal part of the ``ring`` (module docstring, step 3) and what decided it.

    The parts are those of ``ring`` (the cut surface of the bridge ``cells``); the septal mask is
    returned on ``final_ring`` (default ``ring``): a vertex of it that is not in one of the two
    largest parts of ``ring`` (an island, or a vertex of the ring of the outflow collar) joins the
    part of its nearest vertex of those two. ``ventricle`` (``"lv"``, ``"rv"``) names the bridge in
    the error.

    ``ring``, ``septal_surface``: bool per local dof (the same on every rank that holds the dof;
    a rank may miss a vertex of ``septal_surface`` that another rank has); ``cells``: bool per local
    cell, the bridge. Returns the septal mask (bool per local dof) and an info dict: ``parts``
    (the number of connected parts of the ring), ``islands`` (vertices outside the two largest),
    ``joined`` (vertices of ``final_ring`` labelled by their nearest vertex: islands and collar)
    and ``septal_distance`` / ``free_wall_distance`` (the mean distances of the two cut faces to
    the septal surface). Collective; the same on every partition.

    Raises
    ------
    BridgePathError
        On every rank, when the ring has fewer than two parts or the septal surface is empty.
    """
    from ..cobivecox import flag_components

    comm = V.mesh.comm
    n = V.dofmap.index_map.size_local
    x = dof_coordinates(V)
    comp = flag_components(V, np.asarray(ring, dtype=bool), np.asarray(cells, dtype=bool))
    parts = int(comm.allreduce(int(comp.max(initial=-1)), op=MPI.MAX)) + 1
    s_pts = gather(comm, x[np.asarray(septal_surface, dtype=bool)].reshape(-1, 3))
    if parts < 2:
        raise BridgePathError(
            f"the {ventricle.upper()} bridge's cut surface has {parts} part(s), not two"
        )
    if len(s_pts) == 0:
        raise BridgePathError("no septal surface to tell the septal from the free-wall ring")
    tree = cKDTree(s_pts)
    means = []
    for c in (0, 1):
        own = np.flatnonzero(comp[:n] == c)
        d = tree.query(x[own])[0] if own.size else np.empty(0)
        total = float(exact_sum(comm, d))
        means.append(total / comm.allreduce(int(own.size)))
    sept_c = 0 if means[0] < means[1] else 1
    canon = canonical_ids(V)
    main = np.flatnonzero((comp[:n] == 0) | (comp[:n] == 1))
    c_all = gather(comm, canon[main])
    p_all = gather(comm, x[main]).reshape(-1, 3)
    k_all = gather(comm, comp[main])
    o = np.argsort(c_all)
    p_all, k_all = p_all[o], k_all[o]
    final = np.asarray(ring if final_ring is None else final_ring, dtype=bool)[:n]
    label = comp[:n].astype(np.int64)
    rest = np.flatnonzero(final & ~((comp[:n] == 0) | (comp[:n] == 1)))
    if rest.size:
        label[rest] = k_all[nearest(p_all, x[rest])]
    owned = np.where(final, (label == sept_c).astype(float), 0.0)
    septal = owned_to_ghosts(V, np.concatenate([owned, np.zeros(num_dofs(V) - n)])) > 0.5
    info = {
        "parts": parts,
        "islands": int(comm.allreduce(int(np.count_nonzero((comp[:n] >= 2) & final)))),
        "joined": int(comm.allreduce(int(rest.size))),
        "septal_distance": means[sept_c],
        "free_wall_distance": means[1 - sept_c],
    }
    return septal, info


def _from_submesh(sub, V: dolfinx.fem.FunctionSpace, values: np.ndarray) -> np.ndarray:
    """Values of a submesh P1 function on the parent's local dofs (owned and ghost), NaN where the
    vertex is not on the submesh (matched by canonical id over all ranks; collective)."""
    comm = V.mesh.comm
    canon = canonical_ids(V)
    ns = sub.V.dofmap.index_map.size_local
    c = gather(comm, canon[sub.parent_dofs[:ns]])
    v = gather(comm, np.asarray(values, dtype=float)[:ns])
    o = np.argsort(c)
    c, v = c[o], v[o]
    n = V.dofmap.index_map.size_local
    out = np.full(num_dofs(V), np.nan)
    if c.size:
        pos = np.minimum(np.searchsorted(c, canon[:n]), c.size - 1)
        found = c[pos] == canon[:n]
        out[:n][found] = v[pos[found]]
    return owned_to_ghosts(V, out)


def _count(V: dolfinx.fem.FunctionSpace, mask: np.ndarray) -> int:
    n = V.dofmap.index_map.size_local
    return int(V.mesh.comm.allreduce(int(np.count_nonzero(mask[:n]))))


def valve_bridge(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    ventricle: str,
    long_axis: np.ndarray,
    septal_surface: np.ndarray,
    *,
    tv: np.ndarray | None = None,
    septal_volume: np.ndarray | None = None,
    outer: Sequence[int] | None = None,
    petsc_options: dict | None = None,
) -> ValveBridge:
    """The valve bridge of ``ventricle`` (``"lv"``: MV-AV, ``"rv"``: TV-PV) on the P1 space ``V``
    (see the module docstring). Collective.

    ``long_axis``, ``tv``, ``septal_volume`` (as ``septal``) and ``outer``: the inputs of the cut,
    `bridges.split_bridge` (which sees the facet tags as `inputs.cobiveco_tags`).
    ``septal_surface``: bool per local dof, the surface that tells the septal from the free-wall
    ring (`septal_ring`).

    Raises
    ------
    BridgePathError
        On every rank, when the cut finds no start vertex or no path or does not cut the mesh, the
        bridge has no vertex on its inflow or outflow valve, a connected part of it has no ring
        vertex or no valve vertex, or its cut surface is not in two or more parts (`septal_ring`).
    ValueError
        For an unknown ``ventricle`` or a missing valve of it (`bridges.split_bridge`).
    """
    br = split_bridge(
        V,
        cobiveco_tags(V.mesh, ffun, b),  # the RV septum is RV endocardium for Cobiveco
        b,
        ventricle,
        long_axis,
        tv=tv,
        septal=septal_volume,
        outer=outer,
    )
    inflow_key, outflow_key = VENTRICLE_VALVES[ventricle]
    name = ventricle.upper()
    mesh = V.mesh
    comm = mesh.comm
    n_cells = _owned_cells(mesh)
    cut_ring = _mask(V, br.boundary_dofs["interface"])
    out_all = _facet_mask(V, _owned_facets(mesh, ffun, [getattr(b, outflow_key)]))
    # the outflow collar: every cell with an AV / PV rim vertex joins the bridge (module
    # docstring, step 1)
    cells = br.cells | np.any(out_all[V.dofmap.list], axis=1)
    vertices = _cell_vertices(V, cells)
    ring = vertices & _cell_vertices(V, ~cells)
    inflow = _facet_mask(V, _owned_facets(mesh, ffun, [getattr(b, inflow_key)])) & vertices
    outflow = out_all & vertices
    shared = inflow & outflow

    def n_owned_cells(c: np.ndarray) -> int:
        return int(comm.allreduce(int(np.count_nonzero(c[:n_cells]))))

    info: dict[str, Any] = {
        "cut_cells": n_owned_cells(br.cells),
        "cut_vertices": _len_global(V, br.boundary_dofs["cells"]),
        "cells": n_owned_cells(cells),
        "vertices": _count(V, vertices),
        "ring": _count(V, ring),
        "inflow_rim": _count(V, inflow),
        "outflow_rim": _count(V, outflow),
        "outflow_rim_total": _count(V, out_all),
        "rim_shared": _count(V, shared),
        # the paths of the cut whose ends came from the fallback start search (empty: none)
        "start_fallbacks": [dict(r) for r in br.fallbacks],
    }
    for key, what in (("inflow_rim", inflow_key), ("outflow_rim", outflow_key)):
        if info[key] == 0:  # reduced counts: every rank raises together
            raise BridgePathError(f"the {name} bridge has no vertex on the {what.upper()}")
    _check_components(V, vertices, cells, ring, inflow | outflow, ventricle)
    # the collar's part of the ring is free in the bridge's z (it borders neither the septum nor
    # the free wall alone, and labelling it would put a step of 0.25 inside the one-cell collar)
    faces = ring & cut_ring
    collar = ring & ~cut_ring
    sept, ring_info = septal_ring(V, cut_ring, br.cells, septal_surface, faces, ventricle)
    fw = faces & ~sept
    info.update(
        ring_septal=_count(V, sept),
        ring_free_wall=_count(V, fw),
        ring_collar=_count(V, collar),
        **ring_info,
    )

    sub = submesh(mesh, np.flatnonzero(cells).astype(np.int32))
    pd = sub.parent_dofs
    z_sub = _laplace(
        sub.V,
        [(np.flatnonzero(fw[pd]), RING_FREE_WALL), (np.flatnonzero(sept[pd]), RING_SEPTUM)],
        petsc_options,
        name=f"z_{ventricle}_bridge",
    )
    phi_sub = _laplace(
        sub.V,
        [
            (np.flatnonzero((inflow & ~shared)[pd]), PHI_INFLOW),
            (np.flatnonzero((outflow & ~shared)[pd]), PHI_OUTFLOW),
        ],
        petsc_options,
        name=f"phi_{ventricle}_bridge",
    )
    # the discrete maximum principle fails on obtuse tetrahedra (as for ρ: undershoots of up to
    # 5e-5 measured on the UKB mean shape at 3 mm): clip to the boundary values' range, recorded
    z_raw = _from_submesh(sub, V, z_sub.x.array)
    phi_raw = _from_submesh(sub, V, phi_sub.x.array)
    z_v = np.clip(z_raw, RING_FREE_WALL, RING_SEPTUM)
    phi_v = np.clip(phi_raw, PHI_INFLOW, PHI_OUTFLOW)
    n = V.dofmap.index_map.size_local
    for key, raw, clipped in (("z_clipped", z_raw, z_v), ("phi_clipped", phi_raw, phi_v)):
        d = np.abs(raw - clipped)[:n]
        d = d[np.isfinite(d)]
        info[key] = float(mesh.comm.allreduce(float(d.max(initial=0.0)), op=MPI.MAX))
    return ValveBridge(
        ventricle=ventricle,
        cells=cells,
        vertices=vertices,
        ring=ring,
        ring_septal=sept,
        ring_free_wall=fw,
        inflow_rim=inflow,
        outflow_rim=outflow,
        z=z_v,
        phi=phi_v,
        info=info,
    )


def lv_bridge(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    long_axis: np.ndarray,
    septal_surface: np.ndarray,
    **kwargs: Any,
) -> ValveBridge:
    """The LV bridge (MV-AV): `valve_bridge` with ``ventricle="lv"``. Collective."""
    return valve_bridge(V, ffun, b, "lv", long_axis, septal_surface, **kwargs)


def rv_bridge(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    long_axis: np.ndarray,
    septal_surface: np.ndarray,
    **kwargs: Any,
) -> ValveBridge:
    """The RV bridge (TV-PV): `valve_bridge` with ``ventricle="rv"``. Collective."""
    return valve_bridge(V, ffun, b, "rv", long_axis, septal_surface, **kwargs)


def _owned_cells(mesh: dolfinx.mesh.Mesh) -> int:
    return mesh.topology.index_map(mesh.topology.dim).size_local


def _len_global(V: dolfinx.fem.FunctionSpace, dofs: np.ndarray) -> int:
    """The number of owned dofs among ``dofs`` over all ranks."""
    n = V.dofmap.index_map.size_local
    return int(V.mesh.comm.allreduce(int(np.count_nonzero(np.asarray(dofs) < n))))


def _cell_vertices(V: dolfinx.fem.FunctionSpace, cells: np.ndarray) -> np.ndarray:
    """Bool per local dof: a vertex of one of ``cells`` (bool per local cell, agreeing between
    owner and ghosts) on any rank."""
    flags = np.zeros(num_dofs(V), dtype=bool)
    flags[V.dofmap.list[np.asarray(cells, dtype=bool)]] = True
    return or_reduce(V, flags)


def _check_components(
    V: dolfinx.fem.FunctionSpace,
    vertices: np.ndarray,
    cells: np.ndarray,
    ring: np.ndarray,
    rims: np.ndarray,
    ventricle: str = "lv",
) -> None:
    """Every connected part of the bridge (vertices linked through bridge cells) needs a ring
    vertex (z has no boundary value otherwise) and a valve rim vertex (nor has φ); raises
    `BridgePathError` on every rank otherwise."""
    from ..cobivecox import flag_components

    comm = V.mesh.comm
    comp = flag_components(V, vertices, cells)
    k = int(comm.allreduce(int(comp.max(initial=-1)), op=MPI.MAX)) + 1
    has = np.zeros((2, k), dtype=np.int64)
    for row, mask in enumerate((ring, rims)):
        np.maximum.at(has[row], comp[mask & (comp >= 0)], 1)
    total = np.empty_like(has)
    comm.Allreduce(has, total, op=MPI.MAX)  # elementwise (the pickled allreduce is not)
    has = total
    valves = " or ".join(v.upper() for v in VENTRICLE_VALVES[ventricle])
    for row, what in ((0, "cut surface"), (1, valves)):
        bad = np.flatnonzero(has[row] == 0)
        if bad.size:
            raise BridgePathError(
                f"{bad.size} of the {k} connected parts of the {ventricle.upper()} bridge have no "
                f"vertex on the {what}"
            )


@dataclass(frozen=True)
class CutInputs:
    """The inputs of the CobivecoX cut on a biventricular mesh (`biv_cut_inputs`): the long axis,
    Cobiveco's transventricular field per local dof (``tv``) and the septal volume (ridge
    Laplace > 0.5, bool per local dof)."""

    long_axis: np.ndarray
    tv: np.ndarray
    septal_volume: np.ndarray


def biv_cut_inputs(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    petsc_options: dict | None = None,
) -> CutInputs:
    """The inputs of the CobivecoX cut (`bridges.split_bridges`): Cobiveco's transventricular
    field (`transventricular.transventricular`), its heart axes (`axes.heart_axes`, CobivecoX
    variant) and the septal volume of its ridge Laplace (> 0.5), on `inputs.cobiveco_tags` (an
    RV_SEPTUM marker counts as RV endocardium). Computed once for both bridges. Collective."""
    from ..axes import heart_axes
    from ..transmural import ridge_laplace
    from ..transventricular import transventricular

    tags = cobiveco_tags(V.mesh, ffun, b)  # the RV septum is RV endocardium for Cobiveco
    cob = transventricular(V, tags, b, petsc_options)
    axes = heart_axes(V, tags, b, cob, "cobivecox")
    ridge = ridge_laplace(V, tags, b, cob, "cobivecox", petsc_options)
    return CutInputs(
        long_axis=axes.long_axis, tv=cob.tv.x.array.copy(), septal_volume=ridge.x.array > 0.5
    )


def biv_septal_surface(
    V: dolfinx.fem.FunctionSpace, split: Split, septum_facets: np.ndarray, ventricle: str
) -> np.ndarray:
    """The septal surface that splits a BiV bridge's ring (bool per local dof): the vertices of
    the RV septum facets (``septum_facets``, `septum.rv_septum`) and of this ventricle's side of
    the LV/RV interface (the boundary of its submesh inside the mesh, ``split.interface_lv`` or
    ``interface_rv``). Both lie on the septum; the RV septum is the RV's own septal wall, the
    interface the septal surface of the split."""
    septal = _facet_mask(V, np.asarray(septum_facets, dtype=np.int32))
    sub, iface = (
        (split.lv, split.interface_lv) if ventricle == "lv" else (split.rv, split.interface_rv)
    )
    interface = np.zeros(num_dofs(V), dtype=bool)
    interface[sub.parent_dofs[iface]] = True
    return or_reduce(V, septal | interface)


def biv_bridge(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    split: Split,
    septum_facets: np.ndarray,
    ventricle: str,
    petsc_options: dict | None = None,
    *,
    cut_inputs: CutInputs | None = None,
) -> ValveBridge:
    """`valve_bridge` of a biventricular mesh with the four valves, as `compute` uses it.
    Collective.

    The cut gets the inputs of the CobivecoX cut (``cut_inputs``, default `biv_cut_inputs`), so
    each bridge is the one CobivecoX cuts. The ring is split by `biv_septal_surface` (module
    docstring, step 3).
    """
    if cut_inputs is None:
        cut_inputs = biv_cut_inputs(V, ffun, b, petsc_options)
    return valve_bridge(
        V,
        ffun,
        b,
        ventricle,
        cut_inputs.long_axis,
        biv_septal_surface(V, split, septum_facets, ventricle),
        tv=cut_inputs.tv,
        septal_volume=cut_inputs.septal_volume,
        petsc_options=petsc_options,
    )


def biv_lv_bridge(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    split: Split,
    septum_facets: np.ndarray,
    petsc_options: dict | None = None,
) -> ValveBridge:
    """`biv_bridge` of the LV (MV-AV). Collective."""
    return biv_bridge(V, ffun, b, split, septum_facets, "lv", petsc_options)


def biv_rv_bridge(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    split: Split,
    septum_facets: np.ndarray,
    petsc_options: dict | None = None,
) -> ValveBridge:
    """`biv_bridge` of the RV (TV-PV). Collective."""
    return biv_bridge(V, ffun, b, split, septum_facets, "rv", petsc_options)


def canonical_surface_getter(V: dolfinx.fem.FunctionSpace, ffun: dolfinx.mesh.MeshTags):
    """A function ``surface(tags) -> (points, triangles)`` of the facets with any of ``tags``,
    gathered in canonical order (`parallel.canonical_ids`): ``points`` (n, 3) the exact
    coordinates of the surface vertices sorted by canonical id, ``triangles`` (m, 3) indexing
    them (rows sorted, then sorted by row), the same on every rank. Collective (here and at every
    call)."""
    from ..surfaces import boundary_surface

    canon = canonical_ids(V)
    n = V.dofmap.index_map.size_local
    x = np.empty((V.dofmap.index_map.size_global, 3))
    x[gather(V.mesh.comm, canon[:n])] = gather(V.mesh.comm, dof_coordinates(V)[:n]).reshape(-1, 3)
    g2c = np.empty(V.dofmap.index_map.size_global, dtype=np.int64)
    g2c[gather(V.mesh.comm, V.dofmap.index_map.local_to_global(np.arange(n, dtype=np.int32)))] = (
        gather(V.mesh.comm, canon[:n])
    )

    def surface(tags: list[int]) -> tuple[np.ndarray, np.ndarray]:
        surf = boundary_surface(V, ffun, tags)
        c = g2c[surf.dofs_global]
        order = np.argsort(c)
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        tri = np.sort(rank[surf.triangles], axis=1)
        return x[c[order]], tri[np.lexsort(tri.T[::-1])]

    return surface


def orientation_tags(b: Any) -> list[int]:
    """The facet tags whose vertices orient the long axis: MV and AV, else BASE (a flat base).

    Raises
    ------
    ValueError
        If the boundaries have none of them.
    """
    tags = [t for t in (b.mv, b.av) if t is not None]
    if not tags and b.base is not None:
        tags = [b.base]
    if not tags:
        raise ValueError("the boundaries have neither MV/AV nor BASE facets to orient the axis")
    return tags


def lv_long_axis(
    V: dolfinx.fem.FunctionSpace, ffun: dolfinx.mesh.MeshTags, b: Boundaries
) -> np.ndarray:
    """A long axis for the cut on a mesh without the Cobiveco heart axes (an LV-only mesh): the
    direction most orthogonal to the LV endocardial normals (`axes.compute_long_axis`, as
    Cobiveco's ``longAx``), oriented from the centre of the MV and AV vertices (of the BASE
    vertices on a flat base, without MV and AV) towards the LV
    endocardium's centre of area (base to apex). The surfaces are gathered in canonical order, so
    the axis is the same on every partition. Collective."""
    from ..axes import center_of_area, compute_long_axis

    surface = canonical_surface_getter(V, ffun)
    endo_pts, endo_tri = surface([b.lv_endo])
    # a flat base (no MV/AV; an LV-only mesh) orients from the BASE facets' vertices
    valve_pts, _ = surface(orientation_tags(b))
    direction = center_of_area(endo_pts, endo_tri) - valve_pts.mean(axis=0)
    return compute_long_axis(endo_pts, endo_tri, direction)


def bridge_rho(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    br: ValveBridge,
    rho: np.ndarray,
    petsc_options: dict | None = None,
    outer: Sequence[int] | None = None,
    info: dict | None = None,
) -> np.ndarray:
    """ρ in the bridge: a Laplace solution on the bridge cells with 0 on the ventricle's
    endocardium (the LV endocardium; for the RV bridge RV_ENDO and RV_SEPTUM), 1 on
    the bridge's outer surface (EPI, and BASE where the mesh tags the bridge's outer wall so, as
    the CobivecoX patients do) and the ventricle's ρ (``rho``, per local dof of
    ``V``) on the ring; the valve rims are free. The ring values make ρ continuous at the ring,
    and the ventricle's ρ does not change: an extra ρ = 1 on BASE in the ventricle's own solve
    moved ρ next to the bridge by up to 0.85 (548 vertices > 0.1 on CHD3667101), since the
    ventricle's BASE is free there. Clipped to [0, 1] (the discrete maximum principle). Returns
    values per local dof of ``V`` (NaN off the bridge). ``outer``: the tags of the bridge's outer
    surface (default EPI and BASE, those present). ``info`` (if given) gets
    ``"bridge_rho_clipped"``: the largest change the clip made on any bridge so far (over all
    ranks), as ``rho_clipped`` for the ventricle. Collective."""
    mesh = V.mesh
    tags = [t for t in (b.epi, b.base) if t is not None] if outer is None else list(outer)
    outer_dofs = _facet_mask(V, _owned_facets(mesh, ffun, tags))
    valves = _facet_mask(V, _owned_facets(mesh, ffun, list(b.valves.values())))
    if br.ventricle == "lv":
        endo_tags = [b.lv_endo]
    else:  # the whole RV endocardium (free wall and septum)
        endo_tags = [t for t in (b.rv_endo, getattr(b, "rv_septum", None)) if t is not None]
    endo = _facet_mask(V, _owned_facets(mesh, ffun, endo_tags))
    ring = br.ring
    zero = endo & ~ring
    one = outer_dofs & ~valves & ~endo & ~ring
    sub = submesh(mesh, np.flatnonzero(br.cells).astype(np.int32))
    pd = sub.parent_dofs
    g = dolfinx.fem.Function(sub.V)
    g.x.array[:] = np.asarray(rho, dtype=float)[pd]
    u, v = ufl.TrialFunction(sub.V), ufl.TestFunction(sub.V)
    bcs = [
        dolfinx.fem.dirichletbc(g, np.flatnonzero(ring[pd]).astype(np.int32)),
        dolfinx.fem.dirichletbc(0.0, np.flatnonzero(zero[pd]).astype(np.int32), sub.V),
        dolfinx.fem.dirichletbc(1.0, np.flatnonzero(one[pd]).astype(np.int32), sub.V),
    ]
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = dolfinx.fem.Constant(sub.mesh, 0.0) * v * ufl.dx
    w = _solve(a, L, sub.V, bcs, petsc_options, f"rho_{br.ventricle}_bridge")
    raw = _from_submesh(sub, V, w.x.array)
    out = np.clip(raw, 0.0, 1.0)
    if info is not None:
        on = np.isfinite(raw)
        change = float(np.max(np.abs(raw[on] - out[on]), initial=0.0))
        change = float(mesh.comm.allreduce(change, op=MPI.MAX))
        info["bridge_rho_clipped"] = max(info.get("bridge_rho_clipped", 0.0), change)
    return out
