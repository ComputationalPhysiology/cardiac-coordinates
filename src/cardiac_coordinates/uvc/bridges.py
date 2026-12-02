"""The LV valve bridge of UVC (Bayer 2018 §2.9.2, Fig. 9).

On a mesh with valve openings the wall between the mitral and the aortic valve (the mitral-aortic
continuity with the outflow tract) is a *bridge*. Bayer et al. place a ring by hand around the base
of each bridge, solve z in the bridge with 1.0 on the part of the ring touching the free wall and
1.25 on the part touching the septum, and φ with -π on the mitral and +π on the aortic side; the
bridge values replace the ventricle's, so z > 1 only in the bridges. No implementation of this is
public (``@uvc`` has no bridges), so the rules below are ours (docs/differences.md):

1. **The bridge** is the CobivecoX LV cut (`bridges.split_bridge`, MV and AV only, the same cut as
   `bridges.split_bridges` makes on the same inputs): the cells with a cut-off vertex. Its
   vertices are the vertices of these cells (``UVC.bridge`` = 1 there).
2. **The ring** is the cut surface: the vertices of bridge cells that are also on a cell outside the
   bridge (``Bridge.boundary_dofs["interface"]``). It separates the bridge from the ventricle.
3. **Septal and free-wall ring.** The ring falls into connected parts (vertices linked through
   bridge cells, `cobivecox.flag_components`): the two cut faces, one where each path of the cut
   ran, and sometimes small islands. Of the two largest parts, the one with the smaller mean
   distance (Euclidean, exact sums) of its vertices to the septal surface is the septal ring, the
   other the free-wall ring; a vertex of a smaller part joins the part of its nearest vertex of the
   two (ties to the lowest canonical id). Septal surface: BiV (`biv_lv_bridge`), the vertices of
   the RV septum facets and of the LV side of the LV/RV interface (the boundary of the LV submesh
   inside the mesh, `split.Split.interface_lv`); LV-only, the vertices of the facets facing the RV
   (RV_SEPTUM, SEPTAL_BRIDGE). A rule per vertex (septal when nearer to the septal surface than to
   the LV epicardium) labels no ring vertex septal on the UKB mean shape: the cut faces reach the
   epicardium all along (docs/differences.md). Every step works on gathered data with the exact
   input coordinates, so every partition gives the same split.
4. **z in the bridge**: a Laplace solution on the bridge cells with 1.0 on the free-wall ring and
   1.25 on the septal ring (`RING_FREE_WALL`, `RING_SEPTUM`); the valve rims are free. It is
   clipped to [1, 1.25]: on obtuse tetrahedra the discrete maximum principle fails (as for ρ),
   and the largest excursion is recorded (``info["z_clipped"]``, ``"phi_clipped"`` for φ).
5. **φ in the bridge**: a Laplace solution on the bridge cells with -π on the bridge's vertices on
   the MV and +π on those on the AV (`PHI_INFLOW`, `PHI_OUTFLOW`); a vertex on both valves is in
   neither set; the ring is free; clipped to [-π, π].

The ventricle's side (in `compute`): z with the base = the ring, the MV rim and the RV valves (TV,
PV, until the RV bridge), so the AV belongs to the bridge; ρ and φ as without the bridge, on the
same LV submesh (the bridge cells stay in it, so ρ is the LV ρ continued into the bridge); ν = -1
on the bridge. A cut that fails (`bridges.BridgePathError`, also for a bridge without a vertex on
the MV or on the AV, or with fewer than two cut faces) is a fallback in `compute`: one warning,
the valve facets as the base for that bridge.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np
from scipy.spatial import cKDTree

from ..bridges import BridgePathError, split_bridge
from ..markers import Boundaries
from ..parallel import (
    canonical_ids,
    dof_coordinates,
    exact_sum,
    gather,
    nearest,
    num_dofs,
    owned_to_ghosts,
    submesh,
)
from ..solvers import laplace as _laplace
from .split import Split, _facet_mask, _owned_facets

__all__ = [
    "PHI_INFLOW",
    "PHI_OUTFLOW",
    "RING_FREE_WALL",
    "RING_SEPTUM",
    "ValveBridge",
    "biv_lv_bridge",
    "lv_bridge",
    "lv_long_axis",
    "septal_ring",
]

#: z on the ring touching the free wall and on the ring touching the septum (Bayer 2018 §2.9.2)
RING_FREE_WALL = 1.0
RING_SEPTUM = 1.25
#: φ on the inflow (mitral) and outflow (aortic) side of the bridge (Bayer 2018 §2.9.2)
PHI_INFLOW = -np.pi
PHI_OUTFLOW = np.pi


@dataclass(frozen=True)
class ValveBridge:
    """A valve bridge of UVC (`lv_bridge`). Masks are bool per local dof of the P1 space of the
    mesh (owned and ghost, the same on every rank that holds the vertex).

    - ``ventricle``: ``"lv"``.
    - ``cells``: per local cell (owned and ghost), True in the bridge.
    - ``vertices``: the vertices of the bridge cells (``UVC.bridge`` = 1).
    - ``ring``: the cut surface (vertices of bridge cells also on a cell outside the bridge);
      ``ring_septal``: its septal part (the rest is the free-wall part).
    - ``inflow_rim``, ``outflow_rim``: the bridge's vertices on the MV and on the AV.
    - ``z``, ``phi``: the bridge solutions on ``vertices`` (NaN elsewhere).
    - ``info``: counts (JSON-able): ``cells``, ``vertices``, ``ring``, ``ring_septal``,
      ``ring_free_wall``, ``inflow_rim``, ``outflow_rim``, ``rim_shared`` (vertices on both
      valves, in neither φ set), those of `septal_ring` (``parts``, ``islands``,
      ``septal_distance``, ``free_wall_distance``), and ``z_clipped``, ``phi_clipped`` (the
      largest change by the clipping to [1, 1.25] and [-π, π]).
    """

    ventricle: str
    cells: np.ndarray
    vertices: np.ndarray
    ring: np.ndarray
    ring_septal: np.ndarray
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
) -> tuple[np.ndarray, dict[str, Any]]:
    """The septal part of the ``ring`` (module docstring, step 3) and what decided it.

    ``ring``, ``septal_surface``: bool per local dof (the same on every rank that holds the dof;
    a rank may miss a vertex of ``septal_surface`` that another rank has); ``cells``: bool per local
    cell, the bridge. Returns the septal mask (bool per local dof) and an info dict: ``parts``
    (the number of connected parts of the ring), ``islands`` (vertices outside the two largest)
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
        raise BridgePathError(f"the LV bridge's cut surface has {parts} part(s), not two")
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
    label = comp[:n].astype(np.int64)
    rest = np.flatnonzero(comp[:n] >= 2)
    if rest.size:
        label[rest] = k_all[nearest(p_all, x[rest])]
    owned = np.where(comp[:n] >= 0, (label == sept_c).astype(float), 0.0)
    septal = owned_to_ghosts(V, np.concatenate([owned, np.zeros(num_dofs(V) - n)])) > 0.5
    info = {
        "parts": parts,
        "islands": int(comm.allreduce(int(rest.size))),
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


def lv_bridge(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    long_axis: np.ndarray,
    septal_surface: np.ndarray,
    *,
    tv: np.ndarray | None = None,
    septal_volume: np.ndarray | None = None,
    outer: Sequence[int] | None = None,
    petsc_options: dict | None = None,
) -> ValveBridge:
    """The LV bridge on the P1 space ``V`` (see the module docstring). Collective.

    ``long_axis``, ``tv``, ``septal_volume`` (as ``septal``) and ``outer``: the inputs of the cut,
    `bridges.split_bridge`. ``septal_surface``: bool per local dof, the surface that tells the
    septal from the free-wall ring (`septal_ring`).

    Raises
    ------
    BridgePathError
        On every rank, when the cut finds no start vertex or no path, the bridge has no vertex on
        the MV or on the AV, or its cut surface is not in two or more parts (`septal_ring`).
    """
    br = split_bridge(V, ffun, b, "lv", long_axis, tv=tv, septal=septal_volume, outer=outer)
    vertices = _mask(V, br.boundary_dofs["cells"])
    ring = _mask(V, br.boundary_dofs["interface"])
    mesh = V.mesh
    mv = _facet_mask(V, _owned_facets(mesh, ffun, [b.mv])) & vertices
    av = _facet_mask(V, _owned_facets(mesh, ffun, [b.av])) & vertices
    shared = mv & av
    info: dict[str, Any] = {
        "cells": int(mesh.comm.allreduce(int(np.count_nonzero(br.cells[: _owned_cells(mesh)])))),
        "vertices": _count(V, vertices),
        "ring": _count(V, ring),
        "inflow_rim": _count(V, mv),
        "outflow_rim": _count(V, av),
        "rim_shared": _count(V, shared),
    }
    for key, what in (("inflow_rim", "MV"), ("outflow_rim", "AV")):
        if info[key] == 0:  # reduced counts: every rank raises together
            raise BridgePathError(f"the LV bridge has no vertex on the {what}")
    sept, ring_info = septal_ring(V, ring, br.cells, septal_surface)
    info.update(ring_septal=_count(V, sept), ring_free_wall=_count(V, ring & ~sept), **ring_info)

    sub = submesh(mesh, np.flatnonzero(br.cells).astype(np.int32))
    pd = sub.parent_dofs
    fw = ring & ~sept
    z_sub = _laplace(
        sub.V,
        [(np.flatnonzero(fw[pd]), RING_FREE_WALL), (np.flatnonzero(sept[pd]), RING_SEPTUM)],
        petsc_options,
        name="z_lv_bridge",
    )
    phi_sub = _laplace(
        sub.V,
        [
            (np.flatnonzero((mv & ~shared)[pd]), PHI_INFLOW),
            (np.flatnonzero((av & ~shared)[pd]), PHI_OUTFLOW),
        ],
        petsc_options,
        name="phi_lv_bridge",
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
        ventricle="lv",
        cells=br.cells,
        vertices=vertices,
        ring=ring,
        ring_septal=sept,
        inflow_rim=mv,
        outflow_rim=av,
        z=z_v,
        phi=phi_v,
        info=info,
    )


def _owned_cells(mesh: dolfinx.mesh.Mesh) -> int:
    return mesh.topology.index_map(mesh.topology.dim).size_local


def biv_lv_bridge(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    split: Split,
    septum_facets: np.ndarray,
    petsc_options: dict | None = None,
) -> ValveBridge:
    """`lv_bridge` of a biventricular mesh with the four valves, as `compute` uses it. Collective.

    The cut gets the inputs of the CobivecoX cut (`bridges.split_bridges`): Cobiveco's
    transventricular field (`transventricular.transventricular`), its heart axes
    (`axes.heart_axes`, CobivecoX variant) and the septal volume of its ridge Laplace (> 0.5), so
    the LV bridge is the one CobivecoX cuts. The ring is split by the RV septum (``septum_facets``,
    `septum.rv_septum`) with the LV side of the LV/RV interface (``split``) (module docstring,
    step 3).
    """
    from ..axes import heart_axes
    from ..transmural import ridge_laplace
    from ..transventricular import transventricular

    cob = transventricular(V, ffun, b, petsc_options)
    axes = heart_axes(V, ffun, b, cob, "cobivecox")
    ridge = ridge_laplace(V, ffun, b, cob, "cobivecox", petsc_options)
    septal = _facet_mask(V, np.asarray(septum_facets, dtype=np.int32))
    interface = np.zeros(num_dofs(V), dtype=bool)
    interface[split.lv.parent_dofs[split.interface_lv]] = True
    septal |= interface
    return lv_bridge(
        V,
        ffun,
        b,
        axes.long_axis,
        septal,
        tv=cob.tv.x.array,
        septal_volume=ridge.x.array > 0.5,
        petsc_options=petsc_options,
    )


def lv_long_axis(
    V: dolfinx.fem.FunctionSpace, ffun: dolfinx.mesh.MeshTags, b: Boundaries
) -> np.ndarray:
    """A long axis for the cut on a mesh without the Cobiveco heart axes (an LV-only mesh): the
    direction most orthogonal to the LV endocardial normals (`axes.compute_long_axis`, as
    Cobiveco's ``longAx``), oriented from the centre of the MV and AV vertices towards the LV
    endocardium's centre of area (base to apex). The surfaces are gathered in canonical order, so
    the axis is the same on every partition. Collective."""
    from ..axes import center_of_area, compute_long_axis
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

    endo_pts, endo_tri = surface([b.lv_endo])
    valve_pts, _ = surface([t for t in (b.mv, b.av) if t is not None])
    direction = center_of_area(endo_pts, endo_tri) - valve_pts.mean(axis=0)
    return compute_long_axis(endo_pts, endo_tri, direction)
