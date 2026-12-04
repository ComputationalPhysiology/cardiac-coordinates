# Ported from Cobiveco's @uvc (https://github.com/KIT-IBT/Cobiveco), computeTransmural.m.
# Copyright (c) 2021 Steffen Schuler, KIT (Cobiveco @uvc, Apache 2.0); changed: ported to
# Python/dolfinx, MPI-parallel and rank-independent.
"""ρ, the transmural coordinate (Bayer 2018 §2.3).

As ``@uvc`` (``computeTransmural.m``): a Laplace solution on each submesh of `split.split`.

- LV: 0 on the LV endocardium, 1 on every other surface vertex of the LV submesh that is not on the
  base: the epicardium, the RV septum and the cut interface to the RV (``@uvc``: every LV surface
  vertex of class other than 1 (base) and 3 (LV endo) is 1).
- RV: 0 on the RV free wall (class 4) and 1 on the epicardium (class 2); the base, the septum
  and the cut interface are free (natural boundary).

Mapping of ``@uvc``'s surface classes: they are the facet tags as in `split._dirichlet_dofs` (the
lowest class wins at a rim vertex: base and valves 1 < epicardium 2 < LV endo 3 < RV free wall 4
< RV septum 6), and the surface of a submesh is its boundary (exterior facets of the submesh). A
boundary vertex of the LV submesh with no class (the interface, which ``@uvc`` also treats as 1)
is 1, unless it is also on the LV endocardium (class 3 wins over an unclassified vertex) or the
base. ρ on the whole mesh is `split.fill` of the two solutions (the nearest vertex of a side's
submesh for a vertex outside it).
"""

from __future__ import annotations

from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np

from ..parallel import Submesh, or_reduce
from ..solvers import laplace as _laplace
from .inputs import LVBoundaries, UVCBoundaries
from .split import Split, _dirichlet_dofs, _facet_mask, _owned_facets, fill

__all__ = ["rho", "rho_lv"]


def _boundary_dofs(sub: Submesh) -> np.ndarray:
    """Bool per local dof of ``sub.V`` (owned and ghost): on the boundary of the submesh."""
    mesh = sub.mesh
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    flags = np.zeros(sub.V.dofmap.index_map.size_local + sub.V.dofmap.index_map.num_ghosts, bool)
    flags[dolfinx.fem.locate_dofs_topological(sub.V, tdim - 1, facets)] = True
    return or_reduce(sub.V, flags)


def rho(
    split: Split,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    septum_facets: np.ndarray,
    petsc_options: dict | None = None,
) -> dolfinx.fem.Function:
    """ρ as a P1 function on the whole mesh (owned and ghost values), see the module docstring.
    Collective."""
    V = split.nu.function_space
    mesh = V.mesh
    base_tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
    base = _facet_mask(V, _owned_facets(mesh, ffun, base_tags))
    epi = _facet_mask(V, _owned_facets(mesh, ffun, [b.epi]))
    lv_d, _, fw_d = _dirichlet_dofs(V, ffun, b, septum_facets)  # lowest class wins, disjoint
    n = base.size
    endo = np.zeros(n, bool)
    endo[lv_d] = True
    fw = np.zeros(n, bool)
    fw[fw_d] = True

    # LV: 0 on the endocardium, 1 on the rest of the surface but the base
    lv = split.lv
    zero = endo[lv.parent_dofs]
    one = _boundary_dofs(lv) & ~base[lv.parent_dofs] & ~zero
    u_lv = _laplace(
        lv.V,
        [(np.flatnonzero(zero), 0.0), (np.flatnonzero(one), 1.0)],
        petsc_options,
        name="rho_lv",
    )
    # RV: 0 on the free wall, 1 on the epicardium (epi wins at a rim vertex, base is free)
    rv = split.rv
    one = epi[rv.parent_dofs] & ~base[rv.parent_dofs]
    zero = fw[rv.parent_dofs] & ~one
    u_rv = _laplace(
        rv.V,
        [(np.flatnonzero(zero), 0.0), (np.flatnonzero(one), 1.0)],
        petsc_options,
        name="rho_rv",
    )
    out = dolfinx.fem.Function(V, name="rho")
    out.x.array[:] = fill(split, u_lv.x.array, u_rv.x.array)
    return out


def rho_lv(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: LVBoundaries,
    petsc_options: dict | None = None,
    info: dict[str, Any] | None = None,
) -> dolfinx.fem.Function:
    """ρ of an LV-only mesh as a P1 function (owned and ghost values): a Laplace solution on the
    whole mesh, 0 on the LV endocardium, 1 on the epicardium and on the surfaces that faced the
    RV (``b.rv_facing``), free (natural boundary) on the base and the valves. Clipped to [0, 1]
    (the discrete maximum principle; on obtuse tetrahedra it can fail slightly).

    At a rim vertex the lowest class wins as in `split._dirichlet_dofs` (base and valves 1 <
    epicardium 2 < LV endocardium 3 < RV-facing surfaces 6): a vertex on the base is free, on the
    epicardium and the endocardium it is 1, on the endocardium and an RV-facing surface it is 0.

    ``info`` (if given) gets ``"rho_clipped"``: the largest change the clip made (the maximum over
    all ranks; 0 when the solution is in [0, 1]), as `compute` records it for BiV ρ. Collective.
    """
    mesh = V.mesh
    base_tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
    base = _facet_mask(V, _owned_facets(mesh, ffun, base_tags))
    epi = _facet_mask(V, _owned_facets(mesh, ffun, [b.epi])) & ~base
    endo = _facet_mask(V, _owned_facets(mesh, ffun, [b.lv_endo])) & ~(base | epi)
    facing = _facet_mask(V, _owned_facets(mesh, ffun, b.rv_facing)) & ~(base | endo)
    one = epi | facing
    u = _laplace(
        V,
        [(np.flatnonzero(endo), 0.0), (np.flatnonzero(one), 1.0)],
        petsc_options,
        name="rho_lv",
    )
    out = dolfinx.fem.Function(V, name="rho")
    out.x.array[:] = np.clip(u.x.array, 0.0, 1.0)
    if info is not None:
        change = float(np.max(np.abs(u.x.array - out.x.array), initial=0.0))
        info["rho_clipped"] = float(mesh.comm.allreduce(change, op=MPI.MAX))
    return out
