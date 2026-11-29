# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), computeTransventricular.m,
# prepareMesh1.m and the septal-surface rule of computeTransmural.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
"""Transventricular coordinate and the septal (LV/RV interface) vertices.

Cobiveco remeshes along the 0.5 isosurface of the transventricular Laplace solution
(``prepareMesh1.m``, mmg) so that no cell straddles the two ventricles. Without remeshing, each
cell is assigned to the RV when the mean of the Laplace solution over its vertices is at least
0.5, and the septal surface is the staircase of vertices shared by an LV and an RV cell
(the rule of ``computeTransmural.m``: ``intersect`` of the vertices of both cell classes).
"""

from __future__ import annotations

from dataclasses import dataclass

import dolfinx
import numpy as np

from .markers import Boundaries
from .parallel import num_dofs, or_reduce
from .solvers import laplace

__all__ = ["Septum", "transventricular"]


@dataclass(frozen=True)
class Septum:
    """Transventricular result.

    - ``laplace``: Laplace solution, 0 on LV_ENDO and 1 on RV_ENDO (P1).
    - ``tv``: ``round(laplace)`` (P1, exactly 0.0 or 1.0).
    - ``rv_cells``: per local cell (owned and ghost), True when the cell mean of ``laplace``
      is at least 0.5.
    - ``septal_dofs``: local dofs (owned and ghost) of vertices shared by an LV and an RV cell
      anywhere in the mesh.
    - ``curve_dofs``: septal dofs on the EPI (and BASE) facets, the epicardial septal curve.
    """

    laplace: dolfinx.fem.Function
    tv: dolfinx.fem.Function
    rv_cells: np.ndarray
    septal_dofs: np.ndarray
    curve_dofs: np.ndarray


def boundary_dofs(
    V: dolfinx.fem.FunctionSpace, ffun: dolfinx.mesh.MeshTags, tags: list[int]
) -> np.ndarray:
    """Local dofs (owned and ghost) on the facets with any of ``tags``, on every rank."""
    mesh = V.mesh
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = np.unique(np.concatenate([ffun.find(int(t)) for t in tags] + [np.empty(0, np.int32)]))
    dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, facets.astype(np.int32))
    flags = np.zeros(num_dofs(V), dtype=bool)
    flags[dofs] = True
    # a rank may hold a boundary vertex without any of its boundary facets
    return np.flatnonzero(or_reduce(V, flags)).astype(np.int32)


def transventricular(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    petsc_options: dict | None = None,
) -> Septum:
    """Transventricular coordinate (0 LV, 1 RV) and the septal vertices on the P1 space ``V``."""
    lv = boundary_dofs(V, ffun, [b.lv_endo])
    rv = boundary_dofs(V, ffun, [b.rv_endo])
    for name, tag, dofs in (("LV_ENDO", b.lv_endo, lv), ("RV_ENDO", b.rv_endo, rv)):
        if V.mesh.comm.allreduce(dofs.size) == 0:  # collective: every rank calls it
            raise ValueError(f"no facets tagged {name} ({tag})")
    u = laplace(V, [(lv, 0.0), (rv, 1.0)], petsc_options=petsc_options, name="tv")

    tv = dolfinx.fem.Function(V, name="tv")
    # MATLAB round: halves away from zero (np.round rounds half to even)
    tv.x.array[:] = np.clip(np.floor(u.x.array + 0.5), 0.0, 1.0)

    cell_dofs = V.dofmap.list
    rv_cells = u.x.array[cell_dofs].mean(axis=1) >= 0.5

    n = num_dofs(V)
    in_lv = np.zeros(n, dtype=bool)
    in_rv = np.zeros(n, dtype=bool)
    in_lv[cell_dofs[~rv_cells]] = True
    in_rv[cell_dofs[rv_cells]] = True
    # a rank may not see every cell around a shared vertex: reduce each class separately
    septal = or_reduce(V, in_lv) & or_reduce(V, in_rv)
    septal_dofs = np.flatnonzero(septal).astype(np.int32)

    outer = [b.epi] + ([b.base] if b.base is not None else [])
    curve_dofs = np.intersect1d(septal_dofs, boundary_dofs(V, ffun, outer)).astype(np.int32)
    return Septum(
        laplace=u, tv=tv, rv_cells=rv_cells, septal_dofs=septal_dofs, curve_dofs=curve_dofs
    )
