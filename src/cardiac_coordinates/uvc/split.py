# Ported from Cobiveco's @uvc (https://github.com/KIT-IBT/Cobiveco), computeTransventricular.m and
# splitMesh.m.
# Copyright (c) 2021 Steffen Schuler, KIT (Cobiveco @uvc, Apache 2.0); changed: ported to
# Python/dolfinx, MPI-parallel and rank-independent, nu = -1/+1 (Bayer 2018) instead of 0/1.
"""ν, the transventricular coordinate, and the split of the mesh into LV and RV (Bayer 2018 §2.3).

As ``@uvc`` (``computeTransventricular.m``, ``splitMesh.m``):

1. A Laplace solution with 0 on the LV endocardium, 0.5 on the RV septum and 1 on the RV free wall
   (the RV endocardium without the septum). ``@uvc`` gives each surface vertex one class and the
   lowest class wins at a rim vertex (1 base, 2 epicardium, 3 LV endo, 4 RV endo, 6 RV septum,
   see the geo1 fixture), so the three Dirichlet sets here are disjoint the same way: a vertex on
   the base (or a valve) or on the epicardium is in none of them, a vertex of both the free wall
   and the septum is on the free wall (`_dirichlet_dofs`).
2. A vertex is in the LV when the solution is below `THRESHOLD` (0.51: ``@uvc`` rounds
   ``lap - 0.01``, Bayer 2018 Fig. 1), else in the RV: ν = -1 in the LV, +1 in the RV (the paper;
   ``@uvc`` stores 0/1).
3. A cell belongs to a side when all its vertices do (``vtkThreshold`` on points), and each side
   keeps only its largest connected component of cells, cells linked by a shared face
   (``vtkTetConnectivityFilter``, then ``mode(RegionId)``: the most cells). The two components
   are submeshes of the input mesh (`parallel.submesh`), one cell layer away from the 0.51
   isoline (no remeshing).
4. A vertex left without a cell of its side (between the isolines of the two sides, or in a
   dropped smaller component) takes the value of the nearest vertex of its side's submesh
   (`fill`).

The interface of a side (``Split.interface_lv``, ``interface_rv``) is the boundary of its submesh
inside the mesh: the faces of exactly one of its cells that are interior faces of the input mesh.

Parallel deviations from ``@uvc`` (same results, rank-independent): the components are found on
the gathered cells of a side (linked by global facet index), their sizes are exact cell counts and
a tie goes to the component with the smallest canonical cell key (the sorted canonical ids of a
cell's vertices, `parallel.canonical_ids`), where MATLAB's ``mode`` takes the smallest region id
(its numbering follows the cell order of the file). The nearest-vertex search runs on the gathered
submesh vertices in canonical order (`parallel.nearest`, ties to the lowest canonical id) for the
owned vertices, whose values are then sent to the ghosts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import dolfinx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..parallel import (
    Submesh,
    canonical_ids,
    dof_coordinates,
    gather,
    nearest,
    num_dofs,
    or_reduce,
    owned_to_ghosts,
    submesh,
)
from ..solvers import laplace as _laplace
from .inputs import UVCBoundaries

__all__ = ["THRESHOLD", "Split", "fill", "split"]

logger = logging.getLogger("cardiac_coordinates")

#: a vertex is in the LV when the Laplace solution is below this value (``@uvc``, Bayer 2018
#: Fig. 1; the paper's text says 0.5)
THRESHOLD = 0.51
#: Private switch of the paper-versus-``@uvc`` investigation (Task 10), not an interface:
#: ``"lv_rule"`` ``"lt_0.51"`` (``@uvc``, Fig. 1: LV where the solution < 0.51) or ``"le_0.5"``
#: (Bayer 2018 §2.3 text: LV where the solution <= 0.5).
_SWITCHES: dict[str, Any] = {"lv_rule": "lt_0.51"}


@dataclass(frozen=True)
class Split:
    """The LV/RV split.

    - ``laplace``: the Laplace solution (0 LV endo, 0.5 RV septum, 1 RV free wall), P1.
    - ``nu``: ν, -1 in the LV, +1 in the RV, P1 (equal to ``side``).
    - ``lv``, ``rv``: the largest face-connected component of the cells of each side, as
      submeshes.
    - ``side``: per local P1 dof of the mesh (owned and ghost), -1 (LV) or +1 (RV), int8.
    - ``interface_lv``, ``interface_rv``: local dofs (owned and ghost) of ``lv.V`` / ``rv.V`` on
      the submesh's boundary inside the mesh (facing the other side).
    """

    laplace: dolfinx.fem.Function
    nu: dolfinx.fem.Function
    lv: Submesh
    rv: Submesh
    side: np.ndarray
    interface_lv: np.ndarray
    interface_rv: np.ndarray


def _owned_facets(mesh: dolfinx.mesh.Mesh, ffun: dolfinx.mesh.MeshTags, tags) -> np.ndarray:
    n_owned = mesh.topology.index_map(mesh.topology.dim - 1).size_local
    f = np.unique(np.concatenate([ffun.find(int(t)) for t in tags] + [np.empty(0, np.int32)]))
    return f[f < n_owned].astype(np.int32)


def _facet_mask(V: dolfinx.fem.FunctionSpace, facets: np.ndarray) -> np.ndarray:
    """Bool per local dof: on one of the local ``facets`` of any rank (or-reduced)."""
    tdim = V.mesh.topology.dim
    V.mesh.topology.create_connectivity(tdim - 1, tdim)
    flags = np.zeros(num_dofs(V), dtype=bool)
    dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, np.asarray(facets, dtype=np.int32))
    flags[dofs] = True
    return or_reduce(V, flags)


def _dirichlet_dofs(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    septum_facets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local dofs (owned and ghost) of the LV endocardium (0), the RV septum (0.5) and the RV free
    wall (1), disjoint as ``@uvc``'s surface classes: the lowest class wins at a rim vertex
    (base and valves 1 < epicardium 2 < LV endo 3 < RV free wall 4 < RV septum 6).

    ``septum_facets``: owned local facets (`septum.rv_septum`); the free wall is the owned
    RV_ENDO facets that are not among them. (The Cobiveco port `transventricular` keeps the rim
    vertices; ``@uvc``'s point classes do not.)
    """
    mesh = V.mesh
    base_tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
    base = _facet_mask(V, _owned_facets(mesh, ffun, base_tags))
    epi = _facet_mask(V, _owned_facets(mesh, ffun, [b.epi]))
    lv = _facet_mask(V, _owned_facets(mesh, ffun, [b.lv_endo]))
    septum_facets = np.asarray(septum_facets, dtype=np.int32)
    fw_facets = np.setdiff1d(_owned_facets(mesh, ffun, [b.rv_endo]), septum_facets)
    fw = _facet_mask(V, fw_facets)
    sept = _facet_mask(V, septum_facets)
    lower = base | epi
    lv &= ~lower
    fw &= ~(lower | lv)
    sept &= ~(lower | lv | fw)
    lv_d, sept_d, fw_d = (np.flatnonzero(m).astype(np.int32) for m in (lv, sept, fw))
    return lv_d, sept_d, fw_d


def _cell_facets(mesh: dolfinx.mesh.Mesh) -> np.ndarray:
    """Local facets of every local cell (owned and ghost), (n_cells, facets per cell)."""
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim, tdim - 1)
    cmap = mesh.topology.index_map(tdim)
    n = cmap.size_local + cmap.num_ghosts
    return mesh.topology.connectivity(tdim, tdim - 1).array.reshape(n, -1)


def _largest_component(V: dolfinx.fem.FunctionSpace, cell_mask: np.ndarray) -> np.ndarray:
    """The largest face-connected component of the cells in ``cell_mask``, as bool per local
    cell (owned and ghost).

    ``cell_mask`` must agree between owner and ghosts of a cell. The owned masked cells of all
    ranks are gathered (with the global indices of their facets and their canonical keys) and
    split into components on every rank alike: the most cells wins, a tie the component with the
    lexicographically smallest canonical cell key. Collective. All False when no cell is masked.
    """
    mesh = V.mesh
    comm = mesh.comm
    tdim = mesh.topology.dim
    cmap = mesh.topology.index_map(tdim)
    n_owned = cmap.size_local
    n_local = n_owned + cmap.num_ghosts
    mask = np.asarray(cell_mask, dtype=bool)
    if mask.shape != (n_local,):
        raise ValueError(f"expected {n_local} cell flags, got shape {mask.shape}")
    c2f = _cell_facets(mesh)
    fmap = mesh.topology.index_map(tdim - 1)
    canon = canonical_ids(V)  # collective: before any rank-dependent branch
    own = np.flatnonzero(mask[:n_owned]).astype(np.int32)
    nf = c2f.shape[1]
    facets = fmap.local_to_global(c2f[own].ravel().astype(np.int32)).reshape(-1, nf)
    keys = np.sort(canon[V.dofmap.list[own]], axis=1)
    all_facets = gather(comm, facets.astype(np.int64)).reshape(-1, nf)
    all_keys = gather(comm, keys.reshape(-1, V.dofmap.list.shape[1]))
    all_cells = gather(comm, cmap.local_to_global(own).astype(np.int64))
    out = np.zeros(n_local, dtype=bool)
    m = all_cells.size
    if m == 0:
        return out
    f = all_facets.ravel()
    cell_of = np.repeat(np.arange(m), nf)
    o = np.argsort(f, kind="stable")
    f, cell_of = f[o], cell_of[o]
    same = f[1:] == f[:-1]  # a facet of two masked cells
    a, b = cell_of[:-1][same], cell_of[1:][same]
    graph = coo_matrix((np.ones(a.size), (a, b)), shape=(m, m))
    _, comp = connected_components(graph, directed=False)
    sizes = np.bincount(comp)
    rank = np.empty(m, dtype=np.int64)
    rank[np.lexsort(all_keys.T[::-1])] = np.arange(m)
    first = np.full(sizes.size, np.iinfo(np.int64).max)
    np.minimum.at(first, comp, rank)
    best = np.lexsort((first, -sizes))[0]
    members = np.sort(all_cells[comp == best])
    local_global = cmap.local_to_global(np.arange(n_local, dtype=np.int32)).astype(np.int64)
    pos = np.minimum(np.searchsorted(members, local_global), members.size - 1)
    out[:] = members[pos] == local_global
    return out


def _interface(V: dolfinx.fem.FunctionSpace, cells: np.ndarray, sub: Submesh) -> np.ndarray:
    """Local dofs of ``sub.V`` on the faces of exactly one of ``cells`` (bool per local cell of
    the mesh) that are interior faces of the mesh. Collective."""
    mesh = V.mesh
    tdim = mesh.topology.dim
    c2f = _cell_facets(mesh)
    n_owned = mesh.topology.index_map(tdim).size_local
    fmap = mesh.topology.index_map(tdim - 1)

    def count(cell_flags: np.ndarray) -> np.ndarray:
        # the owned cells of every rank, summed into the facet owners and sent back
        vec = dolfinx.la.vector(fmap, 1, dtype=np.float64)
        vec.array[:] = 0.0
        np.add.at(vec.array, c2f[:n_owned][cell_flags[:n_owned]].ravel(), 1.0)
        vec.scatter_reverse(dolfinx.la.InsertMode.add)
        vec.scatter_forward()
        return vec.array

    in_side = count(np.asarray(cells, dtype=bool))
    in_mesh = count(np.ones(cells.shape, dtype=bool))
    facets = np.flatnonzero((in_side == 1.0) & (in_mesh == 2.0)).astype(np.int32)
    on = _facet_mask(V, facets)
    return np.flatnonzero(on[sub.parent_dofs]).astype(np.int32)


def split(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    septum_facets: np.ndarray,
    petsc_options: dict | None = None,
    info: dict[str, Any] | None = None,
) -> Split:
    """ν and the LV/RV submeshes on the P1 space ``V`` (see the module docstring). Collective.

    ``septum_facets``: the owned local facets of the RV septum (`septum.rv_septum`). When no
    vertex is a septum Dirichlet vertex (an empty septum; the Laplace solution then has only the
    0 and 1 sets), one warning is logged (rank 0) and ``info`` (if given) gets
    ``"septum_empty": True``.

    Raises
    ------
    ValueError
        When the LV endocardium or the RV free wall has no vertex, or a side has no cell (on
        every rank: decided from reduced counts).
    """
    mesh = V.mesh
    comm = mesh.comm
    lv, sept, fw = _dirichlet_dofs(V, ffun, b, septum_facets)
    for name, dofs in (("LV endocardium", lv), ("RV free wall", fw)):
        if comm.allreduce(int(dofs.size)) == 0:
            raise ValueError(f"UVC split: no vertex on the {name} (LV_ENDO / RV_ENDO markers)")
    if comm.allreduce(int(sept.size)) == 0:
        if comm.rank == 0:
            logger.warning(
                "UVC split: the RV septum has no vertex (no septum facet, or all on the base or "
                "the epicardium); the LV/RV split uses the LV and RV free-wall surfaces only"
            )
        if info is not None:
            info["septum_empty"] = True
    u = _laplace(V, [(lv, 0.0), (sept, 0.5), (fw, 1.0)], petsc_options, name="nu_laplace")
    # @uvc: round(lap - 0.01) == 0 is the LV, i.e. lap < 0.51
    if _SWITCHES["lv_rule"] == "le_0.5":
        side = np.where(u.x.array <= 0.5, -1, 1).astype(np.int8)
    else:
        side = np.where(u.x.array < THRESHOLD, -1, 1).astype(np.int8)
    nu = dolfinx.fem.Function(V, name="nu")
    nu.x.array[:] = side

    cd = V.dofmap.list
    tdim = mesh.topology.dim
    n_owned = mesh.topology.index_map(tdim).size_local
    subs: dict[int, tuple[Submesh, np.ndarray]] = {}
    for sign, label in ((-1, "LV"), (1, "RV")):
        comp = _largest_component(V, np.all(side[cd] == sign, axis=1))
        if comm.allreduce(int(np.sum(comp[:n_owned]))) == 0:
            raise ValueError(f"UVC split: no cell has all its vertices in the {label}")
        sm = submesh(mesh, np.flatnonzero(comp).astype(np.int32))
        subs[sign] = (sm, _interface(V, comp, sm))
    return Split(
        laplace=u,
        nu=nu,
        lv=subs[-1][0],
        rv=subs[1][0],
        side=side,
        interface_lv=subs[-1][1],
        interface_rv=subs[1][1],
    )


def fill(split: Split, values_lv: np.ndarray, values_rv: np.ndarray) -> np.ndarray:
    """A field on the mesh from its values on the two submeshes: P1 values per local dof of the
    mesh (owned and ghost).

    ``values_lv``/``values_rv``: per local dof of ``split.lv.V``/``split.rv.V`` (owned and ghost,
    consistent). Each vertex takes the value of its side (``split.side``); a vertex not on its
    side's submesh takes the value of the nearest vertex of that submesh (``@uvc`` fills these
    from the nearest point). Collective; the same values on any number of ranks.
    """
    V = split.nu.function_space
    comm = V.mesh.comm
    n = V.dofmap.index_map.size_local
    canon = canonical_ids(V)
    x = dof_coordinates(V)
    out = np.full(num_dofs(V), np.nan)
    for sub, values, sign in ((split.lv, values_lv, -1), (split.rv, values_rv, 1)):
        ns = sub.V.dofmap.index_map.size_local
        pd = sub.parent_dofs[:ns]  # each submesh vertex once over the ranks
        c = gather(comm, canon[pd])
        p = gather(comm, x[pd]).reshape(-1, 3)
        v = gather(comm, np.asarray(values, dtype=float)[:ns])
        o = np.argsort(c)  # canonical order: partition-independent, ties to the lowest id
        c, p, v = c[o], p[o], v[o]
        mine = np.flatnonzero(split.side[:n] == sign)
        pos = np.minimum(np.searchsorted(c, canon[mine]), max(c.size - 1, 0))
        found = (c[pos] == canon[mine]) if c.size else np.zeros(mine.size, dtype=bool)
        out[mine[found]] = v[pos[found]]
        rest = mine[~found]
        if rest.size:
            out[rest] = v[nearest(p, x[rest])]
    return owned_to_ghosts(V, out)
