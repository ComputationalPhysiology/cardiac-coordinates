"""Boundary surfaces as triangle meshes gathered on every rank.

On hexahedral meshes each quad facet is split into two triangles (`triangulate`) along the
diagonal through its vertex with the smallest exact coordinates (x, then y, then z), so every
rank and partition splits a quad alike."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import dolfinx
import numpy as np

from .parallel import dof_coordinates, gather, global_dofs

__all__ = [
    "Surface",
    "boundary_surface",
    "facet_dofs",
    "facets_surface",
    "triangulate",
    "vertex_to_dof",
]


@dataclass(frozen=True)
class Surface:
    """Triangle surface: ``points`` (n, 3), ``triangles`` (m, 3) indexing ``points``, and the
    global P1 dof of each point, ``dofs_global`` (n,), sorted and unique."""

    points: np.ndarray
    triangles: np.ndarray
    dofs_global: np.ndarray


def vertex_to_dof(V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """Local P1 dof of every local vertex (owned and ghost); -1 for vertices without a cell.

    Built cell by cell: a P1 dofmap lists a cell's dofs in the order of its vertices, also on
    higher-order meshes.
    """
    mesh = V.mesh
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim, 0)
    vmap = mesh.topology.index_map(0)
    # the shape of the dofmap, so that it also works with 0 cells (reshape(0, -1) fails)
    c2v = mesh.topology.connectivity(tdim, 0).array.reshape(V.dofmap.list.shape)
    out = np.full(vmap.size_local + vmap.num_ghosts, -1, dtype=np.int32)
    out[c2v] = V.dofmap.list
    return out


def facet_dofs(V: dolfinx.fem.FunctionSpace, facets: np.ndarray) -> np.ndarray:
    """(m, k) local P1 dofs of the given local ``facets`` in their reference vertex order: k = 3
    (triangles) or 4 (quads, tensor order a, b, c, d: the cyclic order is a, b, d, c)."""
    mesh = V.mesh
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, 0)
    k = 4 if mesh.topology.cell_type == dolfinx.mesh.CellType.hexahedron else 3
    f2v = mesh.topology.connectivity(fdim, 0).array.reshape(-1, k)
    return vertex_to_dof(V)[f2v[np.asarray(facets, dtype=np.int32)]].reshape(-1, k)


def triangulate(rows: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Triangles (m', 3) of the facets ``rows`` (m, 3) or (m, 4) of point indices; ``x`` are the
    points' exact coordinates. Triangles pass through. A quad (tensor order a, b, c, d) gives
    two triangles along the diagonal through its point with the smallest coordinates (x, then y,
    then z): a-d, as (a, b, d), (a, d, c), or b-c, as (a, b, c), (b, d, c)."""
    rows = np.asarray(rows)
    if rows.shape[1] == 3:
        return rows
    X = np.asarray(x)[rows]  # (m, 4, 3)
    first = np.lexsort((X[:, :, 2], X[:, :, 1], X[:, :, 0]), axis=-1)[:, 0]
    ad = (first == 0) | (first == 3)
    a, b, c, d = rows.T
    t1 = np.where(ad[:, None], np.stack([a, b, d], 1), np.stack([a, b, c], 1))
    t2 = np.where(ad[:, None], np.stack([a, d, c], 1), np.stack([b, d, c], 1))
    return np.stack([t1, t2], axis=1).reshape(-1, 3)


def boundary_surface(
    V: dolfinx.fem.FunctionSpace, ffun: dolfinx.mesh.MeshTags, tags: Sequence[int]
) -> Surface:
    """The facets with any of ``tags`` as one triangle surface, the same on every rank."""
    mesh = V.mesh
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, 0)
    n_owned = mesh.topology.index_map(fdim).size_local
    facets = np.unique(np.concatenate([ffun.find(int(t)) for t in tags] + [np.empty(0, np.int32)]))
    return facets_surface(V, facets[facets < n_owned])  # each facet once over all ranks


def facets_surface(V: dolfinx.fem.FunctionSpace, facets: np.ndarray) -> Surface:
    """The given local facets as one triangle surface, the same on every rank.

    Collective. Pass owned facets only (or otherwise each facet on one rank), else triangles
    repeat.
    """
    mesh = V.mesh
    dofs = facet_dofs(V, facets)
    g = global_dofs(V)
    x = dof_coordinates(V)

    tri_global = gather(mesh.comm, g[triangulate(dofs, x)].reshape(-1, 3).astype(np.int64))
    local = np.unique(dofs)
    pts_global = gather(mesh.comm, g[local].astype(np.int64))
    pts = gather(mesh.comm, x[local].reshape(-1, 3))

    dofs_global, first = np.unique(pts_global, return_index=True)
    triangles = np.searchsorted(dofs_global, tri_global).astype(np.int32)
    return Surface(points=pts[first], triangles=triangles, dofs_global=dofs_global)
