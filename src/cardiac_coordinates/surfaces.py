"""Boundary surfaces as triangle meshes gathered on every rank."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import dolfinx
import numpy as np

from .parallel import dof_coordinates, gather, global_dofs

__all__ = ["Surface", "boundary_surface", "facets_surface", "vertex_to_dof"]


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
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, 0)
    facets = np.asarray(facets, dtype=np.int32)
    f2v = mesh.topology.connectivity(fdim, 0)
    if facets.size:
        verts = np.vstack([f2v.links(f) for f in facets])
    else:
        verts = np.empty((0, 3), dtype=np.int32)
    dofs = vertex_to_dof(V)[verts]
    g = global_dofs(V)
    x = dof_coordinates(V)

    tri_global = gather(mesh.comm, g[dofs].reshape(-1, 3).astype(np.int64))
    local = np.unique(dofs)
    pts_global = gather(mesh.comm, g[local].astype(np.int64))
    pts = gather(mesh.comm, x[local].reshape(-1, 3))

    dofs_global, first = np.unique(pts_global, return_index=True)
    triangles = np.searchsorted(dofs_global, tri_global).astype(np.int32)
    return Surface(points=pts[first], triangles=triangles, dofs_global=dofs_global)
