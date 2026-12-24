"""The virtual 24-tet split of a hexahedral mesh, for the volume geometry (isosurfaces, point
location, barycentric interpolation).

The fields stay Q1 on the hexahedra; only the geometric algorithms see each hexahedron as 24
tetrahedra, one per face and face edge, with corners at the edge's 2 vertices, the face centre
and the cell centre. Neighbouring hexahedra share the face centre, so the split is conforming. A
Q1 field at a face or cell centre is exactly the mean of the corner values (on order-1 geometry),
so marching tetrahedra and barycentric interpolation on the virtual tets are piecewise linear
in the Q1 values. The centres are the means of the corners' exact coordinates, also on curved
cells (straight-sided virtual tets, as the tet code uses straight tetrahedra there).

Partition independence: a centre is keyed by the sorted canonical ids of its corners
(`parallel.canonical_ids`), numbered in one global order above the vertex ids, and its
coordinates and values are summed with the corners in that order, so a centre shared by two
ranks is the same to the bit.

On a tetrahedral mesh `virtual_tets` is the identity: the owned cells' dofmap, the canonical ids,
and `VirtualTets.extend` / `extend_global` return their argument.
"""

from __future__ import annotations

from dataclasses import dataclass

import basix
import dolfinx
import numpy as np

from .cells import is_hex
from .parallel import dof_coordinates, gather

__all__ = ["VirtualTets", "virtual_tets"]

_HEX_FACES = np.array(basix.topology(basix.CellType.hexahedron)[2])  # (6, 4), tensor order
# the face edges in cyclic order (a, b, d, c): (a, b), (b, d), (d, c), (c, a)
_FACE_EDGES = np.array([(0, 1), (1, 3), (3, 2), (2, 0)])


def _mean(values: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Mean of ``values[corners]`` over the valid (>= 0) entries of each row, summed left to right
    (the corners sorted by canonical id), so equal rows give equal bits."""
    valid = corners >= 0
    acc = values[np.where(valid[:, 0], corners[:, 0], 0)].copy()
    for j in range(1, corners.shape[1]):
        v = values[np.where(valid[:, j], corners[:, j], 0)]
        ok = valid[:, j].reshape((-1,) + (1,) * (values.ndim - 1))
        acc = np.where(ok, acc + v, acc)
    count = valid.sum(axis=1).reshape((-1,) + (1,) * (values.ndim - 1))
    return acc / count


@dataclass(frozen=True)
class VirtualTets:
    """The virtual tetrahedra of the owned cells of one rank.

    ``points`` (n_dofs + n_virtual, 3): the local P1 dof coordinates, then the local face and cell
    centres. ``tets`` (k, 4) index ``points``. ``keys`` (len(points),): partition-independent keys,
    the canonical id for a vertex. ``cell`` (k,): the local owned cell of each tet. ``corners``
    (n_virtual, 8): the local dofs a centre averages (sorted by canonical id; -1 padded, faces
    use 4). ``corners_global`` (n_keys - n_vertices, 8): the same as canonical ids, by key - N.
    """

    points: np.ndarray
    tets: np.ndarray
    keys: np.ndarray
    cell: np.ndarray
    corners: np.ndarray
    corners_global: np.ndarray

    @property
    def n_dofs(self) -> int:
        return len(self.points) - len(self.corners)

    def extend(self, values: np.ndarray) -> np.ndarray:
        """Values at the local dofs (n_dofs[, m]) -> at ``points`` (the centres: corner means)."""
        if len(self.corners) == 0:
            return values
        values = np.asarray(values)
        return np.concatenate([values[: self.n_dofs], _mean(values, self.corners)])

    def extend_global(self, values_global: np.ndarray) -> np.ndarray:
        """Values by canonical id (N[, m]) -> by key (N + number of centres[, m])."""
        if len(self.corners_global) == 0:
            return values_global
        values_global = np.asarray(values_global)
        return np.concatenate([values_global, _mean(values_global, self.corners_global)])


def _number(comm, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Global partition-independent numbering of the (sorted) int64 ``rows`` of all ranks:
    (index of each local row, all unique rows sorted)."""
    width = rows.shape[1]
    allrows = gather(comm, rows.astype(np.int64)).reshape(-1, width)
    uniq = np.unique(allrows, axis=0)
    # lexicographic search: view rows as structured records
    rec = np.dtype([(f"c{j}", np.int64) for j in range(width)])
    u = np.ascontiguousarray(uniq).view(rec).ravel()
    r = np.ascontiguousarray(rows.astype(np.int64)).view(rec).ravel()
    return np.searchsorted(u, r), uniq


def virtual_tets(V: dolfinx.fem.FunctionSpace, canon: np.ndarray) -> VirtualTets:
    """The virtual tets of the owned cells (`VirtualTets`). ``canon``: canonical id of every local
    dof (`parallel.canonical_ids`). Collective on hexahedral meshes."""
    mesh = V.mesh
    n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    x = dof_coordinates(V)
    cd = V.dofmap.list[:n_cells]
    canon = np.asarray(canon)
    if not is_hex(mesh):
        return VirtualTets(
            points=x,
            tets=cd,
            keys=canon,
            cell=np.arange(n_cells),
            corners=np.zeros((0, 8), dtype=np.int64),
            corners_global=np.zeros((0, 8), dtype=np.int64),
        )
    comm = mesh.comm
    N = V.dofmap.index_map.size_global
    n_dofs = len(x)

    def by_canon(dofs: np.ndarray) -> np.ndarray:
        o = np.argsort(canon[dofs], axis=1, kind="stable")
        return np.take_along_axis(dofs, o, axis=1)

    # faces: (n_cells * 6, 4) local dofs, deduplicated locally by their sorted canonical ids
    fdofs = by_canon(cd[:, _HEX_FACES].reshape(-1, 4))
    fkeys = canon[fdofs]
    fk_u, f_first, f_inv = np.unique(fkeys, axis=0, return_index=True, return_inverse=True)
    f_inv = f_inv.reshape(-1)
    face_dofs = fdofs[f_first]
    face_idx, face_all = _number(comm, fk_u if len(fk_u) else np.zeros((0, 4), np.int64))
    cdofs = by_canon(cd)
    cell_idx, cell_all = _number(comm, canon[cdofs] if n_cells else np.zeros((0, 8), np.int64))
    F = len(face_all)

    n_f = len(face_dofs)
    pad = np.full((n_f, 4), -1, dtype=np.int64)
    corners = np.concatenate([np.concatenate([face_dofs, pad], axis=1), cdofs]).astype(np.int64)
    corners_global = np.concatenate(
        [np.concatenate([face_all, np.full((F, 4), -1, dtype=np.int64)], axis=1), cell_all]
    ).astype(np.int64)
    points = np.concatenate([x, _mean(x, corners)])
    keys = np.concatenate([canon.astype(np.int64), N + face_idx, N + F + cell_idx])

    # tets: per cell, face j, face edge e: (edge v0, edge v1, face centre, cell centre)
    local_face = cd[:, _HEX_FACES]  # (n_cells, 6, 4), tensor order
    v0 = local_face[:, :, _FACE_EDGES[:, 0]]  # (n_cells, 6, 4)
    v1 = local_face[:, :, _FACE_EDGES[:, 1]]
    fc = n_dofs + f_inv.reshape(n_cells, 6)
    cc = n_dofs + n_f + np.arange(n_cells)
    tets = np.stack(
        [
            v0,
            v1,
            np.broadcast_to(fc[:, :, None], v0.shape),
            np.broadcast_to(cc[:, None, None], v0.shape),
        ],
        axis=-1,
    ).reshape(-1, 4)
    return VirtualTets(
        points=points,
        tets=tets.astype(np.int64),
        keys=keys,
        cell=np.repeat(np.arange(n_cells), 24),
        corners=corners,
        corners_global=corners_global,
    )
