"""Small MPI helpers: dof-wise reductions, gathering and submeshes with P1 value transfer."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mpi4py import MPI

import dolfinx
import fenicsx_compat
import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "TIE_RTOL",
    "Submesh",
    "canonical_ids",
    "dof_coordinates",
    "exact_sum",
    "gather",
    "global_dofs",
    "mean_edge_length",
    "nearest",
    "num_dofs",
    "or_reduce",
    "owned_to_ghosts",
    "submesh",
]

#: distances within this relative tolerance of the nearest one are ties (see `nearest`)
TIE_RTOL = 1e-9


def num_dofs(V: dolfinx.fem.FunctionSpace) -> int:
    """Number of local dofs, owned and ghost."""
    im = V.dofmap.index_map
    return im.size_local + im.num_ghosts


def or_reduce(V: dolfinx.fem.FunctionSpace, flags: np.ndarray) -> np.ndarray:
    """Logical OR of per-dof ``flags`` (owned and ghost) over all ranks that hold the dof.

    The ghost contributions are summed into the owners (sum > 0 is the OR), then the owner's
    value is sent back to the ghosts, so every rank agrees.
    """
    im = V.dofmap.index_map
    bs = V.dofmap.index_map_bs
    flags = np.asarray(flags, dtype=bool)
    if flags.shape != (num_dofs(V) * bs,):
        raise ValueError(f"expected {num_dofs(V) * bs} flags, got shape {flags.shape}")
    vec = dolfinx.la.vector(im, bs, dtype=np.float64)
    vec.array[:] = flags
    vec.scatter_reverse(dolfinx.la.InsertMode.add)
    vec.scatter_forward()
    return vec.array > 0.5


def gather(comm: MPI.Comm, array: np.ndarray) -> np.ndarray:
    """Concatenate ``array`` of all ranks (in rank order) on every rank."""
    return np.concatenate(comm.allgather(np.asarray(array)))


def global_dofs(V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """Global index of every local dof (owned and ghost) of a scalar space."""
    return V.dofmap.index_map.local_to_global(np.arange(num_dofs(V), dtype=np.int32))


@dataclass(frozen=True)
class Submesh:
    """A submesh of cells with a P1 space and the P1 dof map to its parent.

    ``parent_dofs[i]`` is the parent's P1 dof of submesh dof ``i`` (owned and ghost), and
    ``parent_cells[c]`` the parent's local cell of submesh cell ``c`` (owned and ghost).
    """

    mesh: dolfinx.mesh.Mesh
    V: dolfinx.fem.FunctionSpace
    cells: np.ndarray
    parent_dofs: np.ndarray
    parent_cells: np.ndarray

    def from_parent(self, values_parent: np.ndarray) -> np.ndarray:
        """Values of a parent P1 field (local array) at the submesh dofs."""
        return np.asarray(values_parent)[self.parent_dofs]

    def to_parent(self, values_sub: np.ndarray, out_parent: np.ndarray) -> None:
        """Write submesh P1 values into the parent's local array ``out_parent`` (in place)."""
        out_parent[self.parent_dofs] = values_sub


def submesh(mesh: dolfinx.mesh.Mesh, cells: np.ndarray) -> Submesh:
    """Submesh of the given local cells, with P1 spaces linked through the cell dofmaps.

    P1 dofs coincide with vertices also on higher-order meshes, and both P1 dofmaps list a cell's
    dofs in the order of its vertices, so the map is built cell by cell (not via geometry nodes).
    """
    tdim = mesh.topology.dim
    cells = np.asarray(cells, dtype=np.int32)
    sub, cell_map, _, _ = dolfinx.mesh.create_submesh(mesh, tdim, cells)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    Vs = dolfinx.fem.functionspace(sub, ("Lagrange", 1))
    n_sub_cells = sub.topology.index_map(tdim).size_local + sub.topology.index_map(tdim).num_ghosts
    sub_cells = np.arange(n_sub_cells, dtype=np.int32)
    parent_cells = cell_map.sub_topology_to_topology(sub_cells, inverse=False)
    parent_dofs = np.full(num_dofs(Vs), -1, dtype=np.int32)
    parent_dofs[Vs.dofmap.list[sub_cells]] = V.dofmap.list[parent_cells]
    if np.any(parent_dofs < 0):
        raise RuntimeError("submesh dof without a parent dof")
    return Submesh(
        mesh=sub,
        V=Vs,
        cells=cells,
        parent_dofs=parent_dofs,
        parent_cells=np.asarray(parent_cells, dtype=np.int32),
    )


def mean_edge_length(mesh: dolfinx.mesh.Mesh) -> float:
    """Mean edge length of the whole (distributed) mesh, each edge counted once.

    The lengths are summed exactly (`exact_sum`), so the result has the same bits on any number of
    ranks (an edge's length does not depend on the partition: ``geometry.x`` is the input).
    """
    mesh.topology.create_entities(1)
    mesh.topology.create_connectivity(1, 0)
    mesh.topology.create_connectivity(1, mesh.topology.dim)
    n_owned = mesh.topology.index_map(1).size_local
    edges = np.arange(n_owned, dtype=np.int32)
    dofs = dolfinx.mesh.entities_to_geometry(mesh, 1, edges)
    x = mesh.geometry.x[dofs]
    length = np.linalg.norm(x[:, 0] - x[:, 1], axis=1)
    total = float(exact_sum(mesh.comm, length))
    count = mesh.comm.allreduce(int(n_owned))
    return total / count


def nearest(points: np.ndarray, queries: np.ndarray, k: int = 16) -> np.ndarray:
    """Index of the nearest of ``points`` for each query point, ties to the lowest index.

    MATLAB ``knnsearch`` returns the first of equally near points. Meshes made on a regular
    lattice (such as the CobivecoX reference meshes) have many exact ties, and the coordinates of a
    vertex can differ in the last bits between partitions (and between owner and ghost, see
    `owned_to_ghosts`): distances within `TIE_RTOL` of the nearest one are ties, and ``points``
    must be in a partition-independent order for a partition-independent result.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    queries = np.asarray(queries, dtype=float).reshape(-1, 3)
    if len(queries) == 0 or len(points) == 0:
        return np.empty(0, dtype=np.int64)
    k = min(k, len(points))
    tree = cKDTree(points)
    d, idx = tree.query(queries, k=k)
    d, idx = d.reshape(len(queries), k), idx.reshape(len(queries), k)
    radius = d[:, :1] * (1.0 + TIE_RTOL) + 1e-300
    tied = d <= radius
    out = np.where(tied, idx, np.iinfo(np.int64).max).min(axis=1)
    # more ties than k (rare): every point within the tie radius
    for q in np.flatnonzero(tied.all(axis=1) & (k < len(points))):
        out[q] = min(tree.query_ball_point(queries[q], float(radius[q, 0])))
    return out.astype(np.int64)


def owned_to_ghosts(V: dolfinx.fem.FunctionSpace, owned: np.ndarray) -> np.ndarray:
    """Values given on the owned dofs, completed on the ghosts with the owners' values.

    Ghost coordinates from ``tabulate_dof_coordinates`` can differ from the owner's in the last
    bits (most ghosts of a reference mesh on two ranks), so a geometric query (nearest point,
    distance) must be made for the owned dofs only and sent to the ghosts.
    """
    im = V.dofmap.index_map
    vec = dolfinx.la.vector(im, 1, dtype=np.float64)
    vec.array[: im.size_local] = np.asarray(owned, dtype=np.float64)[: im.size_local]
    vec.scatter_forward()
    return vec.array.copy()


def dof_coordinates(V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """Exact coordinates of the P1 dofs (owned and ghost), (n, 3).

    Taken from ``mesh.geometry.x`` (the input coordinates, copied bit for bit to every rank)
    through the cell dofmaps: a P1 cell's dofs and the first geometry nodes of the cell are its
    vertices in the same order, also on higher-order meshes. ``tabulate_dof_coordinates`` instead
    pushes the reference points forward, which leaves last-bit noise that depends on the cell (so
    on the partition), and breaks exact ties differently on different numbers of ranks.
    """
    mesh = V.mesh
    cd = V.dofmap.list
    gd = fenicsx_compat.dofmap(mesh)[:, : cd.shape[1]]
    out = np.full((num_dofs(V), 3), np.nan)
    gx = mesh.geometry.x
    out[cd.ravel(), : gx.shape[1]] = gx[gd.ravel(), :3]
    if np.isnan(out).any():
        raise RuntimeError("a P1 dof without a cell")
    return out


def _exact_terms(values: list[float]) -> list[float]:
    """Floats whose sum is exactly ``sum(values)`` (non-overlapping, largest first).

    Each term is the correctly rounded (`math.fsum`) remainder of the previous ones; the remainder
    is a multiple of the smallest subnormal, so it rounds to 0 only when it is 0. Two or three
    terms for values of similar size.
    """
    terms: list[float] = []
    while True:
        r = math.fsum(values + [-t for t in terms])
        if r == 0.0:
            return terms
        terms.append(r)


def exact_sum(comm: MPI.Comm, values: np.ndarray) -> np.ndarray:
    """Sum of ``values`` over all ranks, correctly rounded, so the same bits on any partition.

    ``values`` is (n,) or (n, k) (summed over the rows, per column). Each rank reduces its values
    to a few floats with the same exact sum (`_exact_terms`); these are gathered on every rank and
    summed with `math.fsum`, which is exact and then rounds once: the order of the values (rank
    order, local order) cannot change the result. Collective. Returns a float, or a (k,) array.

    A column with a NaN or inf on any rank, or whose partial sums overflow, gets the plain sum of
    the gathered values instead (NaN or inf, as an allreduce would give), the same on every rank:
    no rank loops, raises or warns while the others wait in the gather. (Such a plain sum is not
    exact and can depend on the partition.)
    """
    values = np.asarray(values, dtype=float)
    cols = values.T if values.ndim == 2 else values.reshape(1, -1)
    mine: list[list[float] | None] = []
    for c in cols:
        if not np.isfinite(c).all():
            mine.append(None)
            continue
        try:
            mine.append(_exact_terms(c.tolist()))
        except OverflowError:  # an intermediate sum beyond the float range
            mine.append(None)
    # the plain sums travel with the terms, for the columns that cannot be summed exactly
    with np.errstate(all="ignore"):  # a warning raised as an error here would be rank-local
        plain = [float(np.sum(c)) for c in cols]
    parts = comm.allgather((mine, plain))
    out = np.empty(len(cols))
    for j in range(len(cols)):
        terms = [p[0][j] for p in parts]
        with np.errstate(all="ignore"):
            if any(t is None for t in terms):
                out[j] = float(np.sum([p[1][j] for p in parts]))
                continue
            try:
                out[j] = math.fsum(t for ts in terms for t in ts)
            except OverflowError:  # a partial sum beyond the float range
                out[j] = float(np.sum([t for ts in terms for t in ts]))
    return out if values.ndim == 2 else out[0]


def canonical_ids(V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """Canonical id of every local P1 dof (owned and ghost): its position among all vertices of
    the mesh sorted by exact coordinates (`dof_coordinates`; x, then y, then z).

    The id does not depend on the partition or on the dof numbering, unlike the global dof index,
    so it can key and orient edges in partition-independent work. Collective (one allgather of
    the owned coordinates). Coincident vertices (not in a conforming mesh) keep the gathered
    (rank) order among themselves.
    """
    comm = V.mesh.comm
    n = V.dofmap.index_map.size_local
    g = global_dofs(V).astype(np.int64)
    x = gather(comm, dof_coordinates(V)[:n])
    order = np.lexsort(x.T[::-1])
    canon = np.empty(V.dofmap.index_map.size_global, dtype=np.int64)
    canon[gather(comm, g[:n])[order]] = np.arange(order.size)
    return canon[g]
