# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), computeRotational.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
"""Rotational coordinate ``rt`` (Cobiveco): 0 at the posterior septal junction, 2/3 at the anterior
one, 1 back at the posterior one, through the free wall (0 to 2/3) and the septum (2/3 to 1).

Cobiveco remeshes along the 0.5 isosurface of the ridge Laplace solution (``prepareMesh2.m``, mmg),
so that the septal volume (ridge >= 0.5) and the free wall are separate cell sets with a common
"ridge" surface. Without remeshing, a cell belongs to the septal volume when the mean of the ridge
Laplace solution over its vertices is at least 0.5, and the ridge vertices are those shared by a
septal-volume cell and a free-wall cell (a staircase, as for the septum in `transventricular`).
"""

from __future__ import annotations

from dataclasses import dataclass

from mpi4py import MPI

import dolfinx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .axes import HeartAxes
from .markers import Boundaries
from .parallel import (
    Submesh,
    dof_coordinates,
    gather,
    global_dofs,
    nearest,
    num_dofs,
    or_reduce,
    owned_to_ghosts,
    submesh,
)
from .solvers import laplace, normalized_gradient, trajectory_distance
from .transmural import Transmural
from .transventricular import Septum, boundary_dofs

__all__ = [
    "ANT",
    "POST",
    "TRAJECTORY_REGULARIZATION",
    "Rotational",
    "ridge_labels",
    "rotational",
    "rotational_on",
    "septal_volume",
]

#: ridge labels (MATLAB ``ridge``: 1 anterior, 2 posterior, 0 elsewhere)
ANT, POST = 1, 2

#: `trajectory_distance` regularization for the rotational distances. On the staircase ridge,
#: vertices where the trajectories leave a cell set can be touched by too few cells, which makes
#: the least-squares system singular (see `trajectory_distance`).
TRAJECTORY_REGULARIZATION = 1e-8


@dataclass(frozen=True)
class Rotational:
    """Rotational result.

    - ``rt``: rotational coordinate in [0, 1] (P1).
    - ``rt_sin``, ``rt_cos``: ``sin(2 pi rt)`` and ``cos(2 pi rt)`` (P1).
    - ``ab_laplace``: Laplace solution, 0 at the apex ridge vertices and 1 on BASE (P1).
    - ``septal_volume_cells``: per local cell (owned and ghost), True when the cell mean of the
      ridge Laplace solution is at least 0.5, except for pockets without both anterior and
      posterior ridge vertices, which join the other cell set (see `rotational`).
    - ``ridge_ant_dofs``, ``ridge_post_dofs``: local dofs (owned and ghost) of the anterior and
      posterior ridge vertices (shared by a septal-volume and a free-wall cell anywhere).
    """

    rt: dolfinx.fem.Function
    rt_sin: dolfinx.fem.Function
    rt_cos: dolfinx.fem.Function
    ab_laplace: dolfinx.fem.Function
    septal_volume_cells: np.ndarray
    ridge_ant_dofs: np.ndarray
    ridge_post_dofs: np.ndarray


def _cell_dof_flags(V: dolfinx.fem.FunctionSpace, cells: np.ndarray) -> np.ndarray:
    """Dofs of the given local cells (bool mask), or-reduced: the same on every rank."""
    flags = np.zeros(num_dofs(V), dtype=bool)
    flags[V.dofmap.list[cells]] = True
    return or_reduce(V, flags)


def _base_heavy_cells(V: dolfinx.fem.FunctionSpace, base: np.ndarray) -> np.ndarray:
    """Per local cell: more of its vertices in ``base`` (local dofs, owned and ghost) than a
    facet has: a hexahedron with two or three faces on the base (where the CobivecoX cut faces
    step around its corner), a tetrahedron with all four vertices there."""
    mesh = V.mesh
    facet = dolfinx.mesh.cell_entity_type(mesh.topology.cell_type, mesh.topology.dim - 1, 0)
    per_facet = dolfinx.mesh.cell_num_vertices(facet)
    on = np.zeros(num_dofs(V), dtype=bool)
    on[np.asarray(base, dtype=np.int32)] = True
    return on[V.dofmap.list].sum(axis=1) > per_facet


def septal_volume(
    V: dolfinx.fem.FunctionSpace, ridge_laplace: dolfinx.fem.Function
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Septal-volume cells (cell mean of ``ridge_laplace`` >= 0.5) and the dof masks of the septal
    volume and the free wall (each or-reduced; the ridge is their intersection)."""
    sept_cells = ridge_laplace.x.array[V.dofmap.list].mean(axis=1) >= 0.5
    return sept_cells, _cell_dof_flags(V, sept_cells), _cell_dof_flags(V, ~sept_cells)


def _reached_cells(
    V: dolfinx.fem.FunctionSpace, cells: np.ndarray, seeds: np.ndarray
) -> np.ndarray:
    """The cells of ``cells`` (bool per local cell) connected through shared vertices, within
    ``cells``, to a vertex in ``seeds`` (bool per dof, the same on every rank). Collective; the
    result does not depend on the partition."""
    cd = V.dofmap.list
    n = V.dofmap.index_map.size_local
    comm = V.mesh.comm
    reached = np.asarray(seeds, dtype=bool).copy()
    count = comm.allreduce(int(reached[:n].sum()))
    while True:
        hit = cells & reached[cd].any(axis=1)
        reached |= _cell_dof_flags(V, hit)
        new = comm.allreduce(int(reached[:n].sum()))
        if new == count:
            return hit
        count = new


def _ridge(V, x, sept_cells, axes):
    """Dof masks of the septal volume and the free wall, and the ridge labels (computed for the
    owned dofs and sent to the ghosts, see `parallel.owned_to_ghosts`)."""
    in_sept, in_free = _cell_dof_flags(V, sept_cells), _cell_dof_flags(V, ~sept_cells)
    n = V.dofmap.index_map.size_local
    ridge = np.flatnonzero((in_sept & in_free)[:n])
    owned = np.zeros(n)
    owned[ridge] = ridge_labels(x[ridge], axes.septal_curve_ant, axes.septal_curve_post)
    labels = np.rint(owned_to_ghosts(V, owned)).astype(np.int8)
    return in_sept, in_free, labels


def _islands(V: dolfinx.fem.FunctionSpace, cells: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Cells of ``cells`` whose connected component lacks anterior or posterior ridge vertices."""
    both = _reached_cells(V, cells, labels == ANT) & _reached_cells(V, cells, labels == POST)
    return cells & ~both


def ridge_labels(points: np.ndarray, curve_ant: np.ndarray, curve_post: np.ndarray) -> np.ndarray:
    """`ANT` or `POST` by the nearest point of the split epicardial septal curve.

    MATLAB: ``knnsearch`` onto ``[septCurveAnt; septCurvePost]``, anterior when the index is in
    the first part (ties, within `parallel.TIE_RTOL`, to the first point).
    """
    curve = np.vstack([np.reshape(curve_ant, (-1, 3)), np.reshape(curve_post, (-1, 3))])
    if len(curve_ant) == 0 or len(curve_post) == 0:
        raise ValueError("the septal curve has an empty anterior or posterior part")
    idx = nearest(curve, np.reshape(points, (-1, 3)))  # ties: the first (anterior) point
    return np.where(idx < len(curve_ant), ANT, POST).astype(np.int8)


def _gather_owned(V: dolfinx.fem.FunctionSpace, dofs: np.ndarray, x: np.ndarray, *values):
    """Coordinates, global indices and ``values`` of the owned ``dofs``, gathered on every rank
    and sorted by global index (a partition-independent order)."""
    n = V.dofmap.index_map.size_local
    dofs = dofs[dofs < n]
    g = gather(V.mesh.comm, global_dofs(V)[dofs].astype(np.int64))
    o = np.argsort(g, kind="stable")
    out = [gather(V.mesh.comm, x[dofs])[o], g[o]]
    out += [gather(V.mesh.comm, np.asarray(v)[dofs])[o] for v in values]
    return out


def _apex_dofs(
    V: dolfinx.fem.FunctionSpace,
    labels: np.ndarray,
    x: np.ndarray,
    apex: np.ndarray,
    base: np.ndarray | None = None,
) -> np.ndarray:
    """MATLAB ``idsApex``: the anterior ridge vertices of cells holding both an anterior and a
    posterior ridge vertex, without the ``base`` dofs, restricted to the cluster (vertices
    connected through cells holding two of them) nearest the apex point. On the staircase,
    anterior and posterior ridge vertices can also meet far from the apex (e.g. at the base),
    which would put stray zeros into the apicobasal Laplace problem. If no vertex remains, the
    ridge vertex nearest to the apex point. Partition-independent: the candidates and their
    links are gathered by global index on every rank.
    """
    cd = V.dofmap.list
    cl = labels[cd]
    both = (cl == ANT).any(axis=1) & (cl == POST).any(axis=1)
    flags = np.zeros(num_dofs(V), dtype=bool)
    flags[cd[both][cl[both] == ANT]] = True
    flags = or_reduce(V, flags)
    if base is not None:
        flags[base] = False
    gd = global_dofs(V).astype(np.int64)
    cx, cg = _gather_owned(V, np.flatnonzero(flags), x)
    if len(cg):
        # links between candidates sharing a cell (any cell holding two of them)
        fc = flags[cd]
        rows, cols = [], []
        for i in range(cd.shape[1]):
            for j in range(i + 1, cd.shape[1]):
                m = fc[:, i] & fc[:, j]
                rows.append(gd[cd[m, i]])
                cols.append(gd[cd[m, j]])
        a = gather(V.mesh.comm, np.concatenate(rows))
        b = gather(V.mesh.comm, np.concatenate(cols))
        pos = {int(g): k for k, g in enumerate(cg)}
        ia = np.array([pos[int(g)] for g in a], dtype=np.int64)
        ib = np.array([pos[int(g)] for g in b], dtype=np.int64)
        graph = coo_matrix((np.ones(len(ia)), (ia, ib)), shape=(len(cg), len(cg)))
        _, comp = connected_components(graph, directed=False)
        # ties (exact on near-regular meshes) by the exact coordinates, not the global index
        d = np.linalg.norm(cx - apex, axis=1)
        first = np.lexsort((cx[:, 2], cx[:, 1], cx[:, 0], d))[0]
        keep = cg[comp == comp[first]]
        return np.flatnonzero(np.isin(gd, keep)).astype(np.int32)
    ridge = np.flatnonzero(labels > 0)
    if base is not None:
        ridge = np.setdiff1d(ridge, base)
    px, pg = _gather_owned(V, ridge, x)
    if len(pg) == 0:
        raise ValueError("no ridge vertices")
    d = np.linalg.norm(px - apex, axis=1)
    best = pg[np.lexsort((px[:, 2], px[:, 1], px[:, 0], d))[0]]
    return np.flatnonzero(gd == best).astype(np.int32)


def _copy_epicardial_septal_labels(
    V: dolfinx.fem.FunctionSpace, labels: np.ndarray, sept_epi: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """MATLAB ``idsSeptTarget``/``idsSeptSource``: the epicardial vertices of the septal volume
    without a ridge label take the label of the nearest labelled one (computed for the owned dofs
    and sent to the ghosts; ties to the first in coordinate order)."""
    n = V.dofmap.index_map.size_local
    source = np.flatnonzero(sept_epi & (labels > 0))
    target = np.flatnonzero((sept_epi & (labels == 0))[:n])
    sx, _, sl = _gather_owned(V, source, x, labels)
    if V.mesh.comm.allreduce(int(target.size)) == 0 or len(sx) == 0:
        return labels.copy()
    # nearest source in coordinate order (ties to the first), for the owned targets only
    order = np.lexsort(sx.T[::-1])
    owned = labels[:n].astype(np.float64)
    if target.size:
        owned[target] = sl[order][nearest(sx[order], x[target])]
    return np.rint(owned_to_ghosts(V, owned)).astype(np.int8)


def _restrict_cells(sm: Submesh, f: dolfinx.fem.Function) -> dolfinx.fem.Function:
    """A DG0 vector field of the parent on the submesh cells."""
    gdim = sm.mesh.geometry.dim
    Qs = dolfinx.fem.functionspace(sm.mesh, ("DG", 0, (gdim,)))
    out = dolfinx.fem.Function(Qs)
    parent = f.x.array.reshape(-1, gdim)[f.function_space.dofmap.list[sm.parent_cells, 0]]
    n_sub = len(sm.parent_cells)
    out.x.array.reshape(-1, gdim)[Qs.dofmap.list[:n_sub, 0]] = parent
    out.x.scatter_forward()
    return out


def _rt_on(
    sm: Submesh,
    labels: np.ndarray,
    T: dolfinx.fem.Function,
    petsc_options: dict | None,
    name: str,
) -> np.ndarray:
    """``d_post / (d_ant + d_post)`` on the submesh (MATLAB ``rtTrajectDist``) clipped to [0, 1]
    (MATLAB clips only the final rt, see docs/differences.md); 0/0 is NaN."""
    sub_labels = labels[sm.parent_dofs]
    post = np.flatnonzero(sub_labels == POST).astype(np.int32)
    ant = np.flatnonzero(sub_labels == ANT).astype(np.int32)
    comm = sm.mesh.comm
    for part, dofs in (("posterior", post), ("anterior", ant)):
        if comm.allreduce(int(dofs.size)) == 0:
            raise ValueError(f"no {part} ridge vertices on the {name}")
    Ts = _restrict_cells(sm, T)
    eps = TRAJECTORY_REGULARIZATION
    d_post = trajectory_distance(sm.V, Ts, post, petsc_options, f"rt_{name}_post", eps)
    Ts.x.array[:] = -Ts.x.array
    d_ant = trajectory_distance(sm.V, Ts, ant, petsc_options, f"rt_{name}_ant", eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(d_post.x.array / (d_ant.x.array + d_post.x.array), 0.0, 1.0)


def _to_parent(V: dolfinx.fem.FunctionSpace, sm: Submesh, values: np.ndarray):
    """Submesh P1 values on the parent dofs (owned and ghost) and the mask of dofs that have one.

    A parent dof is set on every rank, also where the rank does not hold any submesh cell around
    it (contributions are summed into the owner, averaged and sent back).
    """
    im = V.dofmap.index_map
    val = dolfinx.la.vector(im, 1, dtype=np.float64)
    cnt = dolfinx.la.vector(im, 1, dtype=np.float64)
    val.array[:] = 0.0
    cnt.array[:] = 0.0
    val.array[sm.parent_dofs] = values
    cnt.array[sm.parent_dofs] = 1.0
    for v in (val, cnt):
        v.scatter_reverse(dolfinx.la.InsertMode.add)
    n = im.size_local
    has = cnt.array[:n] > 0.5
    val.array[:n] = np.where(has, val.array[:n] / np.where(has, cnt.array[:n], 1.0), np.nan)
    for v in (val, cnt):
        v.scatter_forward()
    return val.array.copy(), cnt.array > 0.5


def rotational(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    septum: Septum,
    transmural: Transmural,
    axes: HeartAxes,
    petsc_options: dict | None = None,
    trajectory_petsc_options: dict | None = None,
) -> Rotational:
    """Rotational coordinate on the P1 space ``V`` (``computeRotational.m``). Collective.

    The boundary sets of `rotational_on`: BASE (apicobasal Laplace value 1) and EPI (epicardial
    septal-volume vertices), with `Septum.rv_cells`, `Transmural.tm` and
    `Transmural.ridge_laplace`. ``trajectory_petsc_options`` governs the trajectory-distance
    solves (default `solvers.default_trajectory_petsc_options`, a direct solve),
    ``petsc_options`` all others.
    """
    if b.base is None:
        raise ValueError("the rotational coordinate needs BASE (the apicobasal Laplace boundary)")
    return rotational_on(
        V,
        septum.rv_cells,
        transmural.tm,
        transmural.ridge_laplace,
        boundary_dofs(V, ffun, [b.base]),
        boundary_dofs(V, ffun, [b.epi]),
        axes,
        petsc_options,
        trajectory_petsc_options,
    )


def rotational_on(
    V: dolfinx.fem.FunctionSpace,
    rv_cells: np.ndarray,
    tm: dolfinx.fem.Function,
    ridge_laplace: dolfinx.fem.Function,
    base_dofs: np.ndarray,
    epi_dofs: np.ndarray,
    axes: HeartAxes,
    petsc_options: dict | None = None,
    trajectory_petsc_options: dict | None = None,
) -> Rotational:
    """Rotational coordinate on the P1 space ``V`` of any mesh (the whole mesh, or a submesh such
    as the CobivecoX ventricles), given its boundary sets. Collective.

    ``rv_cells``: per local cell, True in the RV (``grad(tm)`` is negated there); ``tm`` and
    ``ridge_laplace``: P1 functions on ``V``; ``base_dofs``: local dofs (owned and ghost, the same
    on every rank) where the apicobasal Laplace solution is 1; ``epi_dofs``: local dofs of the
    epicardium (septal-volume vertices there without a ridge label take the nearest label).

    Steps (MATLAB names in brackets): septal volume and ridge vertices [m2 classes, ``idsRidge``],
    anterior/posterior split by the nearest septal-curve point [``idsAnt``, ``idsPost``], apex
    vertices [``idsApex``] and the apicobasal Laplace solution to the base [``abLaplace``], ridge
    labels copied to the unlabelled epicardial vertices of the septal volume, tangent field
    ``grad(tm) x grad(ab_laplace)`` with grad(tm) negated in RV cells [``rtGrad``], and the
    trajectory distances from the posterior and anterior ridge on the septal volume and the free
    wall separately. ``rt = 2/3 d_post/(d_ant + d_post)`` on the free wall and
    ``2/3 + 1/3 (1 - d_post/(d_ant + d_post))`` on the septal volume (which wins on the ridge),
    clipped to [0, 1]. ``trajectory_petsc_options`` governs the trajectory-distance solves (default
    `solvers.default_trajectory_petsc_options`, a direct solve), ``petsc_options`` all others.
    """
    mesh = V.mesh
    tdim = mesh.topology.dim
    x = dof_coordinates(V)[: num_dofs(V)]

    # septal volume, free wall and the ridge between them
    sept_cells, _, _ = septal_volume(V, ridge_laplace)
    in_sept, in_free, labels = _ridge(V, x, sept_cells, axes)
    # A component of either cell set without anterior or without posterior ridge vertices would
    # leave a trajectory distance undetermined (a singular system). On the staircase, such
    # pockets occur (e.g. a free-wall pocket at the base enclosed by the septal volume): they join
    # the other cell set.
    for free_side in (True, False):
        moved = _islands(V, ~sept_cells if free_side else sept_cells, labels)
        if mesh.comm.allreduce(int(moved[: mesh.topology.index_map(tdim).size_local].sum())):
            sept_cells = sept_cells | moved if free_side else sept_cells & ~moved
            in_sept, in_free, labels = _ridge(V, x, sept_cells, axes)

    # apicobasal Laplace: 0 at the apex ridge vertices, 1 on the base
    base_all = np.asarray(base_dofs, dtype=np.int32)
    apex = _apex_dofs(V, labels, x, axes.apex, base_all)
    base = np.setdiff1d(base_all, apex).astype(np.int32)
    ab = laplace(V, [(apex, 0.0), (base, 1.0)], petsc_options=petsc_options, name="ab_laplace")
    ab.name = "abLaplace"

    # epicardial septal-volume vertices without a ridge label take the nearest label
    epi = np.zeros(num_dofs(V), dtype=bool)
    epi[np.asarray(epi_dofs, dtype=np.int32)] = True
    sept_labels = _copy_epicardial_septal_labels(V, labels, in_sept & epi, x)

    # tangent field: grad(tm) negated in RV cells, cell by cell. (A nodal flip of tm is the same
    # only where every vertex shared by LV and RV cells has tm = 0: true for Cobiveco, not on
    # the CobivecoX ventricle submesh, whose septum is derived anew while tm is the whole mesh's.)
    t_tm = normalized_gradient(tm, cell_sign=np.where(np.asarray(rv_cells, dtype=bool), -1.0, 1.0))
    # a cell with more vertices on the base than a facet has: its abLaplace gradient is set by
    # the one to three vertices just below 1, so its direction by solver noise; it takes the
    # nearest cell's (a tetrahedron there has gradient zero and does so anyway)
    t_ab = normalized_gradient(ab, invalid=_base_heavy_cells(V, base))
    rt_grad = dolfinx.fem.Function(t_tm.function_space)
    rt_grad.x.array[:] = np.cross(t_tm.x.array.reshape(-1, 3), t_ab.x.array.reshape(-1, 3)).ravel()

    # trajectory distances on the two cell sets
    n_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    cells = np.arange(n_cells, dtype=np.int32)
    sm_sept = submesh(mesh, cells[sept_cells])
    sm_free = submesh(mesh, cells[~sept_cells])
    ratio_sept = _rt_on(sm_sept, sept_labels, rt_grad, trajectory_petsc_options, "septum")
    ratio_free = _rt_on(sm_free, labels, rt_grad, trajectory_petsc_options, "free_wall")
    rt_sept, has_sept = _to_parent(V, sm_sept, 2.0 / 3.0 + 1.0 / 3.0 * (1.0 - ratio_sept))
    rt_free, has_free = _to_parent(V, sm_free, 2.0 / 3.0 * ratio_free)
    if mesh.comm.allreduce(int(not np.all(has_sept | has_free)), op=MPI.MAX):
        raise RuntimeError("a vertex in neither the septal volume nor the free wall")
    values = np.where(has_sept, rt_sept, rt_free)
    # MATLAB min(max(rt, 0), 1) maps NaN (0/0) to 0
    values = np.clip(np.nan_to_num(values, nan=0.0), 0.0, 1.0)

    rt = dolfinx.fem.Function(V, name="rt")
    rt.x.array[:] = values
    rt_sin = dolfinx.fem.Function(V, name="rtSin")
    rt_sin.x.array[:] = np.sin(2 * np.pi * values)
    rt_cos = dolfinx.fem.Function(V, name="rtCos")
    rt_cos.x.array[:] = np.cos(2 * np.pi * values)
    return Rotational(
        rt=rt,
        rt_sin=rt_sin,
        rt_cos=rt_cos,
        ab_laplace=ab,
        septal_volume_cells=sept_cells,
        ridge_ant_dofs=np.flatnonzero(labels == ANT).astype(np.int32),
        ridge_post_dofs=np.flatnonzero(labels == POST).astype(np.int32),
    )
