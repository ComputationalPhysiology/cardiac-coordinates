# Ported from Cobiveco's @uvc (https://github.com/KIT-IBT/Cobiveco), computeRotational.m (the LV
# part, up to ``o.lv.rt = solveLaplace(...)``).
# Copyright (c) 2021 Steffen Schuler, KIT (Cobiveco @uvc, Apache 2.0); changed: ported to
# Python/dolfinx, MPI-parallel and rank-independent, the VTK filters replaced by numpy on
# gathered data, the PCA-plane fallback also when the threshold loop fails (warn over crash).
"""φ in the LV and in the RV, the rotational coordinate (Bayer 2018 §2.6, Fig. 4 and 5).

As ``@uvc`` (``computeRotational.m``), on the LV submesh of `split.split`. ``@uvc``'s surface
classes of the LV surface (``o.lv.sur``, the boundary of the LV submesh) are the parent vertex
classes as in `split._dirichlet_dofs` (1 base and valves, 2 epicardium, 3 LV endocardium, 4 RV
free wall, 6 RV septum; the lowest class wins at a rim vertex), 5 at the given apex vertex (the
class of ``@uvc``'s input apex, which overrides), and 0 for a vertex inside the mesh (on the cut
interface only). A surface triangle has the smallest class of its vertices (``splitMesh.m``), so
class 0 is the cut interface without its triangles that lie wholly on the mesh surface.

1. **Junction curves.** The boundary edges of the class-0 triangles (``vtkFeatureEdges``,
   boundary edges only); the epicardial curve is the edges with both points of class 2, the
   endocardial the edges with both points of class 6.
2. **Anterior/posterior.** Each curve is split in two: if it is one connected curve, by the
   threshold loop (`_threshold_split`): drop the points of lowest z Laplace (``abLaplace``) one
   by one until the curve falls apart into pieces of which the second largest has more than a
   quarter of the remaining points; the two largest pieces are the two parts. Otherwise, or if
   the loop never splits it (``@uvc`` raises there), by the plane through the curve's point of
   lowest z Laplace, spanned by the direction to the mean of the LV base vertices and the
   curve's PCA normal (`_pca_split`), with one warning (rank 0) and ``info["junction_fallback"]``.
   The part on the anterior side (``antToPost = cross(baseToApex, leftToRight)``, from the base,
   the epicardial apex point and the LV/RV endocardia) is the anterior one.
3. **lap1**: +1 on the anterior, -1 on the posterior junction points (epicardial first, the
   later sets without the points of the earlier ones, ``setdiff``).
4. **The first zero surface**: the LV cells where lap1 changes sign (``< 0``), its largest
   point-connected component (``vtkConnectivityFilter``), cut at the apical line: the points of
   its cells with z Laplace <= 0.4 give a PCA plane; the epicardial apex point and the LV apex
   direction (``lvApexVec``, from `apicobasal`) projected into it give a line, and the points
   within 1.5 mean edge lengths of it are removed with their cells. The two largest remaining
   components are the septal and the free-wall part (septal: on the LV side, against
   ``leftToRight``).
5. **lap2**: 0 on the septal points with lap1 < 0, -π / +π on the free-wall points with lap1 < 0 /
   > 0.
6. **lap3** (inner junction) and **lap4** (outer junction): +1 on the LV endocardium where lap2
   lies between the means of lap2 on the posterior and the anterior endocardial (lap3) or
   epicardial (lap4) junction, on the RV septum, and (lap4) on the class-0 triangles; -1 on the
   rest of the LV surface but the base. The boundary faces (``vtkDataSetSurfaceFilter``) of the
   cells where lap3 (lap4) changes sign, with lap3 <= 0 (lap4 >= 0) on all their points, split
   by the sign of lap2, are ±π/2.5 (with the endocardial junction points) and ±π/2.
7. **φ**: the Laplace solution with the seven values (`VALUES`); a point in several sets takes
   the value of the set listed last in `VALUES` (``@uvc``'s ``setdiff`` chain).

8. **φ in the RV** (`phi_rv`, ``@uvc``'s "final Laplace solution in the RV"). The RV
   submesh's surface triangles of class 0 (the cut interface, classes as above; the RV surface
   has the same parent classes) give the interface points. Each takes the lap2 value of the
   *nearest vertex of the LV submesh* (``vtkMapPointIds`` is a nearest-point search: the RV
   interface is one cell layer from the LV's, so these are different vertices); ``lap2 >= 0`` is
   +π/2, ``lap2 <= 0`` is -π/2, as sets of whole triangles: the points of the interface triangles
   whose three points all have ``lap2 >= 0`` (``<= 0``), and a point in both sets (``lap2 == 0``
   all around it) is removed from both. The
   Laplace solution on the RV with these two sets is φ there. `split.fill` completes φ on the
   vertices outside the submesh of their side (the nearest vertex of the same side).

VTK semantics matched (vtkToolbox and VTK 9.1, as in the ``cardiac-octave`` image):
``vtkThreshold(..., 'points', ...)`` keeps a cell when *all* its points pass (VTK's default
``AllScalars``; vtkToolbox's ``vtkThreshold.cxx`` does not change it), with inclusive bounds
(``[a inf]``: value >= a, ``[-inf b]``: value <= b); ``vtkConnectivityFilter`` links cells that
share a point (all regions, ``ColorRegionsOn``); ``mode(RegionId)`` and the region sizes count
points; ``vtkFeatureEdges(s, 1, 0, 0)`` gives the edges of exactly one triangle;
``vtkDataSetSurfaceFilter`` on tetrahedra gives the faces of exactly one cell.

Deviations from ``@uvc``: where MATLAB breaks a tie between equally large regions by its region
id (which follows the cell order of the file), the region with the lowest canonical vertex id
wins; the PCA-plane fallback also when the threshold loop fails (``@uvc`` raises); the vertex at
the given apex has class 5 only if it is a mesh vertex (within `apicobasal.APEX_VERTEX_TOL`).

Parallel layout: everything between the solves runs on gathered data keyed by canonical vertex
ids (`parallel.canonical_ids`), on every rank alike: the LV surface triangles, the cells where a
solution changes sign, and the vertex values by canonical id. Only the Laplace solves differ
between partitions (Krylov tolerance); a vertex value that close to a threshold could change a
set (see the task report for the measured margins).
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
    mean_edge_length,
    nearest,
    num_dofs,
)
from ..solvers import laplace as _laplace
from ..surfaces import vertex_to_dof
from .apicobasal import APEX_VERTEX_TOL, _apex_nodes, _apex_vertices, _global_by_canon
from .inputs import UVCBoundaries
from .split import Split, _dirichlet_dofs, _facet_mask, _owned_facets

__all__ = ["APEX_LINE_BAND", "APEX_LINE_Z", "TOL", "VALUES", "phi_lv", "phi_rv"]

logger = logging.getLogger("cardiac_coordinates")

#: the threshold step of the junction split (``@uvc``'s ``cfg.tol``)
TOL = 1e-8
#: the apical part of the first zero surface: z Laplace at most this (``@uvc``)
APEX_LINE_Z = 0.4
#: the apical line removes points within this many mean edge lengths (``@uvc``)
APEX_LINE_BAND = 1.5
#: the boundary values of φ in the LV, in ``@uvc``'s order: a point in several sets takes the
#: value of the last one
VALUES: dict[str, float] = {
    "zero": 0.0,
    "plus_pi25": np.pi / 2.5,
    "plus_pi2": np.pi / 2,
    "plus_pi": np.pi,
    "minus_pi": -np.pi,
    "minus_pi2": -np.pi / 2,
    "minus_pi25": -np.pi / 2.5,
}

_CURVES = {"epi": "epicardial", "endo": "endocardial"}

#: Private switches of the paper-versus-``@uvc`` investigation (Task 10), not an interface. The
#: defaults are the port of ``@uvc``; the other values are alternatives under study:
#:
#: - ``tie``: the fallback's start among junction points of equal lowest z Laplace:
#:   ``"canonical"`` (lowest canonical id), ``"input"`` (lowest input index of the mesh,
#:   ``geometry.input_global_indices``), ``"geometry"`` (lowest local geometry node index: serial
#:   only, the vertex order of an exported ``heart.vtu``), ``"cell"`` / ``"cell_original"`` (the
#:   vertex in the lowest local / input cell: serial only), ``"centroid"``
#:   (the tied point nearest their centroid).
#: - ``junction_split``: ``"uvc"`` (threshold loop on one curve, else the PCA plane),
#:   ``"pca"`` (always the PCA plane), ``"pieces"`` (a curve of two or more pieces whose second
#:   largest has more than a quarter of the points is split into its two largest pieces).
#: - ``septal_cut``: the cut of the first zero surface, ``"pca_line"`` (``@uvc``) or
#:   ``"apex_band"`` (Bayer 2018 §2.6: at the apical boundary of z, Fig. 2A).
#: - ``junction_epi``: the non-endocardial +1 nodes of lap3/lap4, ``"uvc"`` (class 6, and the
#:   class-0 triangles for lap4) or ``"paper"`` (every LV surface node but base and LV endo with
#:   lap2 between the means of lap2 on the posterior and anterior junction of that solve).
#: - ``rv_split``: the RV ±π/2 sets, ``"lap2"`` (``@uvc``) or ``"apex"`` (Bayer 2018 §2.6:
#:   interface nodes anterior / posterior of the epicardial apex point along ``antToPost``).
#: - ``start``: ``{"epi": point, "endo": point}`` forces the fallback's start (nearest curve
#:   point), as `_pca_split`'s ``start``.
_SWITCHES: dict[str, Any] = {
    "tie": "canonical",
    "junction_split": "uvc",
    "septal_cut": "pca_line",
    "junction_epi": "uvc",
    "rv_split": "lap2",
    "start": None,
}
#: investigation: when a dict, `_rotational_lv` and `phi_rv` record intermediate data in it
_TRACE: dict[str, Any] | None = None


# --- VTK-filter equivalents on gathered cells (rows of canonical vertex ids) ------------------


def _components(cells: np.ndarray) -> list[np.ndarray]:
    """The point sets (sorted canonical ids) of the components of ``cells`` linked by shared
    points (``vtkConnectivityFilter``), the most points first, a tie to the lowest id."""
    cells = np.asarray(cells)
    if cells.size == 0:
        return []
    pts, inv = np.unique(cells, return_inverse=True)
    inv = inv.reshape(cells.shape)
    k = cells.shape[1]
    a = np.repeat(inv[:, :1], k - 1, axis=1).ravel()
    b = inv[:, 1:].ravel()
    n = pts.size
    graph = coo_matrix((np.ones(a.size), (a, b)), shape=(n, n))
    nc, lab = connected_components(graph, directed=False)
    sizes = np.bincount(lab, minlength=nc)
    first = np.full(nc, n)
    np.minimum.at(first, lab, np.arange(n))  # pts is sorted: the lowest id of each component
    return [pts[lab == r] for r in np.lexsort((first, -sizes))]


def _all_in(cells: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Cells all of whose points are flagged (``vtkThreshold`` on points). ``flags``: bool by
    canonical id."""
    return cells[np.all(flags[cells], axis=1)] if cells.size else cells


def _flags(n: int, ids: np.ndarray) -> np.ndarray:
    out = np.zeros(n, dtype=bool)
    out[np.asarray(ids, dtype=np.int64)] = True
    return out


def _single_faces(cells: np.ndarray, k: int) -> np.ndarray:
    """The sub-simplices with ``k`` points of exactly one of ``cells`` (rows sorted), sorted:
    the boundary edges of triangles (``vtkFeatureEdges`` boundary edges) or the boundary faces
    of tetrahedra (``vtkDataSetSurfaceFilter``)."""
    if cells.size == 0:
        return np.empty((0, k), dtype=np.int64)
    cells = np.sort(cells, axis=1)
    assert cells.shape[1] == k + 1
    subs = [np.delete(cells, j, axis=1) for j in range(k + 1)]
    faces, counts = np.unique(np.concatenate(subs), axis=0, return_counts=True)
    return faces[counts == 1]


def _pca_normal(x: np.ndarray) -> np.ndarray:
    """The last principal direction of the points ``x`` (MATLAB ``pca(x)(:, end)``, the sign as
    MATLAB: the largest component positive)."""
    if x.shape[0] < 3:
        raise ValueError("UVC rotational: fewer than 3 points for a PCA plane")
    _, _, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    v = vt[-1]
    return -v if v[np.argmax(np.abs(v))] < 0 else v


# --- junction split ----------------------------------------------------------------------------


def _threshold_split(
    edges: np.ndarray, ab: np.ndarray, tol: float = TOL
) -> tuple[np.ndarray, np.ndarray] | None:
    """``@uvc``'s threshold loop on one connected curve (edges by canonical id; ``ab``: the z
    Laplace by canonical id): the point sets of the two largest pieces, or None if the loop
    never splits the curve (where ``@uvc`` raises)."""
    levels = np.sort(ab[np.unique(edges)])
    kept = edges
    for k, level in enumerate(levels):
        kept = _all_in(kept, ab >= level + tol)
        pieces = _components(kept)
        if len(pieces) > 1 and pieces[1].size > sum(p.size for p in pieces) / 4:
            # @uvc: a break at the last level still counts as a failure (k == numel)
            return None if k == levels.size - 1 else (pieces[0], pieces[1])
    return None


def _pca_split(
    edges: np.ndarray,
    ab: np.ndarray,
    x: np.ndarray,
    base_point: np.ndarray,
    start: np.ndarray | None = None,
    order: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``@uvc``'s fallback: the curve's points on either side (inclusive) of the plane through its
    point of lowest z Laplace, normal to ``cross(apex - base_point, PCA normal)``; a part is the
    points of the edges wholly on its side.

    ``start`` (a point, for the tests) replaces the point of lowest z Laplace by the curve's point
    nearest to it: on the apex band the z Laplace is 0 at several points of the curve and ``@uvc``
    takes the first in its own point order, which we do not reproduce. ``order`` (investigation,
    `_SWITCHES` ``tie``): a key by canonical id that breaks the tie instead (lowest key wins)."""
    pts = np.unique(edges)
    if start is None and order is not None:
        tied = pts[ab[pts] == ab[pts].min()]
        apex = x[tied[np.argmin(order[tied])]]
    elif start is None:
        apex = x[pts[np.argmin(ab[pts])]]  # pts sorted: a tie to the lowest canonical id
    else:
        apex = x[pts[np.argmin(np.linalg.norm(x[pts] - np.asarray(start), axis=1))]]
    normal = np.cross(apex - base_point, _pca_normal(x[pts]))
    normal = normal / np.linalg.norm(normal)
    d = np.full(x.shape[0], np.nan)
    d[pts] = (x[pts] - apex) @ normal
    return np.unique(_all_in(edges, d <= 0.0)), np.unique(_all_in(edges, d >= 0.0))


# --- data on the LV submesh ---------------------------------------------------------------------


def _input_index_g(
    V: dolfinx.fem.FunctionSpace, canon: np.ndarray, geometry_order: bool = False
) -> np.ndarray:
    """The input index of every vertex (``geometry.input_global_indices``) by canonical id, on
    every rank (investigation: `_SWITCHES` ``tie``). Collective."""
    mesh = V.mesh
    tdim = mesh.topology.dim
    n_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    nv = V.dofmap.list.shape[1]
    idx = np.full(num_dofs(V), -1, dtype=np.int64)
    geo = np.asarray(mesh.geometry.dofmap)[:n_cells, :nv]
    inp = np.asarray(mesh.geometry.input_global_indices)
    if geometry_order:  # the local geometry node index (serial: the order of an exported vtu)
        inp = np.arange(inp.size)
    idx[V.dofmap.list[:n_cells]] = inp[geo]
    return _global_by_canon(V, canon, idx)


def _first_cell_g(V: dolfinx.fem.FunctionSpace, canon: np.ndarray, original: bool) -> np.ndarray:
    """The lowest cell index of the cells of every vertex by canonical id (investigation:
    `_SWITCHES` ``tie`` ``"cell"``: the local cell index, ``"cell_original"``: the index of the
    cell in the input; serial only: ghost cells and ranks are not reduced). Collective."""
    mesh = V.mesh
    tdim = mesh.topology.dim
    n_cells = mesh.topology.index_map(tdim).size_local
    key = np.arange(n_cells, dtype=np.int64)
    if original:
        key = np.asarray(mesh.topology.original_cell_index)[:n_cells].astype(np.int64)
    idx = np.full(num_dofs(V), np.iinfo(np.int64).max, dtype=np.int64)
    dofs = V.dofmap.list[:n_cells]
    np.minimum.at(idx, dofs.ravel(), np.repeat(key, dofs.shape[1]))
    return _global_by_canon(V, canon, idx)


def _lv_surface(lv: Submesh, canon_lv: np.ndarray) -> np.ndarray:
    """The boundary triangles of the LV submesh (``o.lv.sur``), gathered: rows of canonical ids,
    sorted rows, sorted. Collective."""
    mesh = lv.mesh
    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_connectivity(fdim, tdim)
    mesh.topology.create_connectivity(fdim, 0)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    facets = facets[facets < mesh.topology.index_map(fdim).size_local]
    f2v = mesh.topology.connectivity(fdim, 0).array.reshape(-1, 3)
    dofs = vertex_to_dof(lv.V)[f2v[facets]]
    keys = gather(mesh.comm, np.sort(canon_lv[dofs], axis=1).reshape(-1, 3).astype(np.int64))
    return keys[np.lexsort(keys.T[::-1])]


def _sign_change_cells(lv: Submesh, canon_lv: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The LV cells whose points are not all on one side of zero (``< 0`` against ``>= 0``, as
    ``@uvc``), gathered: rows of canonical ids, sorted. Collective."""
    tdim = lv.mesh.topology.dim
    n_owned = lv.mesh.topology.index_map(tdim).size_local
    cd = lv.V.dofmap.list[:n_owned]
    neg = np.asarray(values)[cd] < 0
    change = neg.any(axis=1) & ~neg.all(axis=1)
    keys = gather(lv.mesh.comm, np.sort(canon_lv[cd[change]], axis=1).reshape(-1, 4))
    return keys[np.lexsort(keys.T[::-1])].astype(np.int64)


def _lv_global(lv: Submesh, canon_lv: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """LV values of all ranks by canonical id (NaN off the LV), on every rank."""
    ns = lv.V.dofmap.index_map.size_local
    c = gather(lv.mesh.comm, canon_lv[:ns])
    v = gather(lv.mesh.comm, np.asarray(values, dtype=float)[:ns])
    out = np.full(n, np.nan)
    out[c] = v
    return out


def _solve(
    lv: Submesh,
    canon_lv: np.ndarray,
    conditions: list[tuple[float, np.ndarray]],
    petsc_options: dict | None,
    name: str,
) -> dolfinx.fem.Function:
    """Laplace on the LV submesh with (value, canonical ids) conditions (disjoint sets)."""
    bcs = [(np.flatnonzero(np.isin(canon_lv, ids)).astype(np.int32), v) for v, ids in conditions]
    return _laplace(lv.V, bcs, petsc_options, name=name)


@dataclass(frozen=True)
class _RotationalLV:
    """Everything `phi_lv` computes (the tests check the intermediate steps). Sets are sorted
    canonical vertex ids of the parent mesh."""

    phi: np.ndarray
    canon_lv: np.ndarray
    lap1: dolfinx.fem.Function
    lap2: dolfinx.fem.Function
    lap3: dolfinx.fem.Function
    lap4: dolfinx.fem.Function
    sets: dict[str, np.ndarray]
    lap1_sets: list[tuple[float, np.ndarray]]
    lap2_sets: list[tuple[float, np.ndarray]]
    lap3_sets: list[tuple[float, np.ndarray]]
    lap4_sets: list[tuple[float, np.ndarray]]
    junctions: dict[str, np.ndarray]
    ant_to_post: np.ndarray
    left_to_right: np.ndarray
    cls_g: np.ndarray  # the surface class of each parent vertex by canonical id (0: inside)
    x_g: np.ndarray  # the parent vertex coordinates by canonical id
    epi_apex: np.ndarray | None = None  # the epicardial LV-RV apex point


def _rotational_lv(
    split: Split,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    septum_facets: np.ndarray,
    z_laplace: dolfinx.fem.Function,
    apex: np.ndarray,
    petsc_options: dict | None,
    info: dict[str, Any] | None,
) -> _RotationalLV:
    V = split.nu.function_space
    mesh = V.mesh
    comm = mesh.comm
    lv = split.lv
    canon = canonical_ids(V)
    n = V.dofmap.index_map.size_global
    canon_lv = canon[lv.parent_dofs]
    h = mean_edge_length(mesh)
    apex = np.asarray(apex, dtype=float).reshape(3)

    # vertex classes of the parent mesh (@uvc's surface classes, 0 inside)
    base_tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
    base = _facet_mask(V, _owned_facets(mesh, ffun, base_tags))
    epi = _facet_mask(V, _owned_facets(mesh, ffun, [b.epi])) & ~base
    lv_d, sept_d, fw_d = _dirichlet_dofs(V, ffun, b, septum_facets)
    cls = np.zeros(base.size, dtype=np.int8)
    cls[sept_d] = 6
    cls[fw_d] = 4
    cls[lv_d] = 3
    cls[epi] = 2
    cls[base] = 1
    at_apex = np.linalg.norm(dof_coordinates(V) - apex, axis=1) < APEX_VERTEX_TOL * h
    cls[at_apex & (cls > 0)] = 5
    lv_endo = np.zeros(base.size, dtype=bool)
    lv_endo[lv_d] = True
    fw = np.zeros(base.size, dtype=bool)
    fw[fw_d] = True
    epi_apex, lv_apex, rv_apex, _ = _apex_vertices(V, canon, epi, lv_endo, fw, split, apex, h)

    cls_g = _global_by_canon(V, canon, cls)
    x_g = _global_by_canon(V, canon, dof_coordinates(V))
    ab_g = _global_by_canon(V, canon, z_laplace.x.array)

    # heart axes of @uvc: base -> apex, LV -> RV ("leftToRight") and anterior -> posterior
    base_to_apex = x_g[cls_g == 1].mean(axis=0) - epi_apex
    left_to_right = x_g[cls_g == 3].mean(axis=0) - x_g[cls_g == 4].mean(axis=0)
    ant_to_post = np.cross(base_to_apex, left_to_right)
    ant_to_post = ant_to_post / np.linalg.norm(ant_to_post)

    # 1. junction curves
    tris = _lv_surface(lv, canon_lv)
    sur = np.unique(tris)
    sur_cls = cls_g[sur]
    tri_cls = cls_g[tris].min(axis=1)
    junc = _single_faces(tris[tri_cls == 0], 2)
    if junc.size == 0:
        raise ValueError("UVC rotational: the LV submesh has no interface to the RV")
    if _TRACE is not None:  # investigation: class pairs of the interface boundary edges
        pairs, counts = np.unique(np.sort(cls_g[junc], axis=1), axis=0, return_counts=True)
        _TRACE["junction_edge_class_pairs"] = {
            f"{a}-{b}": int(c) for (a, b), c in zip(pairs.tolist(), counts)
        }
        _TRACE["interface_triangles"] = int(np.sum(tri_cls == 0))
        _TRACE["junction_edges"] = junc
        _TRACE["junction_edge_ab"] = ab_g[junc]
        _TRACE["junction_edge_cls"] = cls_g[junc]
        _TRACE["h"] = float(h)
    junc_mean = x_g[np.unique(junc)].mean(axis=0)
    # the fallback's base point: the LV base vertices (@uvc), or the whole base if the LV has none
    lv_base = sur[sur_cls == 1]
    base_point = x_g[lv_base if lv_base.size else cls_g == 1].mean(axis=0)

    # 2. anterior/posterior parts
    sw = _SWITCHES
    order = None
    if sw["tie"] in ("input", "geometry"):
        order = _input_index_g(V, canon, sw["tie"] == "geometry")
    elif sw["tie"] in ("cell", "cell_original"):
        order = _first_cell_g(V, canon, sw["tie"] == "cell_original")
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    fallback: dict[str, bool] = {}
    reasons: dict[str, str] = {}
    for curve, c in (("epi", 2), ("endo", 6)):
        edges = _all_in(junc, cls_g == c)
        pieces = _components(edges)
        if not pieces:
            raise ValueError(f"UVC rotational: no {_CURVES[curve]} junction curve")
        split_parts = None
        if _TRACE is not None:
            _TRACE[f"{curve}_curve"] = np.unique(edges)
            _TRACE[f"{curve}_curve_ab"] = ab_g[np.unique(edges)]
            _TRACE[f"{curve}_pieces"] = [
                (int(q.size), float(ab_g[q].min()), float(ab_g[q].max())) for q in pieces
            ]
        if sw["junction_split"] == "pca":
            reason = "forced (investigation)"
        elif len(pieces) == 1:
            split_parts = _threshold_split(edges, ab_g)
            reason = "the z Laplace threshold loop did not split it"
        else:
            reason = f"it is not one connected curve ({len(pieces)} pieces)"
            if (
                sw["junction_split"] == "pieces"
                and pieces[1].size > sum(q.size for q in pieces) / 4
            ):
                split_parts = (pieces[0], pieces[1])
        if split_parts is None:
            start = None if sw["start"] is None else sw["start"].get(curve)
            key = order
            if sw["tie"] == "centroid":
                pts_c = np.unique(edges)
                tied = pts_c[ab_g[pts_c] == ab_g[pts_c].min()]
                key = np.full(n, np.inf)
                key[tied] = np.linalg.norm(x_g[tied] - x_g[tied].mean(axis=0), axis=1)
            extra = {}  # investigation switches; none set: the plain call of the production path
            if start is not None:
                extra["start"] = start
            if key is not None:
                extra["order"] = key
            split_parts = _pca_split(edges, ab_g, x_g, base_point, **extra)
            if _TRACE is not None:
                pts_c = np.unique(edges)
                _TRACE[f"{curve}_tied"] = pts_c[ab_g[pts_c] == ab_g[pts_c].min()]
            reasons[curve] = reason
            if comm.rank == 0:
                logger.warning(
                    "UVC rotational: using the fallback (PCA plane) to split the %s junction "
                    "curve: %s",
                    _CURVES[curve],
                    reason,
                )
        fallback[curve] = curve in reasons
        ant, post = split_parts
        if (x_g[ant].mean(axis=0) - junc_mean) @ ant_to_post > 0:
            ant, post = post, ant
        parts[curve] = (ant, post)
    if info is not None:
        info["junction_fallback"] = fallback
        if reasons:
            info["junction_fallback_reason"] = reasons
    epi_ant, epi_post = parts["epi"]
    endo_ant, endo_post = parts["endo"]

    # 3. lap1
    a = epi_ant
    p = np.setdiff1d(epi_post, a)
    ea = np.setdiff1d(endo_ant, np.union1d(a, p))
    ep = np.setdiff1d(endo_post, np.union1d(np.union1d(a, p), ea))
    lap1_sets = [(1.0, np.union1d(a, ea)), (-1.0, np.union1d(p, ep))]
    lap1 = _solve(lv, canon_lv, lap1_sets, petsc_options, "phi_lap1")
    lap1_g = _lv_global(lv, canon_lv, lap1.x.array, n)

    # 4. the first zero surface, cut at the apical line into septal and free-wall parts
    cells = _sign_change_cells(lv, canon_lv, lap1.x.array)
    pieces = _components(cells)
    if not pieces:
        raise ValueError("UVC rotational: the first Laplace solution does not change sign")
    if _TRACE is not None:
        _TRACE["zero_pieces"] = [
            (int(q.size), float(ab_g[q].min()), float(ab_g[q].max())) for q in pieces
        ]
    cells = _all_in(cells, _flags(n, pieces[0]))
    if sw["septal_cut"] == "apex_band":
        # Bayer 2018 §2.6: divided "at the LV-RV apical boundary shown in Fig. 2A" (z's apex nodes)
        band = _apex_nodes(x_g, epi_apex, lv_apex, h) | _apex_nodes(x_g, epi_apex, rv_apex, h)
        on_line = band & (cls_g != 1)
    else:
        apical = np.unique(_all_in(cells, ab_g <= APEX_LINE_Z))
        normal = _pca_normal(x_g[apical])
        proj = np.outer(normal, normal)
        lv_apex_vec = lv_apex - epi_apex
        apex_vec = lv_apex_vec - lv_apex_vec @ proj
        q = x_g[apical] - (x_g[apical] - epi_apex) @ proj
        d = np.linalg.norm(np.cross(q - epi_apex, apex_vec), axis=1) / np.linalg.norm(apex_vec)
        on_line = _flags(n, apical[d < APEX_LINE_BAND * h])
    if _TRACE is not None:
        _TRACE["zero_surface_points"] = np.unique(cells)
        _TRACE["cut_points"] = np.intersect1d(np.unique(cells), np.flatnonzero(on_line))
    cells = cells[~np.any(on_line[cells], axis=1)]
    pieces = _components(cells)
    if len(pieces) < 2:
        raise ValueError(
            "UVC rotational: the apical line does not cut the first zero surface in two"
        )
    sept, free = pieces[0], pieces[1]
    if (x_g[sept].mean(axis=0) - x_g[np.unique(cells)].mean(axis=0)) @ left_to_right > 0:
        sept, free = free, sept
    ids_zero = sept[lap1_g[sept] < 0]
    ids_minus_pi = free[lap1_g[free] < 0]
    ids_plus_pi = free[lap1_g[free] > 0]

    # 5. lap2
    lap2_sets = [(0.0, ids_zero), (-np.pi, ids_minus_pi), (np.pi, ids_plus_pi)]
    lap2 = _solve(lv, canon_lv, lap2_sets, petsc_options, "phi_lap2")
    lap2_g = _lv_global(lv, canon_lv, lap2.x.array, n)

    # 6. lap3 and lap4, the +-pi/2.5 and +-pi/2 surfaces
    c3 = sur[sur_cls == 3]
    c6 = sur[sur_cls == 6]
    not_base = sur[sur_cls != 1]
    interface = np.unique(tris[tri_cls == 0])

    outer = sur[(sur_cls != 1) & (sur_cls != 3)]

    def plus_minus(ant: np.ndarray, post: np.ndarray, extra: list[np.ndarray]):
        lo, hi = lap2_g[post].mean(), lap2_g[ant].mean()
        band = c3[(lap2_g[c3] > lo) & (lap2_g[c3] < hi)]
        if sw["junction_epi"] == "paper":
            epi_band = outer[(lap2_g[outer] > lo) & (lap2_g[outer] < hi)]
            plus = np.unique(np.concatenate([band, epi_band]))
            if _TRACE is not None:
                uvc_plus = np.unique(np.concatenate([c6, *extra]))
                _TRACE.setdefault("junction_epi", []).append(
                    (epi_band.size, uvc_plus.size, np.setxor1d(epi_band, uvc_plus).size)
                )
        else:
            plus = np.unique(np.concatenate([band, c6, *extra]))
        return [(1.0, plus), (-1.0, np.setdiff1d(not_base, plus))]

    def surface(lap: dolfinx.fem.Function, flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        faces = _single_faces(_sign_change_cells(lv, canon_lv, lap.x.array), 3)
        faces = _all_in(faces, flags)
        return (
            np.unique(_all_in(faces, lap2_g <= 0.0)),
            np.unique(_all_in(faces, lap2_g >= 0.0)),
        )

    lap3_sets = plus_minus(endo_ant, endo_post, [])
    lap3 = _solve(lv, canon_lv, lap3_sets, petsc_options, "phi_lap3")
    minus25, plus25 = surface(lap3, _lv_global(lv, canon_lv, lap3.x.array, n) <= 0.0)
    ids_minus_pi25 = np.union1d(minus25, endo_post)
    ids_plus_pi25 = np.union1d(plus25, endo_ant)

    lap4_sets = plus_minus(epi_ant, epi_post, [interface])
    lap4 = _solve(lv, canon_lv, lap4_sets, petsc_options, "phi_lap4")
    ids_minus_pi2, ids_plus_pi2 = surface(lap4, _lv_global(lv, canon_lv, lap4.x.array, n) >= 0.0)

    # 7. phi: the seven values, a point in several sets in the last one
    raw = {
        "zero": ids_zero,
        "plus_pi25": ids_plus_pi25,
        "plus_pi2": ids_plus_pi2,
        "plus_pi": ids_plus_pi,
        "minus_pi": ids_minus_pi,
        "minus_pi2": ids_minus_pi2,
        "minus_pi25": ids_minus_pi25,
    }
    names = list(VALUES)
    sets = {
        k: np.setdiff1d(
            raw[k], np.concatenate([raw[j] for j in names[i + 1 :]] + [np.empty(0, np.int64)])
        ).astype(np.int64)
        for i, k in enumerate(names)
    }
    phi = _solve(lv, canon_lv, [(VALUES[k], sets[k]) for k in names], petsc_options, "phi_lv")
    return _RotationalLV(
        phi=phi.x.array.copy(),
        canon_lv=canon_lv,
        lap1=lap1,
        lap2=lap2,
        lap3=lap3,
        lap4=lap4,
        sets=sets,
        lap1_sets=lap1_sets,
        lap2_sets=lap2_sets,
        lap3_sets=lap3_sets,
        lap4_sets=lap4_sets,
        junctions={
            "epi_ant": epi_ant,
            "epi_post": epi_post,
            "endo_ant": endo_ant,
            "endo_post": endo_post,
        },
        ant_to_post=ant_to_post,
        left_to_right=left_to_right,
        cls_g=cls_g,
        x_g=x_g,
        epi_apex=epi_apex,
    )


def _rv_interface_sets(tris: np.ndarray, lap2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points of the RV interface triangles (rows of canonical ids) that are +π/2 and -π/2:
    ``vtkThreshold(..., 'points', 'lap2', [0 inf])`` keeps a triangle when *all* its points have
    ``lap2 >= 0`` (``[-inf 0]``: ``<= 0``), and the points of the kept triangles are the set; a
    point in both sets (all around ``lap2 == 0``) is in neither. ``lap2``: by canonical id (NaN
    where not given). Sorted int64 arrays."""
    plus = np.unique(_all_in(tris, lap2 >= 0.0)).astype(np.int64)
    minus = np.unique(_all_in(tris, lap2 <= 0.0)).astype(np.int64)
    both = np.intersect1d(plus, minus)
    return np.setdiff1d(plus, both), np.setdiff1d(minus, both)


def phi_rv(
    split: Split,
    lv: _RotationalLV,
    petsc_options: dict | None = None,
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """φ in the RV: values per local dof of ``split.rv.V`` (owned and ghost), see the module
    docstring; `split.fill` puts them on the whole mesh. ``lv``: what `_rotational_lv` returned
    (the LV lap2 and the surface classes). Collective.

    ``info`` (if given) gets ``"rv_interface_points"`` (the points of the class-0 triangles),
    ``"rv_interface_plus"`` and ``"rv_interface_minus"`` (the numbers of +π/2 and -π/2 vertices;
    the others are free) and
    ``"rv_interface_lap2_distance"`` (the largest distance from an RV interface point to the LV
    vertex it took lap2 from, in mean edge lengths).

    Raises
    ------
    ValueError
        When the RV submesh has no surface triangle of class 0 (on every rank: decided on
        gathered data).
    """
    V = split.nu.function_space
    comm = V.mesh.comm
    rv = split.rv
    canon = canonical_ids(V)
    n = V.dofmap.index_map.size_global
    canon_rv = canon[rv.parent_dofs]
    h = mean_edge_length(V.mesh)

    tris = _lv_surface(rv, canon_rv)
    tri_cls = lv.cls_g[tris].min(axis=1)
    tris0 = tris[tri_cls == 0]
    pts = np.unique(tris0)
    if pts.size == 0:
        raise ValueError("UVC rotational: the RV submesh has no interface to the LV")
    # lap2 of the nearest LV vertex (canonical order, ties to the lowest id)
    ns = split.lv.V.dofmap.index_map.size_local
    lv_ids = np.sort(gather(comm, lv.canon_lv[:ns]))
    lap2 = _lv_global(split.lv, lv.canon_lv, lv.lap2.x.array, n)
    j = nearest(lv.x_g[lv_ids], lv.x_g[pts])
    src = lv_ids[j]
    dist = np.linalg.norm(lv.x_g[src] - lv.x_g[pts], axis=1)
    lap2_pts = np.full(n, np.nan)
    lap2_pts[pts] = lap2[src]
    plus, minus = _rv_interface_sets(tris0, lap2_pts)
    if _SWITCHES["rv_split"] == "apex":  # Bayer 2018 §2.6: anterior / posterior of the apex
        s = (lv.x_g[pts] - lv.epi_apex) @ lv.ant_to_post
        plus_p, minus_p = pts[s < 0], pts[s > 0]
        if _TRACE is not None:
            _TRACE["rv_split"] = (
                plus.size,
                minus.size,
                plus_p.size,
                minus_p.size,
                np.setxor1d(plus, plus_p).size,
            )
        plus, minus = plus_p.astype(np.int64), minus_p.astype(np.int64)
    sets = [(np.pi / 2, plus), (-np.pi / 2, minus)]
    phi = _solve(rv, canon_rv, sets, petsc_options, "phi_rv")
    if info is not None:
        info["rv_interface_plus"] = int(plus.size)
        info["rv_interface_minus"] = int(minus.size)
        info["rv_interface_points"] = int(pts.size)
        info["rv_interface_lap2_distance"] = float(dist.max() / h)
    return phi.x.array.copy()


def phi_lv(
    split: Split,
    ffun: dolfinx.mesh.MeshTags,
    b: UVCBoundaries,
    septum_facets: np.ndarray,
    z_laplace: dolfinx.fem.Function,
    apex: np.ndarray,
    petsc_options: dict | None = None,
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """φ in the LV: values per local dof of ``split.lv.V`` (owned and ghost), see the module
    docstring; `split.fill` puts them on the whole mesh. Collective.

    ``septum_facets``: the owned local facets of the RV septum (`septum.rv_septum`).
    ``z_laplace``: the Laplace solution of z (the second value of `apicobasal.z`). ``apex``: the
    apex point given to `apicobasal.z` (3,).

    ``info`` (if given) gets ``"junction_fallback"`` (``{"epi": bool, "endo": bool}``: whether the
    curve was split by the PCA-plane fallback) and, for those, ``"junction_fallback_reason"``.

    Raises
    ------
    ValueError
        When the LV has no interface to the RV, a junction curve is missing, the first Laplace
        solution does not change sign, or the apical line does not cut its zero surface in two
        (on every rank: decided on gathered data).
    """
    r = _rotational_lv(split, ffun, b, septum_facets, z_laplace, apex, petsc_options, info)
    return r.phi
