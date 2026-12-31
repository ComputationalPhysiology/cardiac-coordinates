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
2. **Anterior/posterior.** Each curve is split in two. One connected curve: the threshold loop
   (`_threshold_split`): drop the points of lowest z Laplace (``abLaplace``) one by one until
   the curve falls apart into pieces of which the second largest has more than a quarter of the
   remaining points; the two largest pieces are the two parts (``"threshold"``). A curve in
   several pieces (``@uvc`` always takes the fallback then): if exactly two of them are large
   (each more than a quarter of the curve's points: typically the apex vertex, class 5, cuts the
   curve into its anterior and posterior half) and the gap between them is at the apex
   (`_gap_at_apex`), they are the two parts (``"pieces"``, free of any tie, `_two_pieces`).
   Otherwise, or if the threshold loop never splits the curve (``@uvc`` raises there), by the plane
   through the curve's point of lowest z Laplace, spanned
   by the direction to the mean of the LV base vertices and the curve's PCA normal (``"pca"``,
   `_pca_split`, ``@uvc``'s fallback), with one warning (rank 0) and ``info["junction_fallback"]``.
   The part on the anterior side (``antToPost = cross(baseToApex, leftToRight)``, from the base,
   the epicardial apex point and the LV/RV endocardia) is the anterior one.
3. **lap1**: +1 on the anterior, -1 on the posterior junction points (epicardial first, the
   later sets without the points of the earlier ones, ``setdiff``).
4. **The first zero surface**: the LV cells where lap1 changes sign (``< 0``), its largest
   point-connected component (``vtkConnectivityFilter``; both components if it is already in two
   large ones that reach the apex, `_main_surface`), cut at the apical line: the points of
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

Deviations from ``@uvc``: a junction curve in two large pieces is split into them instead of by
the PCA plane (`_two_pieces`; docs/differences.md); where MATLAB breaks a tie between equally
large regions by its region id (which follows the cell order of the file), the region with the
lowest canonical vertex id wins; the PCA-plane fallback also when the threshold loop fails
(``@uvc`` raises); the vertex at the given apex has class 5 only if it is a mesh vertex (within
`apicobasal.APEX_VERTEX_TOL`).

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

import basix
import dolfinx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..cells import is_hex
from ..parallel import Submesh, canonical_ids, dof_coordinates, gather, mean_edge_length, nearest
from ..solvers import laplace as _laplace
from ..surfaces import facet_dofs, vertex_to_dof
from .apicobasal import APEX_VERTEX_TOL, _apex_vertices, _global_by_canon
from .inputs import UVCBoundaries
from .split import Split, _dirichlet_dofs, _facet_mask, _owned_facets

__all__ = ["APEX_LINE_BAND", "APEX_LINE_Z", "LAP2_ZERO_RTOL", "TOL", "VALUES", "phi_lv", "phi_rv"]

logger = logging.getLogger("cardiac_coordinates")

#: the threshold step of the junction split (``@uvc``'s ``cfg.tol``)
TOL = 1e-8
#: lap2 within this fraction of its largest magnitude is 0 when the RV interface takes its sign
#: (`_rv_interface_sets`): its sign there is solver noise that depends on the partition (the solves
#: stop at ``ksp_rtol`` 1e-10; CHD3568301 has an LV vertex with lap2 -1.0e-12 on 1 rank and
#: +2.4e-12 on 4, and lap2 differs by up to 8.8e-10 between them on the interface)
LAP2_ZERO_RTOL = 1e-8
#: the apical part of the first zero surface: z Laplace at most this (``@uvc``)
APEX_LINE_Z = 0.4
#: the gap between the two large pieces of a junction curve is at the apex when the z Laplace of
#: both gap ends is within this fraction of the curve's z Laplace range above its lowest value
#: (`_gap_at_apex`). Measured 2026-12-02 (position of the higher gap end in that range): 0.0 on
#: the UKB mean shape at 3 mm and on CHD0033401, CHD4918401 and CHD5287101 (the apex vertex is on
#: the curve), 0.25 and 0.28 on biv_fine (a coarse mesh: one edge is 0.2 of z, the gap is one edge
#: wide). 0.4 is ``@uvc``'s `APEX_LINE_Z` for "apical" and keeps 0.12 above the highest measured;
#: 0.1 would send biv_fine to the PCA plane.
GAP_AT_APEX = 0.4
#: a first zero surface in two halves is used only if both, and the whole epicardial junction curve,
#: have a z Laplace at most this (`_main_surface`). Measured 2026-12-31 on the UKB mean shape: 0.0
#: for all three on the 3 mm meshes with such a surface; the highest of the three is 0.24 or more on
#: all such meshes of 4 mm and coarser, where φ is off by more than 0.5 on 16 to 50 % of the
#: vertices.
AT_APEX_Z = 0.02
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


# hexahedron faces (basix, tensor order a, b, c, d) in cyclic order a, b, d, c
_HEX_FACES_CYCLIC = np.array(basix.topology(basix.CellType.hexahedron)[2])[:, [0, 1, 3, 2]]


def _canonical_quads(cyclic: np.ndarray) -> np.ndarray:
    """Quads (m, 4) given in cyclic order, in canonical cyclic form: rotated so that the smallest
    id comes first, and turned so that the smaller of its two neighbours comes second. Rows sorted.
    (A sorted row would lose which pairs are edges.)"""
    q = np.asarray(cyclic, dtype=np.int64)
    if q.size == 0:
        return q.reshape(0, 4)
    first = q.argmin(axis=1)
    q = np.take_along_axis(q, (first[:, None] + np.arange(4)) % 4, axis=1)
    turn = q[:, 1] > q[:, 3]
    q[turn] = q[turn][:, [0, 3, 2, 1]]
    return q[np.lexsort(q.T[::-1])]


def _single_faces(cells: np.ndarray, k: int) -> np.ndarray:
    """The faces with ``k`` points (``k`` 2: edges, 3: faces) of exactly one of ``cells``, sorted:
    the boundary edges of triangles or quads (``vtkFeatureEdges`` boundary edges) or the boundary
    faces of tetrahedra or hexahedra (``vtkDataSetSurfaceFilter``). Simplices: sub-simplices with
    sorted rows. Quads (canonical cyclic form, `_canonical_quads`): their 4 sides, sorted pairs.
    Hexahedra (vertices in reference order): their quad faces, in canonical cyclic form."""
    width = cells.shape[1] if cells.ndim == 2 else k + 1
    if width == 8 and k == 3:  # hexahedra -> quads
        if cells.size == 0:
            return np.empty((0, 4), dtype=np.int64)
        quads = _canonical_quads(np.asarray(cells)[:, _HEX_FACES_CYCLIC].reshape(-1, 4))
        faces, counts = np.unique(quads, axis=0, return_counts=True)
        return faces[counts == 1]
    if width == 4 and k == 2:  # quads -> edges
        if cells.size == 0:
            return np.empty((0, 2), dtype=np.int64)
        c = np.asarray(cells)
        sides = np.sort(np.concatenate([c[:, [j, (j + 1) % 4]] for j in range(4)]), axis=1)
        faces, counts = np.unique(sides, axis=0, return_counts=True)
        return faces[counts == 1]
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


def _two_pieces(pieces: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    """The two parts of a curve in several ``pieces`` (`_components`: the largest first) when
    exactly two of them are large, each with more than a quarter of the curve's points (the
    threshold loop's rule for a second piece), else None."""
    total = sum(p.size for p in pieces)
    large = [p for p in pieces if p.size > total / 4]
    return (large[0], large[1]) if len(large) == 2 else None


def _main_surface(pieces: list[np.ndarray], ab: np.ndarray, junction: np.ndarray) -> np.ndarray:
    """The points of the first zero surface in ``pieces`` (`_components`: the largest first): the
    largest piece (``@uvc``), or both when exactly two are large (`_two_pieces`) and both, and the
    epicardial ``junction`` curve, reach the apex (z Laplace ``ab`` at most `AT_APEX_Z`). On some
    meshes the septal and the free-wall part do not touch at the apex, so the surface is in two
    before the apical line cuts it. On a mesh that is too coarse it is in two because it stops short
    of the apex; the largest piece alone then fails at the apical line, as in ``@uvc``."""
    two = _two_pieces(pieces)
    if two is None or max(ab[p].min() for p in (*two, junction)) > AT_APEX_Z:
        return pieces[0]
    return np.union1d(*two)


def _gap_ends(
    pieces: list[np.ndarray], ab: np.ndarray, x: np.ndarray
) -> tuple[float, float, float]:
    """The z Laplace of the two points of the two largest ``pieces`` that are nearest to each other
    across the gap (ties to the lowest canonical ids; ``ab`` and ``x`` by canonical id), and the
    position of the higher one in the curve's z Laplace range (0: the curve's lowest value)."""
    from scipy.spatial import cKDTree

    a, b = pieces[0], pieces[1]
    d, j = cKDTree(x[b]).query(x[a])
    i = int(np.argmin(d))  # the first minimum: the lowest canonical id of the points nearest
    ea, eb = float(ab[a[i]]), float(ab[b[j[i]]])
    allp = np.concatenate(pieces)
    lo, hi = float(ab[allp].min()), float(ab[allp].max())
    return ea, eb, (max(ea, eb) - lo) / (hi - lo) if hi > lo else 0.0


def _gap_at_apex(pieces: list[np.ndarray], ab: np.ndarray, x: np.ndarray) -> bool:
    """Whether the gap between the two largest pieces lies at the apex: both gap ends have a z
    Laplace within `GAP_AT_APEX` of the curve's range above its lowest value (the apex vertex,
    class 5, cuts the curve where the z Laplace is lowest; a gap elsewhere is a break of the
    curve for another reason and the pieces are not the anterior and posterior half)."""
    return _gap_ends(pieces, ab, x)[2] <= GAP_AT_APEX


def _pca_split(
    edges: np.ndarray,
    ab: np.ndarray,
    x: np.ndarray,
    base_point: np.ndarray,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``@uvc``'s fallback: the curve's points on either side (inclusive) of the plane through its
    point of lowest z Laplace, normal to ``cross(apex - base_point, PCA normal)``; a part is the
    points of the edges wholly on its side.

    ``start`` (a point, for the tests) replaces the point of lowest z Laplace by the curve's point
    nearest to it: on the apex band the z Laplace is 0 at several points of the curve and ``@uvc``
    takes the first in its own point order, which we do not reproduce."""
    pts = np.unique(edges)
    if start is None:
        apex = x[pts[np.argmin(ab[pts])]]  # pts sorted: a tie to the lowest canonical id
    else:
        apex = x[pts[np.argmin(np.linalg.norm(x[pts] - np.asarray(start), axis=1))]]
    normal = np.cross(apex - base_point, _pca_normal(x[pts]))
    normal = normal / np.linalg.norm(normal)
    d = np.full(x.shape[0], np.nan)
    d[pts] = (x[pts] - apex) @ normal
    return np.unique(_all_in(edges, d <= 0.0)), np.unique(_all_in(edges, d >= 0.0))


# --- data on the LV submesh ---------------------------------------------------------------------


def _lv_surface(lv: Submesh, canon_lv: np.ndarray) -> np.ndarray:
    """The boundary triangles of the LV submesh (``o.lv.sur``), gathered: rows of canonical ids,
    sorted rows, sorted. Collective. On hexahedra its quads, in canonical cyclic form
    (`_canonical_quads`)."""
    mesh = lv.mesh
    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_connectivity(fdim, tdim)
    mesh.topology.create_connectivity(fdim, 0)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    facets = facets[facets < mesh.topology.index_map(fdim).size_local]
    if is_hex(mesh):
        dofs = facet_dofs(lv.V, facets)[:, [0, 1, 3, 2]]  # tensor order -> cyclic
        keys = gather(mesh.comm, canon_lv[dofs].reshape(-1, 4).astype(np.int64))
        return _canonical_quads(keys)
    f2v = mesh.topology.connectivity(fdim, 0).array.reshape(-1, 3)
    dofs = vertex_to_dof(lv.V)[f2v[facets]]
    keys = gather(mesh.comm, np.sort(canon_lv[dofs], axis=1).reshape(-1, 3).astype(np.int64))
    return keys[np.lexsort(keys.T[::-1])]


def _sign_change_cells(lv: Submesh, canon_lv: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The LV cells whose points are not all on one side of zero (``< 0`` against ``>= 0``, as
    ``@uvc``), gathered: rows of canonical ids, sorted. Collective. Tetrahedra: sorted rows;
    hexahedra: the reference vertex order (their faces need it, `_single_faces`)."""
    tdim = lv.mesh.topology.dim
    n_owned = lv.mesh.topology.index_map(tdim).size_local
    cd = lv.V.dofmap.list[:n_owned]
    neg = np.asarray(values)[cd] < 0
    change = neg.any(axis=1) & ~neg.all(axis=1)
    w = cd.shape[1]
    rows = canon_lv[cd[change]]
    if w == 4:
        rows = np.sort(rows, axis=1)
    keys = gather(lv.mesh.comm, rows.reshape(-1, w))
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
    epi_apex, lv_apex, _, _ = _apex_vertices(V, canon, epi, lv_endo, fw, split, apex, h)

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
    junc_mean = x_g[np.unique(junc)].mean(axis=0)
    # the fallback's base point: the LV base vertices (@uvc), or the whole base if the LV has none
    lv_base = sur[sur_cls == 1]
    base_point = x_g[lv_base if lv_base.size else cls_g == 1].mean(axis=0)

    # 2. anterior/posterior parts
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    fallback: dict[str, bool] = {}
    reasons: dict[str, str] = {}
    methods: dict[str, str] = {}
    gap_reasons: dict[str, str] = {}
    for curve, c in (("epi", 2), ("endo", 6)):
        edges = _all_in(junc, cls_g == c)
        pieces = _components(edges)
        if not pieces:
            raise ValueError(f"UVC rotational: no {_CURVES[curve]} junction curve")
        split_parts = None
        method = "threshold"
        if len(pieces) == 1:
            split_parts = _threshold_split(edges, ab_g)
            reason = "the z Laplace threshold loop did not split it"
        else:
            reason = f"it is not one connected curve ({len(pieces)} pieces)"
            split_parts = _two_pieces(pieces)
            method = "pieces"
            if split_parts is not None and not _gap_at_apex(pieces, ab_g, x_g):
                split_parts = None
                reason = "the gap between its two large pieces is not at the apex"
                gap_reasons[curve] = "pieces_gap_not_at_apex"
        if split_parts is None:
            method = "pca"
            split_parts = _pca_split(edges, ab_g, x_g, base_point)
            reasons[curve] = reason
            if comm.rank == 0:
                logger.warning(
                    "UVC rotational: using the fallback (PCA plane) to split the %s junction "
                    "curve: %s",
                    _CURVES[curve],
                    reason,
                )
        fallback[curve] = method == "pca"
        methods[curve] = method
        ant, post = split_parts
        if (x_g[ant].mean(axis=0) - junc_mean) @ ant_to_post > 0:
            ant, post = post, ant
        parts[curve] = (ant, post)
    if info is not None:
        info["junction_fallback"] = fallback
        info["junction_split"] = methods
        if reasons:
            info["junction_fallback_reason"] = reasons
        if gap_reasons:
            info["junction_split_reason"] = gap_reasons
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
    # the whole curve: the split into its parts removes the points at the apex
    epi_curve = np.unique(_all_in(junc, cls_g == 2))
    cells = _all_in(cells, _flags(n, _main_surface(pieces, ab_g, epi_curve)))
    apical = np.unique(_all_in(cells, ab_g <= APEX_LINE_Z))
    normal = _pca_normal(x_g[apical])
    proj = np.outer(normal, normal)
    lv_apex_vec = lv_apex - epi_apex
    apex_vec = lv_apex_vec - lv_apex_vec @ proj
    q = x_g[apical] - (x_g[apical] - epi_apex) @ proj
    d = np.linalg.norm(np.cross(q - epi_apex, apex_vec), axis=1) / np.linalg.norm(apex_vec)
    on_line = _flags(n, apical[d < APEX_LINE_BAND * h])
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

    def plus_minus(ant: np.ndarray, post: np.ndarray, extra: list[np.ndarray]):
        lo, hi = lap2_g[post].mean(), lap2_g[ant].mean()
        band = c3[(lap2_g[c3] > lo) & (lap2_g[c3] < hi)]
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
    )


def _rv_interface_sets(tris: np.ndarray, lap2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points of the RV interface triangles (rows of canonical ids) that are +π/2 and -π/2:
    ``vtkThreshold(..., 'points', 'lap2', [0 inf])`` keeps a triangle when *all* its points have
    ``lap2 >= 0`` (``[-inf 0]``: ``<= 0``), and the points of the kept triangles are the set; a
    point in both sets (all around ``lap2 == 0``) is in neither. ``lap2``: by canonical id (NaN
    where not given); values within `LAP2_ZERO_RTOL` of its largest magnitude are taken as 0, so
    that the sets do not depend on the partition. Sorted int64 arrays."""
    given = lap2[np.isfinite(lap2)]
    if given.size:
        lap2 = np.where(np.abs(lap2) <= LAP2_ZERO_RTOL * np.abs(given).max(), 0.0, lap2)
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

    ``info`` (if given) gets ``"junction_split"`` (``{"epi": ..., "endo": ...}``: how each curve
    was split, ``"threshold"``, ``"pieces"`` or ``"pca"``), ``"junction_fallback"`` (whether it
    was the PCA-plane fallback, the only one that warns), for those ``"junction_fallback_reason"``
    and, for a curve of two large pieces whose gap is not at the apex,
    ``"junction_split_reason"`` (``"pieces_gap_not_at_apex"``).

    Raises
    ------
    ValueError
        When the LV has no interface to the RV, a junction curve is missing, the first Laplace
        solution does not change sign, or the apical line does not cut its zero surface in two
        (on every rank: decided on gathered data).
    """
    r = _rotational_lv(split, ffun, b, septum_facets, z_laplace, apex, petsc_options, info)
    return r.phi
