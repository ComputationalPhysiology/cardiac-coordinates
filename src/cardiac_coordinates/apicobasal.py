# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), computeApicobasal.m,
# functions/secant.m and functions/baryInterpMat.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
"""Apicobasal coordinate ``ab`` (Cobiveco): the normalised distance travelled from the apex (0) to
the base (1).

As ``computeApicobasal.m``: isosurfaces of ``tm`` at 10 values; on each of their connected parts
the apex point (minimum of the apicobasal Laplace solution) and the contour lines of ``rtSin`` and
``rtCos`` (48 lines through the apex, cut there into 96 halves); short lines dropped; each line
smoothed by a cubic smoothing spline from the apex and resampled at 100 points carrying the
normalised arc length; then the Laplacian extrapolation of these values to the mesh vertices,

    minimise |M ab - ab_curves|^2 + eta |E ab - 1|^2 + lambda |L ab|^2,

with ``lambda`` found by the secant method so that the rms misfit at the curve points equals
``ab_extrap_smooth / 100``.

Parallel layout: each rank contours its owned cells; the pieces are gathered and merged by their
edge keys, so every rank holds the same surfaces. The curve processing is repeated on every rank
(the splines are split over the ranks and gathered). The extrapolation is a distributed PETSc
system.

Partition independence: given the same input fields, everything before the PETSc solves has the
same bits on any number of ranks. The edges are keyed and oriented by canonical vertex ids (the
order of the exact coordinates, `parallel.canonical_ids`), not by global dof numbers; points come
from the exact coordinates (`parallel.dof_coordinates`); a curve point is located in a cell chosen
by its centroid, not by rank or local order (`_locate`); and the sums that set the spline misfit,
the mean edge length and the misfit of the lambda search are exact (`parallel.exact_sum`). Only
the parallel PETSc products and solves remain (last bits).

Without petsc4py (`linalg.HAS_PETSC` False) the extrapolation matrices are built with scipy and
the lambda search runs on rank 0 with direct solves (scipy SuperLU); the result is broadcast. This
is correct under MPI, but the extrapolation is then serial.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np
import scipy.sparse
import ufl
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from . import linalg
from .axes import HeartAxes
from .cells import is_hex
from .contours import connected_components, isolines, isosurface, merge
from .markers import Boundaries
from .parallel import (
    canonical_ids,
    dof_coordinates,
    exact_sum,
    gather,
    global_dofs,
    mean_edge_length,
    num_dofs,
)
from .rotational import Rotational
from .solvers import SolveError, retry_petsc_options, solve_with_retry
from .transmural import Transmural
from .transventricular import boundary_dofs
from .virtual import VirtualTets, virtual_tets

if linalg.HAS_PETSC:
    from petsc4py import PETSc

    import dolfinx.fem.petsc

    _SAME: Any = PETSc.Mat.Structure.SAME_NONZERO_PATTERN
    _SUBSET: Any = PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN
    #: the errors that make the lambda search fall back to the initial lambda
    _SEARCH_ERRORS: tuple[type[Exception], ...] = (ValueError, RuntimeError, PETSc.Error)
else:
    _SEARCH_ERRORS = (ValueError, RuntimeError)

__all__ = [
    "Curves",
    "apicobasal",
    "apicobasal_on",
    "contour_curves",
    "extrapolate",
    "rt_cos_values",
    "rt_sin_values",
    "secant",
    "smooth_curve",
    "tm_values",
]

# computeApicobasal.m parameters
NUM_TM_VAL = 10  #: number of tm isosurfaces
NUM_RT_VAL = 48  #: number of contour lines in rotational direction
NUM_CL_POINTS = 100  #: points per contour line after resampling
APEX_RADIUS = 3.0  #: points closer to the apex point are cut (times the mean edge length)
AB_LAPLACE_MAX_THRESH = 0.99  #: a line must reach this abLaplace value
SPLINE_MISFIT = 5e-4  #: spline misfit, relative to the distance from the mean apex to the base
SPLINE_APEX_WEIGHT = 100.0  #: spline weight of the apex point
DUPLICATE_TOL = 1e-4  #: points closer than this (times the mean edge length) are merged
LAMBDA_FACTOR = 1.58  #: initial lambda = 1.58 hwhm^4 (MATLAB: 1.58 hwhm^3.57, see `extrapolate`)
LAMBDA_EXPONENT = 4.0  #: the exponent of hwhm in the initial lambda (MATLAB: 3.57, not scale-free)
SECANT_MAXIT = 300  #: secant.m default
BARY_TOL = 1e-10  #: a point is in a cell when all its barycentric coordinates are >= -BARY_TOL
_counter = itertools.count()
TIE_TOL = 1e-6  #: abLaplace values closer than this are sorted by coordinates (see `_order`)
LOOP_MIN_RANGE = (
    0.05  #: a closed contour line spanning less abLaplace stays whole (see `_loop_branches`)
)


def tm_values() -> np.ndarray:
    """``linspace(0.5/numTmVal, 1-0.5/numTmVal, numTmVal)``."""
    return np.linspace(0.5 / NUM_TM_VAL, 1 - 0.5 / NUM_TM_VAL, NUM_TM_VAL)


def rt_sin_values() -> np.ndarray:
    """``sin(pi*linspace(-0.25, 0.25, round(numRtVal/2)+1))``: 25 values."""
    return np.sin(np.pi * np.linspace(-0.25, 0.25, int(np.floor(NUM_RT_VAL / 2 + 0.5)) + 1))


def rt_cos_values() -> np.ndarray:
    """``rtSinVal(2:end-1)``: 23 values."""
    return rt_sin_values()[1:-1]


@dataclass(frozen=True)
class Curves:
    """Contour lines kept for the spline step (identical on every rank).

    ``lines[i]`` is a (k, 3) array of points sorted by ``ab_laplace`` (the MATLAB order of
    ``sortInd``), ``ab_laplace[i]`` the values there and ``apex[i]`` the apex point of the
    contour surface the line lies on.
    """

    lines: list[np.ndarray]
    ab_laplace: list[np.ndarray]
    apex: list[np.ndarray]
    apex_points: np.ndarray


# --- global P1 values and contour surfaces --------------------------------------------------------


def _global_values(
    V: dolfinx.fem.FunctionSpace, ids: np.ndarray, *fields: dolfinx.fem.Function
) -> np.ndarray:
    """(N, k) array of the fields at every vertex, on every rank, in the order of the canonical
    ``ids`` of the local dofs (`parallel.canonical_ids`)."""
    n = V.dofmap.index_map.size_local
    g = gather(V.mesh.comm, ids[:n])
    out = np.empty((V.dofmap.index_map.size_global, len(fields)))
    for j, f in enumerate(fields):
        out[g, j] = gather(V.mesh.comm, f.x.array[:n])
    return out


def _canonical_triangles(triangles: np.ndarray) -> np.ndarray:
    """Triangles in a partition-independent order (each sorted, then rows sorted)."""
    t = np.sort(triangles, axis=1)
    return t[np.lexsort(t.T[::-1])]


def _contour_surfaces(V, tm, values_global, ids):
    """For every tm value: (points, triangles, fields at the points), the same bits on every rank
    and on any partition.

    The cut edges are keyed and oriented by the canonical ``ids`` (so the points come in the same
    order and each is interpolated from the same end), and the points are computed from the exact
    coordinates. ``values_global`` is indexed by canonical id (`_global_values`).
    """
    comm = V.mesh.comm
    # tetrahedra as they are; hexahedra as their 24 virtual tets (`virtual`), the fields extended
    # to the face and cell centres by corner means
    vt = virtual_tets(V, ids)
    values = vt.extend(tm.x.array[: num_dofs(V)])
    vg = vt.extend_global(values_global)
    out = []
    for level in tm_values():
        piece = isosurface(vt.points, vt.tets, values, float(level), keys=vt.keys)
        cs = merge(comm.allgather(piece))
        t = cs.t[:, None]
        fields = (1 - t) * vg[cs.edges[:, 0]] + t * vg[cs.edges[:, 1]]
        out.append((cs.points, _canonical_triangles(cs.triangles), fields))
    return out


# --- contour lines --------------------------------------------------------------------------------


def _runs(keep: np.ndarray, closed: bool) -> list[np.ndarray]:
    """Index runs of consecutive kept points with at least two points (a line segment needs both
    end points: ``vtkThreshold`` on point data with all scalars). A closed loop wraps around."""
    n = len(keep)
    idx = np.arange(n)
    if closed:
        if keep.all():
            return [idx]
        idx = np.roll(idx, -int(np.flatnonzero(~keep)[0]))  # start at a cut point
    k = keep[idx]
    runs = []
    for part in np.split(np.arange(n), np.flatnonzero(~k)):
        part = part[k[part]]
        if len(part) >= 2:
            runs.append(idx[part])
    return runs


def _loop_branches(ab_laplace: np.ndarray, whole: bool) -> list[np.ndarray]:
    """Indices of the branches of a closed contour line between its lowest and highest abLaplace
    (each with at least two points). ``whole``: the loop itself (cyclic, cut at both); otherwise a
    run of a loop already cut at the apex, cut at its highest point.

    Not in MATLAB. A loop that turns below the base (an rtSin or rtCos value near its extremum
    there) would otherwise become one line whose points, sorted by abLaplace, alternate between
    the two branches; its smoothing spline through near-coincident knots is ill-posed. A line
    spanning at most `LOOP_MIN_RANGE` of abLaplace (a fragment, e.g. along the base) stays whole:
    there the highest and lowest points are a matter of round-off, that is of the partition.
    """
    v = np.asarray(ab_laplace, dtype=float)
    n = len(v)
    idx = np.arange(n)
    if np.ptp(v) <= LOOP_MIN_RANGE:  # a fragment (e.g. on the base): no branches
        return [idx]
    if whole:
        idx = np.roll(idx, -_extremum(-v, cyclic=True))
        k = _extremum(v[idx], cyclic=False)
        parts = [idx[: k + 1], np.append(idx[k:], idx[0])]
    else:
        k = _extremum(v, cyclic=False)
        parts = [idx[: k + 1], idx[k:]]
    return [p for p in parts if len(p) >= 2]


def _extremum(v: np.ndarray, cyclic: bool) -> int:
    """Index of the maximum of ``v``, as the middle of the stretch of consecutive points around it
    within `TIE_TOL` of it (wrapping around when ``cyclic``): a loop along the base has abLaplace
    1 up to round-off over many points, and the highest of them depends on the partition."""
    n = len(v)
    k = int(np.argmax(v))
    near = v >= v[k] - TIE_TOL
    lo = hi = 0  # the stretch is k - lo .. k + hi
    while lo < n - 1 and (cyclic or k - lo - 1 >= 0) and near[(k - lo - 1) % n]:
        lo += 1
    while lo + hi < n - 1 and (cyclic or k + hi + 1 < n) and near[(k + hi + 1) % n]:
        hi += 1
    return int((k + (hi - lo) // 2) % n)


def _order(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Indices sorting ``values`` (MATLAB ``sort``), with near-ties ordered by the coordinates.

    Values closer than `TIE_TOL` (chained) form a group sorted by x, then y, then z. Two distinct
    points of a line can carry the same abLaplace value up to solver noise; their order then
    depends on the dof numbering (the partition) and changes the chord lengths of the spline.
    """
    o = np.argsort(values, kind="stable")
    group = np.concatenate([[0], np.cumsum(np.diff(values[o]) > TIE_TOL)])
    p = points[o]
    return o[np.lexsort((p[:, 2], p[:, 1], p[:, 0], group))]


def _apex_point(points: np.ndarray, ab_laplace: np.ndarray, apex: np.ndarray) -> np.ndarray:
    """MATLAB ``min(abLaplace)`` point of a contour surface. Ties (abLaplace is exactly 0 on
    every apex vertex of the Laplace problem, which can be spread out, see docs/differences.md)
    go to the point nearest the heart's apex point (`HeartAxes.apex`)."""
    tied = np.flatnonzero(ab_laplace <= ab_laplace.min() + TIE_TOL)
    d = np.linalg.norm(points[tied] - apex, axis=1)
    return points[tied[_order(d, points[tied])[0]]]


def contour_curves(
    surfaces: list[tuple[np.ndarray, np.ndarray, np.ndarray]], h: float, apex: np.ndarray
) -> Curves:
    """Contour lines of rtSin and rtCos on the tm isosurfaces, cut at the apex and filtered.

    ``surfaces``: per tm value (points, triangles, fields) with fields (abLaplace, rtSin, rtCos);
    ``apex``: the heart's apex point (tie-break for the apex point of each surface part).
    """
    apex_points: list[np.ndarray] = []
    pieces: list[tuple[np.ndarray, np.ndarray, int]] = []  # (points, ab_laplace, region)
    for points, tris, fields in surfaces:
        if len(tris) == 0:
            continue
        comp = connected_components(tris)
        region = np.full(len(points), -1, dtype=np.int64)
        region[tris] = comp[:, None]
        offset = len(apex_points)
        ab_l = fields[:, 0]
        for c in range(int(comp.max()) + 1):
            ids = np.flatnonzero(region == c)
            apex_points.append(_apex_point(points[ids], ab_l[ids], apex))
        data = np.column_stack([points, ab_l, region + offset])
        for col, vals in ((1, rt_sin_values()), (2, rt_cos_values())):
            for v in vals:
                for line in isolines(data, tris, fields[:, col], float(v)):
                    reg = int(np.rint(line[0, 4]))
                    closed = len(line) > 2 and np.array_equal(line[0], line[-1])
                    if closed:
                        line = line[:-1]
                    # rangesearch: within the radius (inclusive) is cut
                    dist = np.linalg.norm(line[:, :3] - apex_points[reg], axis=1)
                    keep = dist > APEX_RADIUS * h
                    for run in _runs(keep, closed):
                        if not closed:
                            pieces.append((line[run, :3], line[run, 3], reg))
                            continue
                        for part in _loop_branches(line[run, 3], whole=len(run) == len(line)):
                            pieces.append((line[run[part], :3], line[run[part], 3], reg))
    apex_arr = np.asarray(apex_points).reshape(-1, 3)
    if not pieces:
        raise ValueError("no apicobasal contour lines (tm isosurfaces or rtSin/rtCos lines empty)")
    ab_min = np.array([p[1].min() for p in pieces])
    ab_max = np.array([p[1].max() for p in pieces])
    min_thresh = ab_min.min() + 2 * (np.median(ab_min) - ab_min.min())
    lines: list[np.ndarray] = []
    abl: list[np.ndarray] = []
    line_apex: list[np.ndarray] = []
    for (pts, ab_l, reg), lo, hi in zip(pieces, ab_min, ab_max):
        if lo > min_thresh or hi < AB_LAPLACE_MAX_THRESH:
            continue
        order = _order(ab_l, pts)
        lines.append(pts[order])
        abl.append(ab_l[order])
        line_apex.append(apex_arr[reg])
    if not lines:
        raise ValueError("no apicobasal contour line runs from the apex to the base")
    return Curves(lines=lines, ab_laplace=abl, apex=line_apex, apex_points=apex_arr)


# --- smoothing splines ----------------------------------------------------------------------------


def smooth_curve(
    apex: np.ndarray, points: np.ndarray, h: float, spline_misfit: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """``spaps`` smoothing of ``[apex; points]`` against its cumulative chord length, resampled.

    Returns ``NUM_CL_POINTS`` points, their normalised arc length (0 at the apex end, 1 at the
    base end) and the curve length. As MATLAB: points closer than ``DUPLICATE_TOL * h`` to the
    next one are removed, the apex has weight 100, and the spline error
    ``sum w |P - s(d)|^2`` equals ``numel(d) * spline_misfit^2`` (``spaps`` tolerance). The
    smoothing parameter of the cubic smoothing spline (`_smoothing_spline`) is found by root
    finding; lengths are normalised by the curve length first, so the result is scale-free.
    """
    P = np.vstack([np.reshape(apex, (1, 3)), points])
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    ind = d < DUPLICATE_TOL * h
    # MATLAB P(ind,:) = []: the logical index is one shorter than P, so P(i) goes with d(i)
    P = P[~np.append(ind, False)]
    d = np.concatenate([[0.0], np.cumsum(d[~ind])])
    scale = d[-1]
    if scale <= 0:
        raise ValueError("degenerate contour line (zero length)")
    x = d / scale
    y = (P - P[0]) / scale
    s_eval = np.linspace(0.0, 1.0, NUM_CL_POINTS)
    if len(x) < 5:  # too few points for a smoothing spline: linear
        Q = np.column_stack([np.interp(s_eval, x, y[:, k]) for k in range(3)])
    else:
        w = np.ones(len(x))
        w[0] = SPLINE_APEX_WEIGHT
        tol = len(d) * (spline_misfit / scale) ** 2
        Q = _spaps(x, y, w, tol)(s_eval)
    Q = P[0] + scale * Q
    dd = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    return Q, dd / dd[-1], float(dd[-1])


def _reinsch(
    x: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    """Second derivatives ``gamma`` at the interior knots and ``W^-1 Q gamma`` of the cubic
    smoothing spline (Reinsch's algorithm, Green and Silverman 1994, sec. 2.3.3):
    ``(R + lam Q' W^-1 Q) gamma = Q' y`` (a banded system); ``y - s(x) = lam W^-1 Q gamma``."""
    hh = np.diff(x)
    a, c = 1.0 / hh[:-1], 1.0 / hh[1:]  # column j of Q: a at row j, -(a+c) at j+1, c at j+2
    b = -(a + c)
    wi = 1.0 / w
    m = len(x) - 2
    band = np.zeros((3, m))
    band[2] = (hh[:-1] + hh[1:]) / 3.0 + lam * (a * a * wi[:-2] + b * b * wi[1:-1] + c * c * wi[2:])
    band[1, 1:] = hh[1:-1] / 6.0 + lam * (b[:-1] * a[1:] * wi[1:-2] + c[:-1] * b[1:] * wi[2:-1])
    band[0, 2:] = lam * c[:-2] * a[2:] * wi[2:-2]
    rhs = a[:, None] * y[:-2] + b[:, None] * y[1:-1] + c[:, None] * y[2:]
    # LU (not Cholesky): for large lam the system is positive definite only up to round-off
    full = np.zeros((5, m))
    full[:3] = band
    full[3, :-1] = band[1, 1:]
    full[4, :-2] = band[0, 2:]
    gamma = solve_banded((2, 2), full, rhs)
    qg = np.zeros_like(y)
    qg[:-2] += a[:, None] * gamma
    qg[1:-1] += b[:, None] * gamma
    qg[2:] += c[:, None] * gamma
    return gamma, wi[:, None] * qg


def spline_error(x: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    """``sum w |y - s(x)|^2`` of the cubic smoothing spline ``s`` minimising
    ``sum w |y - s(x)|^2 + lam * int |s''|^2`` (the objective of `make_smoothing_spline`), from
    `_reinsch`. Used for the root finding on ``lam``."""
    _, r = _reinsch(x, y, w, lam)
    return float(lam * lam * np.sum(w[:, None] * r * r))


def _smoothing_spline(x: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float):
    """The cubic smoothing spline of `spline_error` as a callable on [x[0], x[-1]]: the natural
    cubic spline through the fitted values ``y - lam W^-1 Q gamma`` with second derivatives
    ``gamma`` (0 at the ends). The same minimiser as `make_smoothing_spline`, which loses
    accuracy when knots cluster (down to 1e-6 apart on the contour lines of hexahedral meshes):
    there its result depends on round-off in the data, that is on the partition."""
    gamma, r = _reinsch(x, y, w, lam)
    g = y - lam * r
    G = np.vstack([np.zeros((1, y.shape[1])), gamma, np.zeros((1, y.shape[1]))])

    def evaluate(s):
        s = np.asarray(s, dtype=float)
        j = np.clip(np.searchsorted(x, s, side="right") - 1, 0, len(x) - 2)
        h = x[j + 1] - x[j]
        t = ((s - x[j]) / h)[:, None]
        # Green and Silverman (2.4), in the local coordinate t of the interval
        return (
            (1 - t) * g[j]
            + t * g[j + 1]
            - (t * (1 - t) * (h * h / 6.0)[:, None]) * ((2 - t) * G[j] + (1 + t) * G[j + 1])
        )

    return evaluate


def _spaps(x: np.ndarray, y: np.ndarray, w: np.ndarray, tol: float):
    """Cubic smoothing spline with error ``sum w |y - s(x)|^2 = tol`` (``spaps``), or the
    limiting straight line when even that has a smaller error.

    The line is the weighted least-squares fit, computed directly: the spline at a large lam is
    ill-conditioned when the knots cluster (an apex point and a tight group of points far from
    it), and its result there depends on round-off in the data (the partition)."""
    sw = np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(np.vander(x, 2) * sw, y * sw, rcond=None)[0]
    if tol > 0 and float(np.sum(w[:, None] * (y - np.vander(x, 2) @ coef) ** 2)) <= tol:
        return lambda s: np.vander(np.asarray(s, dtype=float), 2) @ coef

    def f(log_lam):
        return np.log(max(spline_error(x, y, w, 10.0**log_lam), 1e-300) / tol)

    def spline(log_lam):
        return _smoothing_spline(x, y, w, 10.0**log_lam)

    lo, hi = -14.0, 8.0
    if tol <= 0:
        return spline(-30.0)
    if f(hi) <= 0:
        return spline(hi)
    while f(lo) > 0:
        if lo <= -30:
            return spline(lo)
        lo -= 4.0
    return spline(brentq(f, lo, hi, xtol=1e-6))


def _smooth_all(comm: MPI.Comm, curves: Curves, h: float, spline_misfit: float):
    """`smooth_curve` for every line, split over the ranks round-robin and gathered.

    A line that cannot be smoothed (`ValueError`) raises the same `ValueError` on every rank (the
    first such line), so no rank is left waiting in the gather.
    """
    n = len(curves.lines)
    mine: dict = {}
    errors: dict[int, str] = {}
    for i in range(comm.rank, n, comm.size):
        try:
            mine[i] = smooth_curve(curves.apex[i], curves.lines[i], h, spline_misfit)
        except ValueError as err:
            errors[i] = str(err)
    done: dict = {}
    failed: dict[int, str] = {}
    for part, part_errors in comm.allgather((mine, errors)):
        done.update(part)
        failed.update(part_errors)
    if failed:
        i = min(failed)
        raise ValueError(f"contour line {i}: {failed[i]}")
    points = np.vstack([done[i][0] for i in range(n)])
    ab = np.concatenate([done[i][1] for i in range(n)])
    length = np.repeat([done[i][2] for i in range(n)], NUM_CL_POINTS)
    return points, ab, length


# --- secant ---------------------------------------------------------------------------------------


def secant(
    fun: Callable[[float], float], x1: float, x2: float, tol: float, maxit: int = SECANT_MAXIT
) -> tuple[float, int, int]:
    """``secant.m``: root of ``fun`` from ``x1``, ``x2``. Returns ``(x, flag, iter)``; flag 1 when
    ``maxit`` was reached without ``|fun(x)| < tol`` (or the starting values already met it with
    ``flag`` and ``iter`` unset in MATLAB: here 0 and 0)."""
    f1 = fun(x1)
    if abs(f1) < tol:
        return x1, 0, 0
    f2 = fun(x2)
    if abs(f2) < tol:
        return x2, 0, 0
    flag = 1
    x = x2
    it = 0
    for it in range(1, maxit + 1):
        if abs(f1 - f2) < 1e-12:
            flag = 0
            break
        x = x1 - (x1 - x2) / (f1 - f2) * f1
        f = fun(x)
        if abs(f) < tol:
            flag = 0
            break
        x2, f2 = x1, f1
        x1, f1 = x, f
    return x, flag, it


# --- extrapolation --------------------------------------------------------------------------------


def _sorted_cells(x: np.ndarray, cell_dofs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Partition-independent form of cells: their (k, w) dofs sorted by the coordinates ``x`` (x,
    then y, then z) and their (k, 3) centroids, summed in that order (pairwise)."""
    X = x[cell_dofs]  # (k, w, 3), w = 4 (tetrahedra) or 8 (hexahedra)
    o = np.lexsort((X[:, :, 2], X[:, :, 1], X[:, :, 0]), axis=-1)
    Xs = np.take_along_axis(X, o[:, :, None], axis=1)
    mid = (Xs[:, 0] + Xs[:, 1]) + (Xs[:, 2] + Xs[:, 3])
    if X.shape[1] == 8:
        mid = mid + ((Xs[:, 4] + Xs[:, 5]) + (Xs[:, 6] + Xs[:, 7]))
    mid = mid / float(X.shape[1])
    return np.take_along_axis(cell_dofs, o, axis=1), mid


def _nearest_cells(mid: np.ndarray, points: np.ndarray, k: int = 16):
    """Per point the nearest of the centroids ``mid``, ties to the smallest centroid (x, then y,
    then z): (distances, indices). The distances are computed here, in the same way on every rank,
    so they can be compared between ranks."""
    if len(points) == 0 or len(mid) == 0:
        return np.full(len(points), np.inf), np.full(len(points), -1, dtype=np.int64)
    k = min(k, len(mid))
    tree = cKDTree(mid)
    idx = np.asarray(tree.query(points, k=k)[1]).reshape(len(points), k)

    def dist(cand, p):
        return np.sqrt(np.sum((mid[cand] - p) ** 2, axis=-1))

    D = dist(idx, points[:, None])
    C = mid[idx]
    best = np.lexsort((C[..., 2], C[..., 1], C[..., 0], D), axis=-1)[:, 0]
    out_d = D[np.arange(len(points)), best]
    out_i = idx[np.arange(len(points)), best].astype(np.int64)
    # more ties than k (rare): every centroid within reach
    for q in np.flatnonzero((D <= out_d[:, None]).all(axis=1) & (k < len(mid))):
        cand = np.asarray(tree.query_ball_point(points[q], out_d[q] * (1 + 1e-12) + 1e-300))
        dc = dist(cand, points[q])
        b = np.lexsort((mid[cand, 2], mid[cand, 1], mid[cand, 0], dc))[0]
        out_d[q], out_i[q] = dc[b], cand[b]
    return out_d, out_i


def _locate(V: dolfinx.fem.FunctionSpace, points: np.ndarray):
    """Owner, cell and barycentric coordinates of ``points`` (the same array on every rank).

    The choice does not depend on the partition. Among the owned cells of all ranks that contain a
    point (P1 barycentric coordinates all >= -BARY_TOL), the one with the smallest centroid (x,
    then y, then z) takes it. A point in no cell (``baryInterpMat``) goes to the cell with the
    nearest centroid (ties: the smallest centroid), with extrapolating barycentric coordinates.
    Centroids and barycentric coordinates are computed from the exact coordinates with the cell's
    vertices in sorted order (`_sorted_cells`). Returns the indices of the points owned here, the
    (k, 4) local P1 dofs of their cells (in sorted order) and their (k, 4) barycentric
    coordinates with respect to these dofs.
    """
    mesh = V.mesh
    comm = mesh.comm
    tdim = mesh.topology.dim
    n_cells = mesh.topology.index_map(tdim).size_local
    owned = np.arange(n_cells, dtype=np.int32)
    npts = len(points)
    x = dof_coordinates(V)
    width = V.dofmap.list.shape[1]
    vt = virtual_tets(V, canonical_ids(V)) if is_hex(mesh) else None  # collective
    cell = np.full(npts, -1, dtype=np.int64)
    dist = np.full(npts, np.inf)  # 0 for a containing cell, else the distance to the centroid
    centre = np.full((npts, 3), np.inf)
    if n_cells:
        cds, mid = _sorted_cells(x, V.dofmap.list[:n_cells])
        # candidates from the bounding-box tree; the barycentric test vectorised (the same test as
        # compute_colliding_cells for affine cells, much faster for many points)
        tree = dolfinx.geometry.bb_tree(mesh, tdim, entities=owned)
        cand = dolfinx.geometry.compute_collisions_points(tree, points)
        pid = np.repeat(np.arange(npts), np.diff(cand.offsets))
        cid = cand.array.astype(np.int32)
        if vt is None:
            inside = _barycentric(x, cds[cid], points[pid]).min(axis=1) >= -BARY_TOL
        else:  # in one of the hexahedron's virtual tets
            inside = _hex_weights(vt, cid, points[pid], cds[cid])[0] >= -BARY_TOL
        pid, cid = pid[inside], cid[inside]
        c = mid[cid]
        srt = np.lexsort((c[:, 2], c[:, 1], c[:, 0], pid))  # per point the smallest centroid
        hit, first = np.unique(pid[srt], return_index=True)
        cell[hit] = cid[srt][first]
        dist[hit] = 0.0
        miss = np.flatnonzero(cell < 0)
        dist[miss], cell[miss] = _nearest_cells(mid, points[miss])
        centre = mid[cell]
    # the smallest (distance, centroid) over the ranks: one MIN reduction per key, each among the
    # ranks that tie in the keys before it (a cell is owned by one rank, so one rank is left)
    tied = np.ones(npts, dtype=bool)
    for key in (dist, centre[:, 0], centre[:, 1], centre[:, 2]):
        low = np.empty(npts)
        comm.Allreduce(np.where(tied, key, np.inf), low, op=MPI.MIN)
        tied &= key == low
    rank_of = np.where(tied, comm.rank, np.iinfo(np.int32).max).astype(np.int32)
    owner = np.empty_like(rank_of)
    comm.Allreduce(rank_of, owner, op=MPI.MIN)  # coincident cells (not in a conforming mesh)

    mine = np.flatnonzero(owner == comm.rank)
    cell_dofs = cds[cell[mine]] if n_cells else np.zeros((0, width), dtype=np.int32)
    if vt is not None:
        return mine, cell_dofs, _hex_weights(vt, cell[mine], points[mine], cell_dofs)[1]
    return mine, cell_dofs, _barycentric(x, cell_dofs, points[mine])


def solve_3x3(T: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``np.linalg.solve`` for stacked 3x3 systems ``T (..., 3, 3)``, ``b (..., 3, 1)`` that
    does not raise on a degenerate (zero-volume) tetrahedron: those systems, with a determinant
    below 1e-14 of the cube of their largest entry, take the pseudo-inverse instead. The others
    are solved exactly as before (a LinAlgError on one rank would leave the others hanging)."""
    det = np.linalg.det(T)
    scale = np.abs(T).max(axis=(-2, -1), initial=0.0) ** 3
    ok = np.abs(det) > 1e-14 * scale
    out = np.empty(b.shape, dtype=np.result_type(T, b))
    if ok.any():
        out[ok] = np.linalg.solve(T[ok], b[ok])
    if not ok.all():
        out[~ok] = np.linalg.pinv(T[~ok]) @ b[~ok]
    return out


def _hex_weights(
    vt: VirtualTets,
    cells: np.ndarray,
    points: np.ndarray,
    cell_dofs: np.ndarray,
    tol: float = BARY_TOL,
    chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Points in the virtual tets of hexahedra: for each (cell, point) pair, the score (the
    largest, over the cell's 24 virtual tets, of the smallest barycentric coordinate: >= -tol
    means inside) and the (q, 8) weights at ``cell_dofs`` (the cell's dofs, in any order).

    The weights come from the virtual tet with the best score when the point is inside, else
    from the virtual tet whose centroid is nearest (extrapolating); a centre's weight is split
    equally over its corners (its value is their mean). Each tet's vertices are taken in the
    order of their keys, so the result does not depend on the partition."""
    cells = np.asarray(cells, dtype=np.int64)
    q = len(cells)
    score = np.empty(q)
    weights = np.zeros((q, 8))
    for s in range(0, q, chunk):
        c, p, cd = cells[s : s + chunk], points[s : s + chunk], cell_dofs[s : s + chunk]
        m = len(c)
        r = np.arange(m)
        tv = vt.tets[c[:, None] * 24 + np.arange(24)]  # (m, 24, 4): vt.cell is repeat(.., 24)
        tv = np.take_along_axis(tv, np.argsort(vt.keys[tv], axis=-1), axis=-1)
        X = vt.points[tv]  # (m, 24, 4, 3)
        T = np.swapaxes(X[:, :, 1:] - X[:, :, :1], -1, -2)
        lam = solve_3x3(T, (p[:, None, :] - X[:, :, 0])[..., None])[..., 0]
        bary = np.concatenate([1.0 - lam.sum(axis=-1, keepdims=True), lam], axis=-1)
        low = bary.min(axis=-1)  # (m, 24)
        best = low.argmax(axis=1)
        score[s : s + m] = low[r, best]
        cen = X.mean(axis=2)
        near = ((cen - p[:, None]) ** 2).sum(axis=-1).argmin(axis=1)
        pick = np.where(low[r, best] >= -tol, best, near)
        b, v = bary[r, pick], tv[r, pick]  # (m, 4) weights at points
        # each tet point as dofs (m, 4, 8): a vertex itself, a centre its corners
        virt = v >= vt.n_dofs
        E = np.full((m, 4, 8), -1, dtype=np.int64)
        E[:, :, 0] = np.where(virt, -1, v)
        E[virt] = vt.corners[v[virt] - vt.n_dofs]
        cnt = (E >= 0).sum(axis=-1)
        bw = np.where(E >= 0, (b / cnt)[..., None], 0.0)
        match = E[:, :, :, None] == np.asarray(cd)[:, None, None, :]
        weights[s : s + m] = np.einsum("mke,mkej->mj", bw, match)
    return score, weights


def _barycentric(x: np.ndarray, cell_dofs: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(k, 4) barycentric coordinates of ``points`` in the tetrahedra ``x[cell_dofs]``."""
    X = x[cell_dofs]  # (k, 4, 3)
    T = np.transpose(X[:, 1:] - X[:, :1], (0, 2, 1))  # (k, 3, 3)
    lam = solve_3x3(T, (points - X[:, 0])[:, :, None])[:, :, 0]
    return np.column_stack([1.0 - lam.sum(axis=1), lam])


def _point_matrix(V, cell_dofs, bary, n_rows_local):
    """PETSc AIJ matrix M (rows: the points owned here, columns: P1 dofs): row i holds the
    barycentric coordinates ``bary[i]`` at the local dofs ``cell_dofs[i]``."""
    comm = V.mesh.comm
    im = V.dofmap.index_map
    w = V.dofmap.list.shape[1]
    cols = global_dofs(V)[cell_dofs].astype(PETSc.IntType)
    indptr = np.arange(0, w * n_rows_local + 1, w, dtype=PETSc.IntType)
    M = PETSc.Mat().createAIJ(
        size=((n_rows_local, PETSc.DETERMINE), (im.size_local, im.size_global)),
        csr=(indptr, cols.ravel(), bary.ravel().astype(PETSc.ScalarType)),
        comm=comm,
    )
    M.assemble()
    return M


def _smoothness_matrix(V: dolfinx.fem.FunctionSpace) -> tuple[Any, Any]:
    """``L'*L`` with ``L = massMat \\ cotmatrix``: K diag(1/m^2) K with the P1 stiffness matrix K
    and the lumped (row-sum) mass m."""
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    K = dolfinx.fem.petsc.assemble_matrix(
        dolfinx.fem.form(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
    )
    K.assemble()
    m = dolfinx.fem.petsc.assemble_vector(dolfinx.fem.form(v * ufl.dx))
    m.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
    d = m.copy()
    d.array[:] = 1.0 / m.array**2
    DK = K.copy()
    DK.diagonalScale(L=d)
    B = K.matMult(DK)
    for obj in (DK, m, d):
        obj.destroy()
    return B, K


def extrapolate(
    V: dolfinx.fem.FunctionSpace,
    points: np.ndarray,
    values: np.ndarray,
    lengths: np.ndarray,
    base_dofs: np.ndarray,
    ab_extrap_smooth: float = 0.25,
    petsc_options: dict | None = None,
    info: dict | None = None,
) -> np.ndarray:
    """Laplacian extrapolation of the curve values to the P1 dofs (owned and ghost values).

    ``points``, ``values``, ``lengths``: the resampled curve points, their ``ab`` and the length
    of their curve, the same on every rank. ``base_dofs``: local dofs with ``ab = 1``.

    As MATLAB: ``eta = (numel(abSmoothCl)/numel(baseIds))^2``, ``hwhm = mean(abLength)/100``,
    initial ``lambda = numel(abSmoothCl)/numel(ab) * 1.58 * hwhm^4`` (MATLAB: ``hwhm^3.57``, an
    empirical fit in millimetres; with the exponent 4, ``lambda L'L`` is invariant under scaling
    of the mesh; in millimetres it is larger by the factor ``hwhm^0.43``. If the secant converges
    (e.g. Cobiveco's geo1/geo2, factor 1.04-1.05) only its start changes; if it does not, the
    initial lambda is the result and the exponent changes ``ab``: on the CobivecoX cases run as
    Cobiveco, hwhm is 2.0-4.2 mm and lambda 1.34-1.85 times MATLAB's, see docs/differences.md),
    secant from
    ``(0.1 lambda, lambda)`` on ``rms(M ab - abSmoothCl) - ab_extrap_smooth/100`` with tolerance
    ``1e-2 * ab_extrap_smooth/100``, warm-started solves (a ``preonly`` KSP, a direct solve, is
    not warm-started). If the search fails (an error, or a non-positive lambda), the initial
    lambda is used, as MATLAB's ``catch``.

    ``info`` (optional dict) receives ``lambda0``, ``target`` (the misfit target), ``tol`` (the
    secant tolerance), ``history`` (list of ``(lambda, rms misfit)``), ``lambda``, ``misfit``
    (of the returned solution) and ``converged`` (the secant met its tolerance).

    Without PETSc the solves are direct (scipy SuperLU on rank 0) and ``petsc_options`` are
    ignored.
    """
    if not linalg.HAS_PETSC:
        linalg.ignore_petsc_options(petsc_options)
        return _extrapolate_scipy(V, points, values, lengths, base_dofs, ab_extrap_smooth, info)
    comm = V.mesh.comm
    im = V.dofmap.index_map
    n = im.size_local
    mine, cell_dofs, bary = _locate(V, points)
    M = _point_matrix(V, cell_dofs, bary, len(mine))

    nbase = comm.allreduce(int(np.sum(base_dofs < n)))
    ncl = len(values)
    eta = (ncl / nbase) ** 2

    B, K = _smoothness_matrix(V)
    MM = M.transposeMatMult(M)
    A0 = B.duplicate(copy=False)  # the pattern of B holds that of M'M (dofs of a common cell)
    A0.zeroEntries()
    A0.axpy(1.0, MM, structure=_SUBSET)
    diag = A0.getDiagonal()
    owned_base = base_dofs[base_dofs < n]
    diag.array[owned_base] += eta
    A0.setDiagonal(diag)

    ab_cl = M.createVecLeft()
    ab_cl.array[:] = values[mine]
    rhs = M.createVecRight()
    M.multTranspose(ab_cl, rhs)
    rhs.array[owned_base] += eta

    # initial guess: nearest-neighbour interpolation from the curve points (exact coordinates)
    x = dof_coordinates(V)[:n]
    ab = rhs.duplicate()
    ab.array[:] = values[cKDTree(points).query(x)[1]] if len(x) else 0.0

    hwhm = float(np.mean(lengths)) / 100.0
    lam0 = ncl / im.size_global * LAMBDA_FACTOR * hwhm**LAMBDA_EXPONENT
    misfit = ab_extrap_smooth / 100.0

    options: Any = PETSc.Options()
    # petsc4py accepts an mpi4py communicator; the nightly stubs only allow PETSc.Comm
    ksp = PETSc.KSP().create(comm)  # type: ignore[arg-type]
    # the options in use (prefix, dict); None until the first solve. With petsc_options None, a
    # failed default solve is retried once with a direct solve (solvers.solve_with_retry), which
    # is then kept for the later solves of the lambda search
    used: dict[str, Any] = {"prefix": None, "opts": None, "fixed": petsc_options}
    res = ab_cl.duplicate()
    A = B.duplicate(copy=True)
    guess = ab.duplicate()

    # the PETSc objects and the options are released also when a solve fails
    try:

        def configure(opts: dict[str, Any]) -> None:
            if used["opts"] == opts:
                return
            if used["prefix"] is not None:
                for k in used["opts"]:
                    del options[used["prefix"] + k]
            prefix = f"cc_ab_extrap_{next(_counter)}_"  # the same on every rank
            for k, v in opts.items():
                options[prefix + k] = v
            ksp.setOptionsPrefix(prefix)
            ksp.setFromOptions()
            # warm start (as MATLAB's pcg), except for a direct solve: preonly refuses a guess
            ksp.setInitialGuessNonzero(ksp.getType() != PETSc.KSP.Type.PREONLY)
            used.update(prefix=prefix, opts=dict(opts))

        def run(opts: dict[str, Any]) -> None:
            configure(opts)
            guess.copy(ab)  # the warm start, also for a retry
            ksp.setOperators(A)
            ksp.solve(rhs, ab)
            reason: Any = ksp.getConvergedReason()
            if reason < 0:
                raise SolveError(f"extrapolation solve failed (reason {reason})")

        def objective(lam: float) -> float:
            if not lam > 0:
                raise ValueError(f"non-positive lambda {lam:.3e}")
            B.copy(A, structure=_SAME)
            A.scale(lam)
            A.axpy(1.0, A0, structure=_SAME)
            ab.copy(guess)
            solve_with_retry(
                comm, run, used["fixed"], "ab_extrapolation", nonzero_initial_guess=True
            )
            if used["fixed"] is None and used["opts"] == retry_petsc_options(True):
                used["fixed"] = used["opts"]  # retried: keep the direct solve
            M.mult(ab, res)
            res.axpy(-1.0, ab_cl)
            # exact sum of squares (not PETSc's dot): the same bits for the same residual on any
            # partition, so the lambda search takes the same decisions
            rms = float(np.sqrt(exact_sum(comm, res.array**2) / ncl))
            history.append((float(lam), rms))
            return rms - misfit

        history: list[tuple[float, float]] = []
        tol = 1e-2 * misfit
        converged = False
        try:
            _, flag, it = secant(objective, 0.1 * lam0, lam0, tol)
            converged = flag == 0 and abs(history[-1][1] - misfit) < tol
            if flag:
                warnings.warn(f"Secant stopped at iteration {it} without converging.", stacklevel=2)
        except _SEARCH_ERRORS as err:
            warnings.warn(
                f"Optimization of lambda failed ({err}). Using default value instead.", stacklevel=2
            )
            objective(lam0)
        if info is not None:
            info.update(
                lambda0=lam0,
                target=misfit,
                tol=tol,
                history=list(history),
                converged=converged,
                **{"lambda": history[-1][0], "misfit": history[-1][1]},
            )

        out = dolfinx.fem.Function(V)
        out.x.array[:n] = ab.array
        out.x.scatter_forward()
    finally:
        if used["prefix"] is not None:
            for k in used["opts"]:
                del options[used["prefix"] + k]
        for obj in (ksp, A, A0, B, K, MM, M, ab, ab_cl, res, rhs, diag, guess):
            obj.destroy()
    return out.x.array.copy()


def _extrapolate_scipy(
    V: dolfinx.fem.FunctionSpace,
    points: np.ndarray,
    values: np.ndarray,
    lengths: np.ndarray,
    base_dofs: np.ndarray,
    ab_extrap_smooth: float,
    info: dict | None,
) -> np.ndarray:
    """`extrapolate` without PETSc: the same system (``M'M + eta I_base + lambda K diag(1/m^2) K``)
    and lambda search, assembled in global dof numbering on rank 0 and solved directly with scipy;
    the solution and ``info`` are broadcast."""
    comm = V.mesh.comm
    im = V.dofmap.index_map
    n = im.size_local
    gdofs = global_dofs(V)
    mine, cell_dofs, bary = _locate(V, points)
    w = V.dofmap.list.shape[1]
    rows = comm.gather(
        (np.asarray(mine), gdofs[cell_dofs].reshape(-1, w), np.asarray(bary).reshape(-1, w)), root=0
    )
    owned_base = base_dofs[base_dofs < n]
    base = linalg.gather_owned(comm, gdofs[owned_base])
    nbase = comm.allreduce(int(owned_base.size))
    ncl = len(values)
    eta = (ncl / nbase) ** 2

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    K = dolfinx.fem.assemble_matrix(dolfinx.fem.form(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx))
    K.scatter_reverse()
    Kg = linalg.gather_csr(K)
    m = dolfinx.fem.assemble_vector(dolfinx.fem.form(v * ufl.dx))
    m.scatter_reverse(dolfinx.la.InsertMode.add)
    mg = linalg.gather_owned(comm, m.array[:n])

    hwhm = float(np.mean(lengths)) / 100.0
    lam0 = ncl / im.size_global * LAMBDA_FACTOR * hwhm**LAMBDA_EXPONENT
    misfit = ab_extrap_smooth / 100.0
    tol = 1e-2 * misfit

    result = None
    if comm.rank == 0:
        assert rows is not None and Kg is not None and mg is not None and base is not None
        pid, cols, bc = (np.concatenate(x) for x in zip(*rows))
        order = np.argsort(pid, kind="stable")
        pid, cols, bc = pid[order], cols[order], bc[order]
        N = im.size_global
        M = scipy.sparse.csr_matrix(
            (bc.ravel(), (np.repeat(np.arange(len(pid)), w), cols.ravel())), shape=(len(pid), N)
        )
        ab_cl = np.asarray(values, dtype=float)[pid]
        B = (Kg @ scipy.sparse.diags(1.0 / mg**2) @ Kg).tocsc()
        e = np.zeros(N)
        e[base] += eta
        A0 = (M.T @ M + scipy.sparse.diags(e)).tocsc()
        rhs = M.T @ ab_cl + e
        state: dict[str, Any] = {}
        history: list[tuple[float, float]] = []
        messages: list[str] = []

        def objective(lam: float) -> float:
            if not lam > 0:
                raise ValueError(f"non-positive lambda {lam:.3e}")
            ab = linalg.splu(A0 + lam * B).solve(rhs)
            if not np.all(np.isfinite(ab)):
                raise linalg.SolveError("extrapolation solve failed (non-finite solution)")
            res = M @ ab - ab_cl
            rms = math.sqrt(math.fsum(res**2) / ncl)
            state["ab"] = ab
            history.append((float(lam), rms))
            return rms - misfit

        converged = False
        try:
            _, flag, it = secant(objective, 0.1 * lam0, lam0, tol)
            converged = flag == 0 and abs(history[-1][1] - misfit) < tol
            if flag:
                messages.append(f"Secant stopped at iteration {it} without converging.")
        except _SEARCH_ERRORS as err:
            messages.append(f"Optimization of lambda failed ({err}). Using default value instead.")
            objective(lam0)
        record = dict(
            lambda0=lam0,
            target=misfit,
            tol=tol,
            history=list(history),
            converged=converged,
            **{"lambda": history[-1][0], "misfit": history[-1][1]},
        )
        result = (state["ab"], record, messages)

    ab_global, record, messages = comm.bcast(result, root=0)
    for message in messages:
        warnings.warn(message, stacklevel=3)
    if info is not None:
        info.update(record)
    return np.asarray(ab_global)[gdofs]


# --- driver ---------------------------------------------------------------------------------------


def apicobasal(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    transmural: Transmural,
    rotational: Rotational,
    axes: HeartAxes,
    ab_extrap_smooth: float = 0.25,
    petsc_options: dict | None = None,
    info: dict | None = None,
) -> dolfinx.fem.Function:
    """Apicobasal coordinate on the P1 space ``V`` (``computeApicobasal.m``). Collective.

    The apex point of each contour surface part is its minimum of the apicobasal Laplace
    solution, as in MATLAB; ``axes.apex`` only breaks ties. Returns ``ab`` (P1) clipped to
    [0, 1]. ``info``: see `extrapolate` (the lambda search), plus ``num_curves``. The base of
    `apicobasal_on` is BASE.
    """
    if b.base is None:
        raise ValueError("the apicobasal coordinate needs BASE")
    return apicobasal_on(
        V,
        transmural.tm,
        rotational.ab_laplace,
        rotational.rt_sin,
        rotational.rt_cos,
        boundary_dofs(V, ffun, [b.base]),
        axes.apex,
        ab_extrap_smooth=ab_extrap_smooth,
        petsc_options=petsc_options,
        info=info,
    )


def apicobasal_on(
    V: dolfinx.fem.FunctionSpace,
    tm: dolfinx.fem.Function,
    ab_laplace: dolfinx.fem.Function,
    rt_sin: dolfinx.fem.Function,
    rt_cos: dolfinx.fem.Function,
    base_dofs: np.ndarray,
    apex: np.ndarray,
    ab_extrap_smooth: float = 0.25,
    petsc_options: dict | None = None,
    info: dict | None = None,
    misfit_base_dofs: np.ndarray | None = None,
) -> dolfinx.fem.Function:
    """Apicobasal coordinate on the P1 space ``V`` of any mesh (the whole mesh, or a submesh such
    as the CobivecoX ventricles), given its fields and boundary sets. Collective.

    ``base_dofs``: local dofs (owned and ghost, the same on every rank) where the extrapolation
    pulls ``ab`` to 1 (MATLAB ``baseIds``). ``misfit_base_dofs`` (default ``base_dofs``): the
    vertices whose mean, with the mean apex point, sets the spline misfit (MATLAB: surface class
    1). ``apex``: the heart's apex point (ties of the apex point per contour surface part).
    Returns ``ab`` (P1) clipped to [0, 1].
    """
    comm = V.mesh.comm
    h = mean_edge_length(V.mesh)
    ids = canonical_ids(V)
    values = _global_values(V, ids, ab_laplace, rt_sin, rt_cos)
    surfaces = _contour_surfaces(V, tm, values, ids)
    curves = contour_curves(surfaces, h, apex)

    base = np.asarray(base_dofs, dtype=np.int32)
    mbase = base if misfit_base_dofs is None else np.asarray(misfit_base_dofs, dtype=np.int32)
    n = V.dofmap.index_map.size_local
    x = dof_coordinates(V)[:n]
    if comm.allreduce(int(np.sum(base < n))) == 0:
        raise ValueError("no base vertices")
    owned_mbase = mbase[mbase < n]
    nmbase = comm.allreduce(int(owned_mbase.size))
    if nmbase == 0:
        raise ValueError("no vertices for the spline misfit (BASE)")
    base_mean = exact_sum(comm, x[owned_mbase]) / nmbase  # exact: the same on any partition
    spline_misfit = SPLINE_MISFIT * float(
        np.linalg.norm(base_mean - curves.apex_points.mean(axis=0))
    )
    points, ab_cl, lengths = _smooth_all(comm, curves, h, spline_misfit)

    values_ab = extrapolate(
        V, points, ab_cl, lengths, base, ab_extrap_smooth, petsc_options, info=info
    )
    if info is not None:
        info["num_curves"] = len(curves.lines)
    ab = dolfinx.fem.Function(V, name="ab")
    ab.x.array[:] = np.clip(values_ab, 0.0, 1.0)
    return ab
