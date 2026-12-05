# Ported from fenicsx-ldrb 0.5.0 (https://github.com/finsberg/fenicsx-ldrb), src/ldrb/ldrb.py
# (scalar_laplacians, apex_to_base), src/ldrb/doste.py (scalar_laplacians, find_apex) and
# src/ldrb/utils.py (laplace_space, closest_dofs, space_from_string, parse_element); and from
# cardiac-geometriesx 0.23.1 (https://github.com/ComputationalPhysiology/cardiac-geometriesx),
# src/cardiac_geometries/fibers/utils.py (laplace, as `endo_epi_laplace`).
# fenicsx-ldrb and cardiac-geometriesx are the author's own code (Henrik Finsberg, MIT licence).
# Modified: solves through `solvers` (one direct retry of a failed default solve), clear errors for
# missing or unknown markers, and partition-independent choices of the apex and closest dofs;
# `apex_to_base` takes the mesh first and lists, `endo_epi_laplace` does not return an apex.
"""The Laplace solutions of the rule-based fiber methods of Bayer et al. (2012, LDRB) and Doste
et al. (2019), with fenicsx-ldrb 0.5.0's keys and marker conventions, so that fenicsx-ldrb (and
other fiber codes) can build fibers from a `result.Coordinates` object.

The problems are solved with Lagrange elements of the geometry's degree (`laplace_space`), as in
fenicsx-ldrb, unlike the coordinates (P1). With the same PETSc options the solutions equal
fenicsx-ldrb's to round-off.

Differences from fenicsx-ldrb, all in tie-breaking (so none where there is no tie):

- `closest_dofs` measures distances with the exact input coordinates (where the dofs are geometry
  nodes) and breaks ties (within `parallel.TIE_RTOL`) by the lexicographically smallest
  coordinates; fenicsx-ldrb takes the first dof of the lowest rank, which depends on the
  partition.
- The apex point of the Bayer apex-to-base problem is the maximum of the apex Poisson problem,
  ties (within `parallel.TIE_RTOL`) to the lexicographically largest coordinates (fenicsx-ldrb
  compares ``(value, x, y, z)`` tuples exactly).
- `find_apex` sums the valve points exactly (`math.fsum`, so in any order) over the owned facets,
  and breaks ties of the largest distance by the lexicographically smallest coordinates.
- Unknown marker names are ignored with a logged warning, as in fenicsx-ldrb, but logged once
  (rank 0, logger ``cardiac_coordinates``) instead of on every rank.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from mpi4py import MPI

import basix.ufl
import dolfinx
import numpy as np
import ufl

from .parallel import TIE_RTOL, dof_coordinates, gather, mean_edge_length, num_dofs
from .solvers import _solve, laplace

if TYPE_CHECKING:
    from .markers import Boundaries

logger = logging.getLogger("cardiac_coordinates")

__all__ = [
    "BAYER_MARKERS",
    "DOSTE_MARKERS",
    "apex_to_base",
    "bayer_laplacians",
    "bayer_markers",
    "closest_dofs",
    "doste_laplacians",
    "doste_markers",
    "endo_epi_laplace",
    "find_apex",
    "laplace_space",
]

#: fenicsx-ldrb's marker names of the Bayer problems (``mv`` and ``av`` accepted, not used)
BAYER_MARKERS = ("base", "lv", "rv", "epi", "apex", "mv", "av")
#: fenicsx-ldrb's marker names of the Doste problems
DOSTE_MARKERS = ("lv", "rv", "epi", "mv", "av", "tv", "pv")


# --- spaces and dofs ----------------------------------------------------------------------------


def geometry_degree(mesh: dolfinx.mesh.Mesh) -> int:
    """The degree of the coordinate element of the mesh."""
    domain = mesh.ufl_domain()
    assert domain is not None
    return int(domain.ufl_coordinate_element().degree)


def laplace_space(mesh: dolfinx.mesh.Mesh) -> dolfinx.fem.FunctionSpace:
    """The space of the fiber-method Laplace problems: Lagrange elements of the geometry's
    degree (fenicsx-ldrb's ``laplace_space``)."""
    return dolfinx.fem.functionspace(mesh, ("Lagrange", geometry_degree(mesh)))


def _dof_coordinates(V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """Coordinates of the dofs (owned and ghost), (n, 3). Collective.

    P1: the exact vertex coordinates (`parallel.dof_coordinates`). Lagrange of the geometry's
    degree: the exact geometry nodes when the dofs are the geometry nodes (checked against
    ``tabulate_dof_coordinates`` to 1e-8 mean edge lengths on all ranks), else
    ``tabulate_dof_coordinates`` (then only owned dofs may be compared between ranks).
    """
    if V.element.basix_element.degree == 1:
        return dof_coordinates(V)
    mesh = V.mesh
    n = num_dofs(V)
    tab = V.tabulate_dof_coordinates()[:n]
    cd = V.dofmap.list
    gd = mesh.geometry.dofmaps[0]
    gx = mesh.geometry.x
    out = np.full((n, 3), np.nan)
    ok = gd.shape == cd.shape
    if ok:
        out[cd.ravel(), : gx.shape[1]] = gx[gd.ravel(), :3]
        ok = not np.isnan(out).any()
    h = mean_edge_length(mesh)
    if ok:
        ok = bool(np.abs(out - tab).max(initial=0.0) <= 1e-8 * h)
    if mesh.comm.allreduce(ok, op=MPI.LAND):
        return out
    return tab


def _local_dofs_of_global(V: dolfinx.fem.FunctionSpace, index: int) -> np.ndarray:
    """The local (owned and ghost) dofs with global index ``index``."""
    local_to_global = V.dofmap.index_map.local_to_global(np.arange(num_dofs(V), dtype=np.int32))
    return np.flatnonzero(local_to_global == index).astype(np.int32)


def _pick(V: dolfinx.fem.FunctionSpace, x: np.ndarray, candidates: np.ndarray, largest: bool):
    """Among the owned ``candidates`` of all ranks, the dof with the lexicographically smallest
    (or largest) coordinates ``x``; its local dofs on this rank. Collective."""
    im = V.dofmap.index_map
    local = None
    if len(candidates):
        key, i = (max if largest else min)((tuple(map(float, x[i])), int(i)) for i in candidates)
        local = (key, int(im.local_to_global(np.array([i], dtype=np.int32))[0]))
    found = [c for c in V.mesh.comm.allgather(local) if c is not None]
    if not found:
        raise RuntimeError("no dof found")
    _, g = (max if largest else min)(found)
    return _local_dofs_of_global(V, g)


def closest_dofs(V: dolfinx.fem.FunctionSpace, point: Sequence[float] | np.ndarray) -> np.ndarray:
    """The local (owned and ghost) dofs of the node closest to ``point``. Collective.

    As fenicsx-ldrb's ``closest_dofs`` (the node is chosen among the owned nodes of all ranks and
    identified by its global index), but partition-independent: exact coordinates (see
    `_dof_coordinates`) and distances within `parallel.TIE_RTOL` of the smallest are ties, broken
    by the lexicographically smallest coordinates.
    """
    comm = V.mesh.comm
    n = V.dofmap.index_map.size_local
    x = _dof_coordinates(V)
    p = np.zeros(3)
    q = np.asarray(point, dtype=float).ravel()
    p[: len(q)] = q
    d = np.linalg.norm(x[:n] - p, axis=1)
    dmin = comm.allreduce(float(d.min(initial=np.inf)), op=MPI.MIN)
    tied = np.flatnonzero(d <= dmin * (1.0 + TIE_RTOL) + 1e-300)
    return _pick(V, x, tied, largest=False)


def _space_from_string(space: str, mesh: dolfinx.mesh.Mesh, dim: int) -> dolfinx.fem.FunctionSpace:
    """The function space named ``{family}_{degree}`` (fenicsx-ldrb 0.5.0's ``space_from_string``):
    family ``Lagrange``, ``P`` or ``CG``; ``DG``, ``dP`` or ``Discontinuous Lagrange``;
    ``Quadrature``, ``Q`` or ``Quad`` (default scheme); ``dim`` is 1 for a scalar space and 3
    for a vector space (the value shape of a quadrature space).

    Raises
    ------
    ValueError
        For an unknown family.
    """
    family, degree = space.split("_")
    kwargs: dict = {"degree": int(degree), "cell": mesh.basix_cell()}
    quadrature = family in ("Quadrature", "Q", "Quad")
    if dim > 1:
        kwargs["value_shape" if quadrature else "shape"] = (dim,)
    # The common base of the Lagrange and quadrature elements (basix narrows `element`'s return
    # type on newer versions, so the first assignment alone would be too narrow for mypy).
    el: basix.ufl._ElementBase
    if family in ("Lagrange", "P", "CG"):
        el = basix.ufl.element(family=basix.ElementFamily.P, discontinuous=False, **kwargs)
    elif family in ("Discontinuous Lagrange", "DG", "dP"):
        el = basix.ufl.element(family=basix.ElementFamily.P, discontinuous=True, **kwargs)
    elif quadrature:
        el = basix.ufl.quadrature_element(scheme="default", **kwargs)
    else:
        families = list(basix.ElementFamily.__members__.keys())
        raise ValueError(f"Unknown element family: {family}, available families: {families}")
    return dolfinx.fem.functionspace(mesh, el)


def _facets(ffun: dolfinx.mesh.MeshTags, markers: Sequence[int]) -> np.ndarray:
    return np.hstack([ffun.find(int(m)) for m in markers]).astype(np.int32)


def _locate(V: dolfinx.fem.FunctionSpace, ffun: dolfinx.mesh.MeshTags, markers: Sequence[int]):
    fdim = V.mesh.topology.dim - 1
    V.mesh.topology.create_connectivity(fdim, V.mesh.topology.dim)
    return dolfinx.fem.locate_dofs_topological(V, fdim, _facets(ffun, markers))


def _as_lists(markers: Mapping[str, Sequence[int] | int]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for name, values in markers.items():
        if isinstance(values, (int, np.integer)):
            out[name] = [int(values)]
        else:
            out[name] = [int(v) for v in values]
    return out


def _check(
    comm: MPI.Comm,
    markers: dict[str, list[int]],
    required: Sequence[str],
    known: Sequence[str],
    method: str,
) -> dict[str, list[int]]:
    """The known markers; unknown names are ignored with a warning (logged once, on rank 0), as
    in fenicsx-ldrb. Missing required markers raise `ValueError`."""
    unknown = sorted(set(markers) - set(known))
    if unknown and comm.rank == 0:
        logger.warning(
            "%s: ignoring unknown markers %s; fenicsx-ldrb's names are %s",
            method,
            unknown,
            list(known),
        )
    missing = [k for k in required if k not in markers]
    if missing:
        msg = f"{method}: missing markers {missing}, got {sorted(markers)}"
        if set(missing) & {"mv", "av", "tv", "pv"}:
            msg += " (Doste needs the CobivecoX valve markers)"
        raise ValueError(msg)
    return {k: v for k, v in markers.items() if k in known}


# --- Bayer (LDRB) -------------------------------------------------------------------------------


def _apex_point_dofs(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    base: Sequence[int],
    petsc_options: dict | None,
) -> np.ndarray:
    """The dofs at the apex point: the maximum of ``-div grad u = 1``, ``u = 1`` on the base
    (the point farthest from the base). Ties within `parallel.TIE_RTOL` go to the
    lexicographically largest coordinates."""
    mesh = V.mesh
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = v * dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(1.0)) * ufl.dx
    bc = dolfinx.fem.dirichletbc(1.0, _locate(V, ffun, base), V)
    uh = _solve(a, L, V, [bc], petsc_options, "bayer_apex_point")
    n = V.dofmap.index_map.size_local
    vals = uh.x.array[:n]
    vmax = mesh.comm.allreduce(float(vals.max(initial=-np.inf)), op=MPI.MAX)
    tied = np.flatnonzero(vals >= vmax - TIE_RTOL * abs(vmax))
    return _pick(V, _dof_coordinates(V), tied, largest=True)


def apex_to_base(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    base_markers: Sequence[int],
    apex_markers: Sequence[int] | None = None,
    petsc_options: dict | None = None,
) -> dolfinx.fem.Function:
    """The apex-to-base solution of the method of Bayer et al. (fenicsx-ldrb's
    ``ldrb.apex_to_base``): the Laplace equation with 0 at the apex and 1 on the base, in Lagrange
    of the geometry's degree (`laplace_space`). Collective.

    The apex is the facets marked ``apex_markers`` if given (Bayer et al. define it as a
    surface; use this for a slab or a cylinder), else the point farthest from the base: the
    maximum of ``-div grad u = 1``, ``u = 1`` on the base, ties to the lexicographically largest
    coordinates (`parallel.TIE_RTOL`), the same on any number of ranks.

    ``petsc_options`` default to `solvers.default_petsc_options`, with one direct retry of a failed
    solve.
    """
    V = laplace_space(mesh)
    base = [int(m) for m in base_markers]
    if apex_markers is None:
        apex_dofs = _apex_point_dofs(V, ffun, base, petsc_options)
    else:
        apex_dofs = _locate(V, ffun, [int(m) for m in apex_markers])
    return laplace(
        V, [(apex_dofs, 0.0), (_locate(V, ffun, base), 1.0)], petsc_options, "bayer_apex"
    )


def endo_epi_laplace(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    endo_marker: int,
    epi_marker: int,
    function_space: str = "P_1",
    petsc_options: dict | None = None,
) -> dolfinx.fem.Function:
    """The transmural Laplace solution: 0 on the facets marked ``endo_marker``, 1 on those marked
    ``epi_marker`` (cardiac-geometriesx's ``fibers.utils.laplace``). Collective.

    Solved in P1, with the Dirichlet values set exactly after the solve (the solver reaches them
    only to its tolerance), then interpolated into ``function_space`` (``"P_1"``, ``"DG_0"``,
    ``"Quadrature_4"``, ...; see `_space_from_string`) when that is not ``"P_1"``.
    ``petsc_options`` default to CG with GAMG, relative tolerance 1e-10 and an error when not
    converged (cardiac-geometriesx's ``LAPLACE_PETSC_OPTIONS``, `solvers.default_petsc_options`),
    with one direct retry of a failed solve.
    """
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    u = laplace(
        V,
        [(_locate(V, ffun, [endo_marker]), 0.0), (_locate(V, ffun, [epi_marker]), 1.0)],
        petsc_options,
        "endo_epi",
    )
    if function_space == "P_1":
        return u
    W = _space_from_string(function_space, mesh, dim=1)
    t = dolfinx.fem.Function(W)
    t.interpolate(dolfinx.fem.Expression(u, W.element.interpolation_points))
    return t


def bayer_laplacians(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: dict[str, list[int]],
    petsc_options: dict | None = None,
) -> dict[str, dolfinx.fem.Function]:
    """The Laplace solutions of the method of Bayer et al. (fenicsx-ldrb's
    ``ldrb.scalar_laplacians``). Collective.

    ``markers`` with fenicsx-ldrb's names: ``base``, ``lv``, ``epi`` (required), ``rv`` and
    ``apex`` (optional; ``mv`` and ``av`` are accepted and not used; other names are ignored with
    a logged warning). Returns, in Lagrange of the
    geometry's degree:

    - ``apex``: 0 at the apex, 1 on the base; the apex is the ``apex`` facets if given, else the
      point farthest from the base;
    - ``lv``, ``epi`` (and ``rv``): 1 on that surface and 0 on the other two (one) of them;
    - ``lv_rv`` (with ``rv``): 1 on ``lv`` and 0 on ``rv``.

    ``petsc_options`` default to `solvers.default_petsc_options` (fenicsx-ldrb's), with one direct
    retry of a failed solve.

    Raises
    ------
    ValueError
        If a required marker is missing (unknown names are ignored with a logged warning).
    """
    markers = _check(mesh.comm, _as_lists(markers), ("base", "lv", "epi"), BAYER_MARKERS, "Bayer")
    V = laplace_space(mesh)
    cases = [k for k in markers if k in ("rv", "lv", "epi")]

    def dofs(names: Sequence[str]) -> np.ndarray:
        return _locate(V, ffun, [m for k in names for m in markers[k]])

    solutions: dict[str, dolfinx.fem.Function] = {}
    apex = apex_to_base(mesh, ffun, markers["base"], markers.get("apex"), petsc_options)
    for case in cases:
        others = [k for k in cases if k != case]
        solutions[case] = laplace(
            V, [(dofs([case]), 1.0), (dofs(others), 0.0)], petsc_options, f"bayer_{case}"
        )
    solutions["apex"] = apex
    if "rv" in cases:
        solutions["lv_rv"] = laplace(
            V, [(dofs(["lv"]), 1.0), (dofs(["rv"]), 0.0)], petsc_options, "bayer_lv_rv"
        )
    return solutions


# --- Doste --------------------------------------------------------------------------------------


def find_apex(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    endo_markers: Sequence[int],
    valve_markers: Sequence[int],
) -> np.ndarray:
    """The apex of a ventricle: the geometry node on the endocardium farthest from the centre
    of the inflow valve (fenicsx-ldrb's ``doste.find_apex``). Collective.

    The centre is the mean of the geometry nodes of the valve facets (each node once per facet),
    summed exactly over the owned facets of all ranks; ties of the largest distance (within
    `parallel.TIE_RTOL`) go to the lexicographically smallest coordinates.
    """
    comm = mesh.comm
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    n_owned = mesh.topology.index_map(fdim).size_local

    def points(markers: Sequence[int]) -> np.ndarray:
        facets = _facets(ffun, markers)
        facets = facets[facets < n_owned]
        nodes = dolfinx.mesh.entities_to_geometry(mesh, fdim, facets)
        return mesh.geometry.x[nodes.reshape(-1)][:, :3]

    valve = gather(comm, points(valve_markers))
    if len(valve) == 0:
        raise ValueError(f"No facets marked with {list(valve_markers)}")
    centre = np.array([math.fsum(valve[:, j]) for j in range(3)]) / len(valve)

    endo = points(endo_markers)
    d = np.linalg.norm(endo - centre, axis=1)
    dmax = comm.allreduce(float(d.max(initial=-np.inf)), op=MPI.MAX)
    if dmax == -np.inf:
        raise ValueError(f"No facets marked with {list(endo_markers)}")
    tied = endo[d >= dmax * (1.0 - TIE_RTOL)]
    local = min((tuple(float(c) for c in p) for p in tied), default=None)
    best = min(c for c in comm.allgather(local) if c is not None)
    return np.asarray(best, dtype=np.float64)


def doste_laplacians(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: dict[str, list[int]],
    apex_lv: Sequence[float] | np.ndarray,
    apex_rv: Sequence[float] | np.ndarray | None = None,
    petsc_options: dict | None = None,
) -> dict[str, dolfinx.fem.Function]:
    """The Laplace solutions of the method of Doste et al. (fenicsx-ldrb's
    ``doste.scalar_laplacians``). Collective.

    ``markers`` with fenicsx-ldrb's names: ``lv``, ``epi``, ``mv``, ``av``, and for a
    biventricular mesh ``rv``, ``tv``, ``pv`` (the CobivecoX valves); other boundaries get zero
    Neumann conditions. ``apex_lv`` (and ``apex_rv``, required with ``rv``) are points; the
    closest dof is used (`closest_dofs`), see `find_apex`. Returns, in Lagrange of the geometry's
    degree, each named by its key:

    - ``phi``: -2 on ``lv``, 1 on ``rv``, 0 on ``epi``;
    - ``lv_rv`` (with ``rv``): 1 on ``lv``, 0 on ``rv``;
    - per ventricle (``lv``; ``rv``): ``psi_{v}_basal`` and ``psi_{v}_ot`` (0 at the apex, 1 on
      the inflow valve ``mv``/``tv`` and the outflow valve ``av``/``pv``) and ``w_{v}`` (1 at
      the apex and the inflow valve, 0 at the outflow valve).

    Raises
    ------
    ValueError
        If a marker (the valves of CobivecoX) is missing or ``apex_rv`` is missing with ``rv``
        (unknown names are ignored with a logged warning).
    """
    markers = _as_lists(markers)
    required = ["lv", "epi", "mv", "av"] + (["rv", "tv", "pv"] if "rv" in markers else [])
    markers = _check(mesh.comm, markers, required, DOSTE_MARKERS, "Doste")
    if "rv" in markers and apex_rv is None:
        raise ValueError("Doste: apex_rv is required with an rv marker")
    V = laplace_space(mesh)

    def dofs(name: str) -> np.ndarray:
        return _locate(V, ffun, markers[name])

    transmural = [(dofs("lv"), -2.0), (dofs("epi"), 0.0)]
    ventricles: dict[str, tuple[str, str, Sequence[float] | np.ndarray]] = {
        "lv": ("mv", "av", apex_lv)
    }
    if "rv" in markers:
        assert apex_rv is not None
        transmural.append((dofs("rv"), 1.0))
        ventricles["rv"] = ("tv", "pv", apex_rv)

    def solve(conditions, name: str) -> dolfinx.fem.Function:
        u = laplace(V, conditions, petsc_options, f"doste_{name}")
        u.name = name
        return u

    solutions = {"phi": solve(transmural, "phi")}
    if "rv" in markers:
        solutions["lv_rv"] = solve([(dofs("lv"), 1.0), (dofs("rv"), 0.0)], "lv_rv")
    for v, (inflow, outflow, apex) in ventricles.items():
        a, i, o = closest_dofs(V, apex), dofs(inflow), dofs(outflow)
        solutions[f"psi_{v}_basal"] = solve([(a, 0.0), (i, 1.0)], f"psi_{v}_basal")
        solutions[f"psi_{v}_ot"] = solve([(a, 0.0), (o, 1.0)], f"psi_{v}_ot")
        solutions[f"w_{v}"] = solve([(a, 1.0), (i, 1.0), (o, 0.0)], f"w_{v}")
    return solutions


# --- markers from the package's boundaries ------------------------------------------------------


def bayer_markers(b: Boundaries) -> dict[str, list[int]]:
    """fenicsx-ldrb's Bayer markers from resolved boundaries: ``lv``, ``rv``, ``epi`` and
    ``base`` = BASE (if present) plus the valves MV, AV, TV, PV (as fenicsx-ldrb's
    ``transform_markers`` for the UKB names)."""
    base = ([b.base] if b.base is not None else []) + list(b.valves.values())
    return {"lv": [b.lv_endo], "rv": [b.rv_endo], "epi": [b.epi], "base": base}


def doste_markers(b: Boundaries) -> dict[str, list[int]]:
    """fenicsx-ldrb's Doste markers from resolved boundaries (BASE, if present, is not used).

    Raises
    ------
    ValueError
        Without the four CobivecoX valves.
    """
    if len(b.valves) != 4:
        raise ValueError(
            "Doste needs the CobivecoX markers (all four valves MV, AV, TV and PV); "
            f"got valves {sorted(b.valves)}"
        )
    return {
        "lv": [b.lv_endo],
        "rv": [b.rv_endo],
        "epi": [b.epi],
        **{k: [t] for k, t in b.valves.items()},
    }
