"""`compute`: the UVC of a biventricular mesh in one call (Bayer 2018, as Cobiveco's ``@uvc``).

The call order is ``@uvc``'s ``computeAll`` (without its mesh preparation), each step in its own
module, see there:

1. `septum.rv_septum`: the RV septum (an ``RV_SEPTUM`` marker, else the ridge Laplace, or the
   paper's region growing with ``septum_method="normals"``);
2. `split.split`: ν and the LV/RV submeshes;
3. `transmural.rho`: ρ per ventricle;
4. `apicobasal.z`: z (the apex from `apicobasal.apex_point`);
5. `rotational`: φ in the LV (`_rotational_lv`) and in the RV (`phi_rv`), joined by `split.fill`;
6. ``phi_sin`` and ``phi_cos`` are the sine and cosine of φ.

A mesh with valves gets the valve bridges of Bayer 2018 §2.9.2 by default (author's decision;
``bridges=()`` turns them off): the LV bridge (MV-AV) and the RV bridge (TV-PV) are cut off and get
their own z and φ (`bridges`): z = 1 on the free-wall ring, 1.25 on the septal ring, φ = -π on the
MV / TV and +π on the AV / PV; the ventricles' base is then the rings and the valve rims outside
the bridges (``info["base_from_valves"]`` is False), ρ in a bridge is its own Laplace solution (0
on the ventricle's endocardium, 1 on its outer surface, EPI or BASE, the ventricle's ρ on the ring,
`bridges.bridge_rho`) and ν = -1 on the LV bridge, +1 on the RV bridge; ``UVC.bridge`` is 1 on the
LV bridge's vertices, 2 on the RV bridge's and 0 elsewhere. The two bridges share no cell; they
may touch at ring vertices (``info["bridges_shared_vertices"]``), which take the RV bridge's
values, except that a vertex on a valve rim keeps its own bridge's φ (-π or +π). If a cut fails
(a `bridges.BridgePathError`), one warning is logged, ``info["bridge_fallback"][<"lv" or "rv">]``
records why, and that bridge's valve facets stay in the base; the other bridge is unaffected.

With ``bridges=()`` and no ``BASE`` marker all valve facets are the base of the ventricles, as
``@uvc`` does for an input surface without a separate base (``info["base_from_valves"]`` is True,
``UVC.bridge`` is None); the reference comparison with ``@uvc`` runs so.

**LV-only meshes.** A mesh without an RV endocardium marker (`inputs.is_lv_only`) is LV-only
(``info["geometry"]`` is ``"lv"``, else ``"biv"``; detected from the markers, no flag): LV_ENDO,
EPI, BASE or MV and AV, optionally RV_SEPTUM and SEPTAL_BRIDGE (`inputs.lv_boundaries`). If the
mesh has boundary facets that carry none of these markers (a BiV mesh whose RV_ENDO was
forgotten?), one warning gives their number (``info["untagged_boundary_facets"]``). The steps
(`_compute_lv`): the long axis (`bridges.lv_long_axis`), the anchor of φ
(`lv_rotational.phi_anchor`, from ``septum_point``, else RV_SEPTUM or SEPTAL_BRIDGE, else AV,
else a fixed axis; ``anterior_point`` sets the sign), the LV bridge (`_lv_bridges`, by default on
a mesh with MV and AV), the apex (`apicobasal.lv_apex_point`), z (`apicobasal.z_lv`, the base
with the bridge cut off as above), ρ (`transmural.rho_lv`; in the bridge `bridges.bridge_rho`
with EPI, BASE and the RV-facing surfaces as its outer surface), the centreline from z on the
ventricle (`lv_rotational.centreline`), φ around it (`lv_rotational.phi_lv`); on the bridge z,
ρ and φ are the bridge's, as above. ν = -1 everywhere; ``septum_facets`` is empty and
``laplace`` holds ``z`` only.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np

from ..bridges import VENTRICLE_VALVES, BridgePathError
from ..cells import check_supported
from ..parallel import canonical_ids, dof_coordinates, gather, owned_to_ghosts
from .apicobasal import apex_point, lv_apex_point, z, z_lv
from .bridges import (
    ValveBridge,
    biv_bridge,
    biv_cut_inputs,
    bridge_rho,
    lv_bridge,
    lv_long_axis,
)
from .inputs import (
    LVBoundaries,
    boundaries,
    is_lv_only,
    lv_boundaries,
    untagged_boundary_facets,
)
from .lv_rotational import Anchor, centreline, phi_anchor, phi_lv, sign_check
from .result import UVC
from .rotational import _rotational_lv, phi_rv
from .septum import T_SEPT, SeptumMethod, rv_septum
from .split import _facet_mask, _owned_facets, fill, split
from .transmural import rho, rho_lv

__all__ = ["BRIDGES", "compute"]

logger = logging.getLogger("cardiac_coordinates")

#: the valve bridges `compute` can cut off (``bridges``), with their valves and ``UVC.bridge`` value
BRIDGES = ("lv", "rv")
_BRIDGE_VALUE = {"lv": 1.0, "rv": 2.0}
_BRIDGE_NU = {"lv": -1, "rv": 1}


def _point(name: str, value: Sequence[float] | np.ndarray | None) -> np.ndarray | None:
    """``value`` as three finite floats, or None; a ValueError otherwise (every rank alike)."""
    if value is None:
        return None
    p = np.asarray(value, dtype=float).ravel()
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be three finite numbers, got {value!r}")
    return p


def _to_parent(sub: Any, V: dolfinx.fem.FunctionSpace, f: dolfinx.fem.Function, name: str):
    """A submesh function as a function on the whole mesh: its values on the submesh vertices,
    0 elsewhere (matched by canonical vertex id; collective)."""
    comm = V.mesh.comm
    canon = canonical_ids(V)
    ns = sub.V.dofmap.index_map.size_local
    c = gather(comm, canon[sub.parent_dofs[:ns]])
    v = gather(comm, np.asarray(f.x.array, dtype=float)[:ns])
    o = np.argsort(c)
    c, v = c[o], v[o]
    n = V.dofmap.index_map.size_local
    out = np.zeros(canon.size)
    pos = np.minimum(np.searchsorted(c, canon[:n]), max(c.size - 1, 0))
    found = (c[pos] == canon[:n]) if c.size else np.zeros(n, dtype=bool)
    out[:n][found] = v[pos[found]]
    g = dolfinx.fem.Function(V, name=name)
    g.x.array[:] = owned_to_ghosts(V, out)
    return g


def _field(V: dolfinx.fem.FunctionSpace, values: np.ndarray, name: str) -> dolfinx.fem.Function:
    f = dolfinx.fem.Function(V, name=name)
    f.x.array[:] = values
    return f


def _bridges(V, ffun, b, s, septum, which, petsc_options, info) -> dict[str, ValveBridge]:
    """`bridges.biv_bridge` for each of ``which``; a bridge whose cut fails is left out (one
    warning each, recorded in ``info["bridge_fallback"]``), the others are unaffected. The cut
    inputs are computed once. The two bridges must share no cell (shared vertices are allowed and
    take the RV bridge's values, but for φ on a valve rim, see `compute`); if they share a cell,
    the RV bridge falls back."""
    out: dict[str, ValveBridge] = {}
    if not which:
        return out
    inputs = biv_cut_inputs(V, ffun, b, petsc_options)
    for v in which:
        try:
            out[v] = biv_bridge(V, ffun, b, s, septum, v, petsc_options, cut_inputs=inputs)
        except BridgePathError as e:  # raised on every rank together
            _fallback(V, v, str(e), info)
    if "lv" in out and "rv" in out:
        comm = V.mesh.comm
        n_cells = V.mesh.topology.index_map(V.mesh.topology.dim).size_local
        both = out["lv"].cells & out["rv"].cells
        overlap = int(comm.allreduce(int(np.count_nonzero(both[:n_cells]))))
        if overlap:  # never measured: the RV bridge falls back
            del out["rv"]
            _fallback(V, "rv", f"the RV bridge shares {overlap} cells with the LV bridge", info)
        else:
            # the bridges may touch: the LV bridge's AV collar can reach the RV cut on the
            # epicardium between the aortic and the pulmonary root (2 vertices on the UKB mean
            # shape); those vertices are on both rings and take the RV bridge's values
            n = V.dofmap.index_map.size_local
            shared = out["lv"].vertices & out["rv"].vertices
            info["bridges_shared_vertices"] = int(comm.allreduce(int(np.count_nonzero(shared[:n]))))
    for v, br in out.items():
        info.setdefault("bridges", {})[v] = br.info
    return out


def _lv_bridges(
    V, ffun, b: LVBoundaries, long_axis, anchor: Anchor, petsc_options, info
) -> dict[str, ValveBridge]:
    """The LV bridge of an LV-only mesh: `bridges.lv_bridge` with the epicardium and the surfaces
    that faced the RV as the bridge's outer surface. The ring's septal side is the RV-facing
    surfaces' vertices, or, on a mesh without them, the LV endocardial vertices on the negative
    side of the plane through the endocardium's centre of area (``anchor.info["centre"]``, the
    one `lv_rotational.phi_anchor` projects from) spanned by the long axis and the anchor
    direction: ``anchor.sign * ((x - c) . cross(anchor.direction, long_axis)) < 0``; the side
    test uses the straight ``long_axis``. A failed cut gives ``{}`` (one
    warning, ``info["bridge_fallback"]["lv"]``, the valves are the base), else ``{"lv": bridge}``
    and ``info["bridges"]["lv"]``. Collective."""
    mesh = V.mesh
    if b.rv_facing:
        septal = _facet_mask(V, _owned_facets(mesh, ffun, b.rv_facing))
    else:
        side = anchor.sign * (
            (dof_coordinates(V) - np.asarray(anchor.info["centre"]))
            @ np.cross(anchor.direction, long_axis)
        )
        septal = _facet_mask(V, _owned_facets(mesh, ffun, [b.lv_endo])) & (side < 0)
    try:
        br = lv_bridge(
            V,
            ffun,
            b.cobiveco(),
            long_axis,
            septal,
            outer=[b.epi, *b.rv_facing],
            petsc_options=petsc_options,
        )
    except BridgePathError as e:  # raised on every rank together
        _fallback(V, "lv", str(e), info)
        return {}
    info.setdefault("bridges", {})["lv"] = br.info
    return {"lv": br}


def _fallback(V, ventricle: str, reason: str, info: dict) -> None:
    """One warning (rank 0) and ``info["bridge_fallback"][ventricle]`` for a failed cut."""
    valves = " and ".join(k.upper() for k in VENTRICLE_VALVES[ventricle])
    if V.mesh.comm.rank == 0:
        logger.warning(
            "UVC: the %s valve bridge could not be cut (%s); the %s facets are the base instead",
            ventricle.upper(),
            reason,
            valves,
        )
    info.setdefault("bridge_fallback", {})[ventricle] = reason


def _bridge_base(V, ffun, b, brs: Sequence[ValveBridge]) -> np.ndarray:
    """The ventricles' base with the bridges cut off: their rings and the BASE and valve vertices
    that are not inside a bridge (bool per local dof)."""
    tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
    base = _facet_mask(V, _owned_facets(V.mesh, ffun, tags))
    for br in brs:
        base &= ~(br.vertices & ~br.ring)
    for br in brs:
        base |= br.ring
    return base


def _which_bridges(
    bridges: Sequence[str] | None, has: Mapping[str, bool], lv_only: bool = False
) -> tuple[str, ...]:
    """The ``bridges`` argument of `compute` checked, in canonical order without duplicates;
    None gives the bridges whose valves the mesh has (``has``). A ValueError for an unknown
    bridge, a bridge without its valves, or ``"rv"`` on an LV-only mesh (``lv_only``)."""
    if bridges is None:  # author's decision: bridges by default on valve meshes
        bridges = tuple(v for v in BRIDGES if has[v])
    bridges = tuple(bridges) if not isinstance(bridges, str) else (bridges,)
    unknown = sorted(set(bridges) - set(BRIDGES))
    if unknown:
        raise ValueError(f"unknown bridges {unknown}; choose from {list(BRIDGES)}")
    if lv_only and "rv" in bridges:
        raise ValueError("the RV bridge needs a biventricular mesh; this mesh is LV-only")
    bridges = tuple(v for v in BRIDGES if v in bridges)  # canonical order, no duplicates
    for v in bridges:
        if not has[v]:
            valves = " and ".join(k.upper() for k in VENTRICLE_VALVES[v])
            raise ValueError(f"the {v.upper()} bridge needs the {valves} markers")
    return bridges


def compute(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    *,
    names: Mapping[str, str] | None = None,
    apex: Sequence[float] | np.ndarray | None = None,
    septum_seed: Sequence[float] | np.ndarray | None = None,
    septum_method: SeptumMethod | None = None,
    t_sept: float | None = None,
    z_fronts: str = "single",
    bridges: Sequence[str] | None = None,
    septum_point: Sequence[float] | np.ndarray | None = None,
    anterior_point: Sequence[float] | np.ndarray | None = None,
    petsc_options: dict | None = None,
) -> UVC:
    """Compute the Universal Ventricular Coordinates of a biventricular or LV-only mesh.
    Collective.

    Parameters
    ----------
    mesh
        Tetrahedral or hexahedral mesh, of any geometry degree; any unit (tolerances are
        relative to the mean edge length). The coordinates are P1 (Q1 on hexahedra) on its
        vertices.
    ffun
        Facet tags of the boundary surfaces.
    markers
        ``name -> (tag, dim)`` or ``name -> [tag]``, with LV_ENDO, RV_ENDO, EPI and BASE (or the
        four valves MV, AV, TV, PV; without BASE all valve facets are the base, as ``@uvc``) and
        optionally RV_SEPTUM (`uvc.inputs.boundaries`). Without RV_ENDO the mesh is LV-only:
        LV_ENDO, EPI and BASE or MV and AV, optionally RV_SEPTUM and SEPTAL_BRIDGE
        (`uvc.inputs.lv_boundaries`, module docstring).
    names
        Remaps marker names per key, e.g. ``{"lv_endo": "LV", "rv_septum": "SEPTUM"}`` (LV-only
        also ``"septal_bridge"``).
    apex
        The apex point (3,) z starts from (`apicobasal.apex_point`); default Cobiveco's apex.
        LV-only: snapped to the nearest epicardial vertex (`apicobasal.lv_apex_point`); default
        the epicardial vertex farthest from the base along the long axis.
    septum_seed
        A point (3,) near the septum, the seed of ``septum_method="normals"`` (`septum.rv_septum`).
        Biventricular meshes only.
    septum_method, t_sept
        How the RV septum is found when there is no RV_SEPTUM marker (`septum.rv_septum`):
        ``"laplace"`` (the default, None) or ``"normals"``; ``t_sept`` (default `septum.T_SEPT`)
        and ``septum_seed`` need ``septum_method="normals"``. Biventricular meshes only.
    z_fronts
        ``"single"`` (default): z measures the true shortest distance to the base (Bayer 2018 §2.4);
        ``"per_source"``: ``@uvc``'s one fast-marching front per base vertex, which differs from it
        by at most 0.0086 in z on the reference meshes (docs/differences.md).
    bridges
        The valve bridges to cut off (Bayer 2018 §2.9.2, `bridges`): ``"lv"``, the LV bridge
        (needs MV and AV), ``"rv"``, the RV bridge (needs TV and PV), both, or ``()``, none (all
        valve facets are the base, as ``@uvc``). Default (None): the bridges whose valves the mesh
        has (``("lv", "rv")`` on a mesh with the four valves, ``()`` on a flat base). LV-only:
        ``("lv",)`` or ``()``, default ``("lv",)`` with MV and AV.
    septum_point
        LV-only meshes: a point (3,) whose direction from the long axis is φ = 0
        (`lv_rotational.phi_anchor`); default the RV septum's centre, else the septal bridge's,
        else the aortic valve's, else a fixed axis.
    anterior_point
        LV-only meshes: a point (3,) on the side of φ > 0; default the anterior side by the
        hearts' chirality (`lv_rotational.CHIRALITY`).
    petsc_options
        PETSc options of every Laplace solve (default `solvers.default_petsc_options`).

    Returns
    -------
    UVC
        ``laplace`` holds the raw solutions: ``nu`` (the split Laplace), ``z`` (the apicobasal
        Laplace solution) and ``lap1`` to ``lap4`` (the intermediate solutions of φ in the LV),
        the last four as functions on the whole mesh, 0 outside the LV submesh. ``options``
        records the inputs (``names``, ``apex_given`` and ``apex``, ``septum_method``,
        ``t_sept``, ``septum_seed``, ``z_fronts``, ``bridges``, ``septum_point``,
        ``anterior_point``, ``petsc_options``; the options a geometry does not take are None);
        ``info`` the choices made and the fallbacks taken (JSON-able): ``geometry`` (``"biv"``
        or ``"lv"``), ``bridges`` (per bridge cut: the counts of
        `bridges.ValveBridge`), ``bridges_shared_vertices`` (with both bridges: the vertices on
        both), ``bridge_fallback`` (per bridge that could not be cut: why),
        ``septum_method`` (and ``septum_fallback``), ``septum_empty``,
        ``apex_method``, ``apex``, the apex and geodesic entries of `apicobasal.z`,
        ``junction_split`` (per curve: ``threshold``, ``pieces`` or ``pca``), ``junction_fallback``,
        the ``rv_interface_*`` counts and ``base_from_valves`` (True when
        all valve facets are the base: a recorded choice, no warning). Every fallback also logs
        one warning (rank 0, logger ``cardiac_coordinates``).

        On an LV-only mesh ``laplace`` holds ``z`` only, ``nu`` is -1, ``septum_facets`` is
        empty, and ``info`` has, besides ``geometry``, the bridge entries, ``base_from_valves``,
        ``apex_method``, ``apex``, ``rho_clipped`` (as BiV, `transmural.rho_lv`) and the entries
        of `apicobasal.z_lv`:
        ``untagged_boundary_facets`` (the boundary facets without any of the markers),
        ``phi_anchor`` (`lv_rotational.Anchor.info`: ``clue``, ``direction``, ``sign``,
        ``sign_rule``, ..., and ``phi_sign_check`` when the markers' RV septum anchors φ and
        `lv_rotational.sign_check` applies), ``centreline_levels`` (the z bins of the
        centreline) and ``centreline_held_from`` (the z from which its centre is held, None
        if nowhere).

    Raises
    ------
    ValueError
        For missing, misnamed or partial markers, an unknown ``septum_method``, a ``t_sept`` that
        is not positive, a ``septum_seed`` or ``t_sept`` without ``septum_method="normals"``, a
        ``z_fronts`` other than the two, or an ``apex`` or ``septum_seed`` that is not a finite
        point, or ``bridges`` with an unknown bridge or without its valves, ``septum_point`` or
        ``anterior_point`` on a biventricular mesh, ``septum_method``, ``t_sept``,
        ``septum_seed`` or the RV bridge on an LV-only mesh, a ``septum_point`` or
        ``anterior_point`` that is not a finite point:
        checked before any solve, on every rank (a ``septum_point`` on the long axis, or an
        ``anterior_point`` in the plane of the axis and the anchor, before any solve too, from
        `lv_rotational.phi_anchor`). Also, from the steps, for a
        mesh whose septum is so thin
        that the LV has no interface inside the mesh (no junction curves, such as a one-cell-thick
        septum), and the other cases named in `rotational` and `apicobasal` (on every rank).
    """
    from .. import __version__

    check_supported(mesh)
    if is_lv_only(markers, names):
        return _compute_lv(
            mesh,
            ffun,
            markers,
            names=names,
            apex=apex,
            septum_seed=septum_seed,
            septum_method=septum_method,
            t_sept=t_sept,
            z_fronts=z_fronts,
            bridges=bridges,
            septum_point=septum_point,
            anterior_point=anterior_point,
            petsc_options=petsc_options,
        )
    # everything that depends on the arguments only is checked before any solve
    b = boundaries(markers, names)
    lv_args = [
        k
        for k, v in (("septum_point", septum_point), ("anterior_point", anterior_point))
        if v is not None
    ]
    if lv_args:
        verb = "applies" if len(lv_args) == 1 else "apply"
        raise ValueError(
            f"{' and '.join(lv_args)} {verb} to LV-only meshes (without an RV endocardium "
            "marker), not to a biventricular mesh"
        )
    apex_p = _point("apex", apex)
    seed_p = _point("septum_seed", septum_seed)
    if septum_method is None:
        septum_method = "laplace"
    if septum_method not in ("laplace", "normals"):
        raise ValueError(f"septum_method must be 'laplace' or 'normals', got {septum_method!r}")
    if septum_method != "normals":  # as the CLI's --septum-seed / --t-sept
        given = [k for k, v in (("septum_seed", septum_seed), ("t_sept", t_sept)) if v is not None]
        if given:
            verb = "needs" if len(given) == 1 else "need"
            raise ValueError(f"{' and '.join(given)} {verb} septum_method='normals'")
    if t_sept is None:
        t_sept = T_SEPT
    if not t_sept > 0.0:
        raise ValueError(f"t_sept must be positive, got {t_sept}")
    if z_fronts not in ("single", "per_source"):
        raise ValueError(f"z_fronts must be 'single' or 'per_source', got {z_fronts!r}")
    has = {v: all(getattr(b, k) is not None for k in VENTRICLE_VALVES[v]) for v in BRIDGES}
    bridges = _which_bridges(bridges, has)

    info: dict[str, Any] = {"base_from_valves": b.base is None}  # updated after the cut
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    septum = rv_septum(mesh, ffun, b, septum_method, t_sept, seed_p, info, petsc_options)
    s = split(V, ffun, b, septum, petsc_options, info)
    brs = _bridges(V, ffun, b, s, septum, bridges, petsc_options, info)
    info["base_from_valves"] = b.base is None and not brs
    # ρ and φ are filled with each bridge on its ventricle's side (ν = -1 LV, +1 RV)
    s_fill = s
    base = None
    if brs:
        side = s.side.copy()
        for v, br in brs.items():
            side[br.vertices] = _BRIDGE_NU[v]
        s_fill = dataclasses.replace(s, side=side, nu=_field(V, side.astype(float), "nu"))
        base = _bridge_base(V, ffun, b, list(brs.values()))
    rho_f = rho(s_fill, ffun, b, septum, petsc_options)
    # the Laplace solutions can leave [0, 1] at a few vertices (``@uvc``'s do too)
    raw = rho_f.x.array.copy()
    rho_f.x.array[:] = np.clip(raw, 0.0, 1.0)
    change = float(np.max(np.abs(raw - rho_f.x.array), initial=0.0))
    info["rho_clipped"] = float(mesh.comm.allreduce(change, op=MPI.MAX))
    rho_vent = rho_f.x.array.copy()  # the ring values of each bridge's ρ solve
    for br in brs.values():
        on = br.vertices
        rho_f.x.array[on] = bridge_rho(V, ffun, b, br, rho_vent, petsc_options, info=info)[on]
    apex_used = apex_point(V, ffun, b, apex_p, petsc_options, info)
    z_f, z_laplace = z(
        V,
        ffun,
        b,
        s,
        apex_used,
        petsc_options,
        info,
        septum_facets=septum,
        fronts=z_fronts,
        base=base,
    )
    rot = _rotational_lv(s, ffun, b, septum, z_laplace, apex_used, petsc_options, info)
    phi_rv_values = phi_rv(s, rot, petsc_options, info)
    phi_values = fill(s_fill, rot.phi, phi_rv_values)
    bridge = None
    if bridges:
        bridge = _field(V, np.zeros(phi_values.size), "bridge")
    for v, br in brs.items():
        on = br.vertices
        z_f.x.array[on] = br.z[on]
        phi_values[on] = br.phi[on]
        assert bridge is not None
        bridge.x.array[on] = _BRIDGE_VALUE[v]
    # a vertex shared by both bridges takes the RV bridge's values, but a valve rim keeps its own
    # bridge's φ (author's ruling, 2026-12-02): -π / +π stays on every MV / AV and TV / PV vertex
    for br in brs.values():
        rim = br.inflow_rim | br.outflow_rim
        phi_values[rim] = br.phi[rim]

    phi = _field(V, phi_values, "phi")
    laplace = {
        "nu": s.laplace,
        "z": z_laplace,
        **{f"lap{i}": _to_parent(s.lv, V, getattr(rot, f"lap{i}"), f"lap{i}") for i in range(1, 5)},
    }
    for key, f in laplace.items():
        f.name = key
    info["geometry"] = "biv"  # added last: base_from_valves stays the first entry
    z_f.name = "z"
    rho_f.name = "rho"
    return UVC(
        mesh=mesh,
        ffun=ffun,
        markers={k: tuple(int(t) for t in v) for k, v in markers.items()},
        laplace=laplace,
        options={
            "names": dict(names or {}),
            "apex_given": apex_p is not None,
            "apex": None if apex_p is None else [float(v) for v in apex_p],
            "septum_method": septum_method,
            "t_sept": float(t_sept),
            "septum_seed": None if seed_p is None else [float(v) for v in seed_p],
            "z_fronts": z_fronts,
            "bridges": list(bridges),
            "septum_point": None,
            "anterior_point": None,
            "petsc_options": None if petsc_options is None else dict(petsc_options),
        },
        version=__version__,
        z=z_f,
        rho=rho_f,
        phi=phi,
        nu=s_fill.nu,
        phi_sin=_field(V, np.sin(phi_values), "phi_sin"),
        phi_cos=_field(V, np.cos(phi_values), "phi_cos"),
        bridge=bridge,
        septum_facets=np.asarray(septum, dtype=np.int32),
        apex=np.asarray(apex_used, dtype=float),
        info=info,
    )


def _compute_lv(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    *,
    names: Mapping[str, str] | None,
    apex: Sequence[float] | np.ndarray | None,
    septum_seed: Sequence[float] | np.ndarray | None,
    septum_method: SeptumMethod | None,
    t_sept: float | None,
    z_fronts: str,
    bridges: Sequence[str] | None,
    septum_point: Sequence[float] | np.ndarray | None,
    anterior_point: Sequence[float] | np.ndarray | None,
    petsc_options: dict | None,
) -> UVC:
    """`compute` on an LV-only mesh (the module docstring, "LV-only meshes"). Collective."""
    from .. import __version__

    # everything that depends on the arguments only is checked before any solve
    b = lv_boundaries(markers, names)
    biv_args = [
        k
        for k, v in (
            ("septum_method", septum_method),
            ("septum_seed", septum_seed),
            ("t_sept", t_sept),
        )
        if v is not None
    ]
    if biv_args:
        verb = "applies" if len(biv_args) == 1 else "apply"
        raise ValueError(
            f"{' and '.join(biv_args)} {verb} to biventricular meshes (the RV septum); this mesh "
            "has no RV endocardium marker and is LV-only"
        )
    apex_p = _point("apex", apex)
    septum_p = _point("septum_point", septum_point)
    anterior_p = _point("anterior_point", anterior_point)
    if z_fronts not in ("single", "per_source"):
        raise ValueError(f"z_fronts must be 'single' or 'per_source', got {z_fronts!r}")
    which = _which_bridges(
        bridges, {"lv": b.mv is not None and b.av is not None, "rv": False}, lv_only=True
    )

    comm = mesh.comm
    info: dict[str, Any] = {"base_from_valves": b.base is None, "geometry": "lv"}
    tags = [t for t in (b.lv_endo, b.epi, b.base, b.mv, b.av) if t is not None] + b.rv_facing
    untagged = untagged_boundary_facets(mesh, ffun, tags)
    info["untagged_boundary_facets"] = untagged
    if untagged and comm.rank == 0:
        rv_endo = dict(names or {}).get("rv_endo", "RV_ENDO")
        logger.warning(
            "UVC: %d boundary facets carry none of the given markers; the mesh was taken as "
            "LV-only (no %s marker): if it is biventricular, give its RV endocardium",
            untagged,
            rv_endo,
        )
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    long_axis = lv_long_axis(V, ffun, b.cobiveco())
    anchor = phi_anchor(V, ffun, b, long_axis, septum_point=septum_p, anterior_point=anterior_p)
    brs = _lv_bridges(V, ffun, b, long_axis, anchor, petsc_options, info) if which else {}
    info["base_from_valves"] = b.base is None and not brs
    base = _bridge_base(V, ffun, b, list(brs.values())) if brs else None
    apex_used = lv_apex_point(V, ffun, b, long_axis, apex_p, info)
    z_f, z_laplace = z_lv(V, ffun, b, apex_used, petsc_options, info, fronts=z_fronts, base=base)
    rho_f = rho_lv(V, ffun, b, petsc_options, info)
    # the bridge's z and ρ (its ρ with the ventricle's on the ring, as BiV); the centreline then
    # sees the ventricle only (it leaves out the facets with z > 1)
    rho_vent = rho_f.x.array.copy()
    outer = [t for t in (b.epi, b.base) if t is not None] + b.rv_facing
    for br in brs.values():
        on = br.vertices
        values = bridge_rho(
            V, ffun, b.cobiveco(), br, rho_vent, petsc_options, outer=outer, info=info
        )
        rho_f.x.array[on] = values[on]
        z_f.x.array[on] = br.z[on]
    line = centreline(V, ffun, b, z_f, long_axis)
    info["centreline_levels"] = int(line.n_levels)
    info["centreline_held_from"] = line.held_from
    # the mirror check (`sign_check`) for the septal anchor of the markers; a user's sign needs none
    if anchor.clue == "rv_septum" and anchor.info["sign_rule"] != "anterior_point":
        sign_check(anchor, line, b, V, ffun)
    info["phi_anchor"] = anchor.info
    phi_values = phi_lv(V, z_f, line, anchor).x.array.copy()
    bridge = _field(V, np.zeros(phi_values.size), "bridge") if which else None
    for v, br in brs.items():
        on = br.vertices
        phi_values[on] = br.phi[on]
        assert bridge is not None
        bridge.x.array[on] = _BRIDGE_VALUE[v]

    z_laplace.name = "z"
    z_f.name = "z"
    rho_f.name = "rho"
    return UVC(
        mesh=mesh,
        ffun=ffun,
        markers={k: tuple(int(t) for t in v) for k, v in markers.items()},
        laplace={"z": z_laplace},
        options={
            "names": dict(names or {}),
            "apex_given": apex_p is not None,
            "apex": None if apex_p is None else [float(v) for v in apex_p],
            "septum_method": None,
            "t_sept": None,
            "septum_seed": None,
            "z_fronts": z_fronts,
            "bridges": list(which),
            "septum_point": None if septum_p is None else [float(v) for v in septum_p],
            "anterior_point": None if anterior_p is None else [float(v) for v in anterior_p],
            "petsc_options": None if petsc_options is None else dict(petsc_options),
        },
        version=__version__,
        z=z_f,
        rho=rho_f,
        phi=_field(V, phi_values, "phi"),
        nu=_field(V, -np.ones(phi_values.size), "nu"),
        phi_sin=_field(V, np.sin(phi_values), "phi_sin"),
        phi_cos=_field(V, np.cos(phi_values), "phi_cos"),
        bridge=bridge,
        septum_facets=np.empty(0, dtype=np.int32),
        apex=np.asarray(apex_used, dtype=float),
        info=info,
    )
