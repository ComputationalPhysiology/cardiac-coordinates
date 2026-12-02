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

A mesh with valves gets the LV valve bridge of Bayer 2018 §2.9.2 by default (author's decision;
``bridges=()`` turns it off): it is cut off and gets its own z and φ (`bridges`): z = 1 on its
free-wall ring, 1.25 on its septal ring, φ = -π on the MV and +π on the AV; the ventricles' base is
then the bridge's ring and the valve rims outside the bridge (``info["base_from_valves"]`` is
False), ρ in the bridge is its own Laplace solution (0 on the LV endocardium, 1 on its outer
surface, EPI or BASE, the ventricle's ρ on the ring, `bridges.bridge_rho`) and ν = -1 on it;
``UVC.bridge`` is 1 on the bridge's vertices and 0 elsewhere. If the cut fails (a
`bridges.BridgePathError`), one warning is logged, ``info["bridge_fallback"]["lv"]`` records why,
and the valve facets stay the base for that bridge (``UVC.bridge`` is 0 everywhere).

With ``bridges=()`` and no ``BASE`` marker all valve facets are the base of the ventricles, as
``@uvc`` does for an input surface without a separate base (``info["base_from_valves"]`` is True,
``UVC.bridge`` is None); the reference comparison with ``@uvc`` runs so.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import dolfinx
import numpy as np

from ..bridges import BridgePathError
from ..parallel import canonical_ids, gather, owned_to_ghosts
from .apicobasal import apex_point, z
from .bridges import ValveBridge, biv_lv_bridge, bridge_rho
from .inputs import boundaries
from .result import UVC
from .rotational import _rotational_lv, phi_rv
from .septum import T_SEPT, SeptumMethod, rv_septum
from .split import _facet_mask, _owned_facets, fill, split
from .transmural import rho

__all__ = ["BRIDGES", "compute"]

logger = logging.getLogger("cardiac_coordinates")

#: the valve bridges `compute` can cut off (``bridges``)
BRIDGES = ("lv",)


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


def _lv_bridge(V, ffun, b, s, septum, petsc_options, info) -> ValveBridge | None:
    """`bridges.biv_lv_bridge`, or None after a failed cut (one warning, recorded in ``info``)."""
    try:
        br = biv_lv_bridge(V, ffun, b, s, septum, petsc_options)
    except BridgePathError as e:  # raised on every rank together
        if V.mesh.comm.rank == 0:
            logger.warning(
                "UVC: the LV valve bridge could not be cut (%s); the MV and AV facets are the "
                "base instead",
                e,
            )
        info.setdefault("bridge_fallback", {})["lv"] = str(e)
        return None
    info.setdefault("bridges", {})["lv"] = br.info
    return br


def _bridge_base(V, ffun, b, br: ValveBridge) -> np.ndarray:
    """The ventricles' base with the bridge cut off: the ring and the BASE and valve vertices that
    are not inside the bridge (bool per local dof)."""
    tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
    rims = _facet_mask(V, _owned_facets(V.mesh, ffun, tags))
    return br.ring | (rims & ~(br.vertices & ~br.ring))


def compute(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    *,
    names: Mapping[str, str] | None = None,
    apex: Sequence[float] | np.ndarray | None = None,
    septum_seed: Sequence[float] | np.ndarray | None = None,
    septum_method: SeptumMethod = "laplace",
    t_sept: float = T_SEPT,
    z_fronts: str = "single",
    bridges: Sequence[str] | None = None,
    petsc_options: dict | None = None,
) -> UVC:
    """Compute the Universal Ventricular Coordinates of a biventricular mesh. Collective.

    Parameters
    ----------
    mesh
        Tetrahedral mesh, of any geometry degree; any unit (tolerances are relative to the mean
        edge length). The coordinates are P1 on its vertices.
    ffun
        Facet tags of the boundary surfaces.
    markers
        ``name -> (tag, dim)`` or ``name -> [tag]``, with LV_ENDO, RV_ENDO, EPI and BASE (or the
        four valves MV, AV, TV, PV; without BASE all valve facets are the base, as ``@uvc``) and
        optionally RV_SEPTUM (`uvc.inputs.boundaries`).
    names
        Remaps marker names per key, e.g. ``{"lv_endo": "LV", "rv_septum": "SEPTUM"}``.
    apex
        The apex point (3,) z starts from (`apicobasal.apex_point`); default Cobiveco's apex.
    septum_seed
        A point (3,) near the septum, the seed of ``septum_method="normals"`` (`septum.rv_septum`).
    septum_method, t_sept
        How the RV septum is found when there is no RV_SEPTUM marker (`septum.rv_septum`).
    z_fronts
        ``"single"`` (default): z measures the true shortest distance to the base (Bayer 2018 §2.4);
        ``"per_source"``: ``@uvc``'s one fast-marching front per base vertex, which differs from it
        by at most 0.0086 in z on the reference meshes (docs/differences.md).
    bridges
        The valve bridges to cut off (Bayer 2018 §2.9.2, `bridges`): ``("lv",)``, the LV bridge
        (needs MV and AV), or ``()``, none (all valve facets are the base, as ``@uvc``). Default
        (None): ``("lv",)`` on a mesh with MV and AV, else ``()``.
    petsc_options
        PETSc options of every Laplace solve (default `solvers.default_petsc_options`).

    Returns
    -------
    UVC
        ``laplace`` holds the raw solutions: ``nu`` (the split Laplace), ``z`` (the apicobasal
        Laplace solution) and ``lap1`` to ``lap4`` (the intermediate solutions of φ in the LV),
        the last four as functions on the whole mesh, 0 outside the LV submesh. ``options``
        records the inputs (``names``, ``apex_given`` and ``apex``, ``septum_method``,
        ``t_sept``, ``septum_seed``, ``z_fronts``, ``petsc_options``); ``info`` the choices made and
        the
        fallbacks taken (JSON-able): ``bridges`` (per bridge cut: the counts of
        `bridges.ValveBridge`), ``bridge_fallback`` (per bridge that could not be cut: why),
        ``septum_method`` (and ``septum_fallback``), ``septum_empty``,
        ``apex_method``, ``apex``, the apex and geodesic entries of `apicobasal.z`,
        ``junction_split`` (per curve: ``threshold``, ``pieces`` or ``pca``), ``junction_fallback``,
        the ``rv_interface_*`` counts and ``base_from_valves`` (True when
        all valve facets are the base: a recorded choice, no warning). Every fallback also logs
        one warning (rank 0, logger ``cardiac_coordinates``).

    Raises
    ------
    ValueError
        For missing, misnamed or partial markers, an unknown ``septum_method``, a ``t_sept`` that
        is not positive, a ``z_fronts`` other than the two, or an ``apex`` or ``septum_seed`` that
        is not a finite point, or ``bridges`` with an unknown bridge or without the MV and AV:
        checked before any solve, on every rank. Also, from the steps, for a
        mesh whose septum is so thin
        that the LV has no interface inside the mesh (no junction curves, such as a one-cell-thick
        septum), and the other cases named in `rotational` and `apicobasal` (on every rank).
    """
    from .. import __version__

    # everything that depends on the arguments only is checked before any solve
    b = boundaries(markers, names)
    apex_p = _point("apex", apex)
    seed_p = _point("septum_seed", septum_seed)
    if septum_method not in ("laplace", "normals"):
        raise ValueError(f"septum_method must be 'laplace' or 'normals', got {septum_method!r}")
    if not t_sept > 0.0:
        raise ValueError(f"t_sept must be positive, got {t_sept}")
    if z_fronts not in ("single", "per_source"):
        raise ValueError(f"z_fronts must be 'single' or 'per_source', got {z_fronts!r}")
    if bridges is None:  # author's decision: bridges by default on valve meshes
        bridges = ("lv",) if (b.mv is not None and b.av is not None) else ()
    bridges = tuple(bridges) if not isinstance(bridges, str) else (bridges,)
    unknown = sorted(set(bridges) - set(BRIDGES))
    if unknown:
        raise ValueError(f"unknown bridges {unknown}; choose from {list(BRIDGES)}")
    if "lv" in bridges and (b.mv is None or b.av is None):
        raise ValueError("the LV bridge needs the MV and AV markers")

    info: dict[str, Any] = {"base_from_valves": b.base is None}  # updated after the cut
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    septum = rv_septum(mesh, ffun, b, septum_method, t_sept, seed_p, info)
    s = split(V, ffun, b, septum, petsc_options, info)
    lv_br = _lv_bridge(V, ffun, b, s, septum, petsc_options, info) if "lv" in bridges else None
    info["base_from_valves"] = b.base is None and lv_br is None
    # ρ and φ are filled with the bridge on the LV side (ν = -1 there)
    s_fill = s
    base = None
    if lv_br is not None:
        side = s.side.copy()
        side[lv_br.vertices] = -1
        s_fill = dataclasses.replace(s, side=side, nu=_field(V, side.astype(float), "nu"))
        base = _bridge_base(V, ffun, b, lv_br)
    rho_f = rho(s_fill, ffun, b, septum, petsc_options)
    if lv_br is not None:
        on = lv_br.vertices
        rho_f.x.array[on] = bridge_rho(V, ffun, b, lv_br, rho_f.x.array, petsc_options)[on]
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
    if lv_br is not None:
        on = lv_br.vertices
        z_f.x.array[on] = lv_br.z[on]
        phi_values[on] = lv_br.phi[on]
        assert bridge is not None
        bridge.x.array[on] = 1.0

    phi = _field(V, phi_values, "phi")
    laplace = {
        "nu": s.laplace,
        "z": z_laplace,
        **{f"lap{i}": _to_parent(s.lv, V, getattr(rot, f"lap{i}"), f"lap{i}") for i in range(1, 5)},
    }
    for key, f in laplace.items():
        f.name = key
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
