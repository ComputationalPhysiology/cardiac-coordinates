"""φ of an LV-only mesh: a plain angle around a curved centreline of the LV cavity (our definition;
no paper or code, docs/differences.md).

1. **The anchor** (`phi_anchor`): a direction a₀ normal to the long axis (φ = 0 there) and a sign
   (which side is φ > 0), from the strongest clue available: ``"user"`` (``septum_point``),
   ``"rv_septum"`` (the area centre of the RV_SEPTUM facets, else of SEPTAL_BRIDGE: the
   mid-septum), ``"aortic_valve"`` (the area centre of the AV facets) or ``"fixed"`` (the global
   x axis, the global y axis if x is within `FIXED_TILT_DEG` of the long axis; one warning, since
   φ = 0 then means nothing anatomically). a₀ is the point's offset from the straight long axis
   through the LV endocardium's centre of area, its axial component removed.
2. **The sign** is anatomical by chirality (hearts are not mirror images): the anterior side, φ > 0,
   is the side of ``CHIRALITY * cross(a₀, base-to-apex)``. `CHIRALITY` was fixed against BiV UVC's
   φ (> 0 anterior) on the pinned meshes (tests/uvc/test_lv_rotational.py,
   ``test_chirality_on_biv``: this rule with the BiV septum centre as anchor gives the sign of BiV
   UVC's φ on the LV vertices with |φ| in (0.3, 2.8)): biv_fine 2158/2285 = 0.9444, ukb_mean_3mm
   (pinned) 3803/3975 = 0.9567 (with the opposite sign 0.06 and 0.04; the rest is where the
   plain angle and BiV's Laplace angle part, near the apex on biv_fine and the base on UKB).
   ``anterior_point`` overrides the sign. `sign_check`: the AV centre must have φ > 0 when the
   RV-facing surfaces and the AV are both present (one warning if not).
3. **The centreline** (`centreline`): N equal bins of z in [0, 1], adaptive rather than a fixed
   N = 20: N = min(`N_LEVELS`, floor(L / (2 h))),
   at least `MIN_LEVELS`, with L the extent of the LV endocardium along the straight long axis
   and h the mean edge length, so that a bin is not narrower than the mesh (narrower bins hold a
   sparse, ragged piece of the ring whose centre is off the axis by a fraction of h, and the
   tangents tilt with it); each LV endocardial facet goes to the bin of its mean z (a facet with
   a vertex at z > 1, on a bridge, to none: a facet that only touches the bridge would put a
   sliver of the missing sector into a top bin), and a bin's centre is the area-weighted centre
   of its facets, at the bin's area-weighted mean z (exact sums). Above the last bin whose
   facets cover every angle around the straight long axis (no gap wider than `MAX_GAP_DEG`; a
   bridge leaves only part of the ring in the top bins) the centre is held at that bin's. Linear
   in z between the centres, constant outside.
4. **φ** (`phi_lv`): with the tangent t(z) (apex to base) and the anchor a(z) (a₀ projected onto
   the plane normal to t), d = x − c(z) projected likewise, φ = atan2(sign · (a × d) · t, a · d)
   in (−π, π]. A vertex within `ON_AXIS` mean edge lengths of the centreline takes the circular
   mean of φ over its edge neighbours off it (0 if it has none).

Parallel layout: centres and areas are exact sums over owned facets (`parallel.exact_sum`), of
per-facet terms that can differ in the last bits between partitions (the vertex order of a facet
is local); the gap test and the on-axis rule work on gathered data in canonical order; so the
anchor and the centreline agree to round-off on any number of ranks, and φ follows z (whose
Laplace solve differs by the Krylov tolerance between partitions).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np

from ..cells import is_hex
from ..parallel import canonical_ids, dof_coordinates, exact_sum, gather, mean_edge_length
from ..surfaces import facet_dofs, triangulate, vertex_to_dof
from .inputs import LVBoundaries
from .split import _owned_facets

__all__ = [
    "CHIRALITY",
    "FIXED_TILT_DEG",
    "MAX_GAP_DEG",
    "MIN_LEVELS",
    "N_LEVELS",
    "ON_AXIS",
    "ON_AXIS_RESULTANT",
    "Anchor",
    "Centreline",
    "centreline",
    "phi_anchor",
    "phi_lv",
    "sign_check",
]

logger = logging.getLogger("cardiac_coordinates")

#: the fixed anchor takes global y when global x is within this angle (degrees) of the long axis
FIXED_TILT_DEG = 25.0
#: the most equal z bins of the centreline (fewer on a coarse mesh, see `centreline`)
N_LEVELS = 20
#: the fewest z bins of the centreline
MIN_LEVELS = 3
#: a bin covers every angle around the long axis when no gap between its facets is wider (degrees)
MAX_GAP_DEG = 60.0
#: on the axis or the centreline: within this many mean edge lengths
ON_AXIS = 1e-6
#: on hexahedra, an on-axis vertex whose neighbours' unit vectors e^{iφ} sum to less than this
#: times their number (neighbours all around the axis, a structured apex; the mean would be
#: round-off) takes the φ of its lowest-id neighbour. A resultant just above it still takes the
#: mean, which can be ill-conditioned; φ at the apex is not defined either way.
ON_AXIS_RESULTANT = 1e-6
#: a ventricle z overshoots 1 by round-off (about 1e-10); a vertex with z above 1 + this is on a
#: valve bridge
Z_BRIDGE_TOL = 1e-8
#: the anterior side (φ > 0) is the side of ``CHIRALITY * cross(a₀, base-to-apex)`` (module
#: docstring: measured on the pinned BiV meshes)
CHIRALITY = 1.0


@dataclass
class Anchor:
    """The zero direction and the orientation of φ.

    ``clue``: ``"user"``, ``"rv_septum"``, ``"aortic_valve"`` or ``"fixed"``; ``direction``: a₀,
    (3,), unit, normal to the long axis; ``sign``: ±1, φ = atan2(sign · (a × d) · t, a · d);
    ``info``: JSON-able, ``clue``, ``surface`` (the facets of a ``"rv_septum"`` or
    ``"aortic_valve"`` anchor), ``direction``, ``centre`` (the LV endocardium's centre of area),
    ``sign``, ``sign_rule`` (``"chirality"`` or ``"anterior_point"``), ``chirality`` and, once
    `sign_check` tested it, ``phi_sign_check``.
    """

    clue: str
    direction: np.ndarray
    sign: float
    info: dict[str, Any] = field(default_factory=dict)


def _facet_geometry(
    V: dolfinx.fem.FunctionSpace, facets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For owned ``facets``, as triangles (a quad is two, `surfaces.triangulate`): their P1 dofs
    (m, 3), exact vertex coordinates (m, 3, 3) and areas (m,). Local."""
    xd = dof_coordinates(V)
    dofs = triangulate(facet_dofs(V, facets), xd)
    x = xd[dofs]
    area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    return dofs, x, area


def _area_centre(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    tags: list[int] | None,
    facets: np.ndarray | None = None,
) -> np.ndarray:
    """The area-weighted centre of the facets with any of ``tags`` (or of the given local
    ``facets``; only the owned ones count), (3,); NaN when they have no area. The sums over the
    facets are exact, but each facet's area and centre come from its vertices in the rank's local
    order, so the result can differ in the last bits between partitions. Collective."""
    mesh = V.mesh
    if facets is None:
        facets = _owned_facets(mesh, ffun, tags or [])
    else:
        n_owned = mesh.topology.index_map(mesh.topology.dim - 1).size_local
        facets = np.asarray(facets, dtype=np.int32)
        facets = facets[facets < n_owned]
    _, x, area = _facet_geometry(V, facets)
    s = exact_sum(mesh.comm, np.column_stack([area, area[:, None] * x.mean(axis=1)]))
    return s[1:] / s[0] if s[0] > 0 else np.full(3, np.nan)


def _point(name: str, value: Any) -> np.ndarray | None:
    if value is None:
        return None
    p = np.asarray(value, dtype=float).ravel()
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be three finite numbers, got {value!r}")
    return p


def _warn(V: dolfinx.fem.FunctionSpace, message: str) -> None:
    if V.mesh.comm.rank == 0:
        logger.warning(message)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float).ravel()
    return v / np.linalg.norm(v)


def phi_anchor(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: LVBoundaries,
    long_axis: np.ndarray,
    *,
    septum_point: np.ndarray | None = None,
    anterior_point: np.ndarray | None = None,
) -> Anchor:
    """The anchor of φ (module docstring, step 1 and 2): the first clue available of
    ``septum_point``, the RV_SEPTUM (else SEPTAL_BRIDGE) area centre, the AV area centre and the
    fixed rule. ``long_axis``: base to apex (`bridges.lv_long_axis`). A surface without area, or
    whose centre lies on the axis, is skipped (one warning, ``info["skipped"]``).
    ``anterior_point``: its side is φ > 0 (overrides `CHIRALITY`). The ``"fixed"`` clue logs one
    warning (rank 0). Collective; the same anchor on every rank.

    Raises
    ------
    ValueError
        For a ``septum_point`` or ``anterior_point`` that is not three finite numbers, a
        ``septum_point`` within `ON_AXIS` mean edge lengths of the long axis, an
        ``anterior_point`` within as much of the plane of the axis and the anchor direction, or
        an LV endocardium without area (on every rank).
    """
    sp = _point("septum_point", septum_point)
    ap = _point("anterior_point", anterior_point)
    axis = _unit(long_axis)
    centre = _area_centre(V, ffun, [b.lv_endo])
    if not np.all(np.isfinite(centre)):
        raise ValueError("the LV endocardium has no area")
    tol = ON_AXIS * mean_edge_length(V.mesh)

    def radial(p: np.ndarray) -> np.ndarray:
        d = p - centre
        return d - (d @ axis) * axis

    info: dict[str, Any] = {}
    direction = None
    if sp is not None:
        d = radial(sp)
        if np.linalg.norm(d) <= tol:
            raise ValueError(
                f"septum_point {sp.tolist()} lies on the long axis (within {ON_AXIS} mean edge "
                "lengths): it gives no direction for phi = 0"
            )
        clue, direction = "user", d / np.linalg.norm(d)
    else:
        skipped = []
        for clue, surface in (
            ("rv_septum", "rv_septum"),
            ("rv_septum", "septal_bridge"),
            ("aortic_valve", "av"),
        ):
            tag = getattr(b, surface)
            if tag is None:
                continue
            d = radial(_area_centre(V, ffun, [tag]))
            if not np.all(np.isfinite(d)) or np.linalg.norm(d) <= tol:
                skipped.append(surface)
                continue
            direction = d / np.linalg.norm(d)
            info["surface"] = surface
            break
        if skipped:
            info["skipped"] = skipped
            _warn(V, f"LV-only phi: {skipped} without area or centred on the long axis, skipped")
        if direction is None:
            clue = "fixed"
            e = np.array([1.0, 0.0, 0.0])
            if abs(e @ axis) > math.cos(math.radians(FIXED_TILT_DEG)):
                e = np.array([0.0, 1.0, 0.0])
            direction = _unit(e - (e @ axis) * axis)
            _warn(
                V,
                "LV-only phi: no septum, septal bridge or aortic valve marker; phi = 0 is the "
                f"global {'x' if e[0] else 'y'} axis and has no anatomical meaning on this mesh",
            )
    sign, rule = CHIRALITY, "chirality"
    if ap is not None:
        s = float(np.cross(direction, radial(ap)) @ -axis)  # t = -axis: apex to base
        if abs(s) <= tol:
            raise ValueError(
                f"anterior_point {ap.tolist()} lies in the plane of the long axis and the anchor "
                "direction: it gives no side"
            )
        sign, rule = (1.0 if s > 0 else -1.0), "anterior_point"
    info.update(
        clue=clue,
        direction=[float(v) for v in direction],
        centre=[float(v) for v in centre],
        sign=float(sign),
        sign_rule=rule,
        chirality=CHIRALITY,
    )
    return Anchor(clue=clue, direction=direction, sign=float(sign), info=info)


@dataclass
class Centreline:
    """The centreline of the LV cavity: ``z`` (k,) increasing, ``centres`` (k, 3), ``tangents``
    (k, 3) unit, apex to base; ``n_levels``, the number of z bins used (k of them hold facets);
    ``held_from``, the z of the last bin from which the centre is held (None: nothing held)."""

    z: np.ndarray
    centres: np.ndarray
    tangents: np.ndarray
    n_levels: int
    held_from: float | None = None

    def at(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Centres and unit tangents at the given z, (n, 3) each: linear in z between the
        levels, constant outside."""
        zq = np.asarray(z, dtype=float).ravel()
        c = np.column_stack([np.interp(zq, self.z, self.centres[:, i]) for i in range(3)])
        t = np.column_stack([np.interp(zq, self.z, self.tangents[:, i]) for i in range(3)])
        return c, t / np.linalg.norm(t, axis=1)[:, None]


def _max_gaps(levels: np.ndarray, angles: np.ndarray, n: int) -> np.ndarray:
    """The widest angular gap (radians) between the facets of each of the ``n`` levels; 2π for
    an empty one."""
    out = np.full(n, 2 * np.pi)
    for k in range(n):
        a = np.sort(angles[levels == k])
        if a.size:
            out[k] = np.diff(np.concatenate([a, [a[0] + 2 * np.pi]])).max()
    return out


def centreline(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: LVBoundaries,
    z: dolfinx.fem.Function,
    long_axis: np.ndarray,
) -> Centreline:
    """The centreline of the LV cavity (module docstring, step 3) from the LV_ENDO facets and z
    (a P1 function on ``V``, its ghosts up to date), with the adaptive number of bins of the
    module docstring (``Centreline.n_levels``). The tangent of a level is the difference of
    its neighbouring centres (one-sided at the ends), normalised and oriented apex to base;
    ``-long_axis`` where that difference vanishes (as above the held level). Collective; the
    same centreline on every rank for the same z.

    Raises
    ------
    ValueError
        If no LV endocardial facet lies off the bridge (one with every vertex
        z <= 1 + Z_BRIDGE_TOL; on every rank).
    """
    mesh = V.mesh
    comm = mesh.comm
    axis = _unit(long_axis)
    h = mean_edge_length(mesh)
    dofs, x, area = _facet_geometry(V, _owned_facets(mesh, ffun, [b.lv_endo]))
    # the extent of the endocardium along the axis (max and min are exact on any partition)
    s = x.reshape(-1, 3) @ axis
    length = comm.allreduce(float(s.max(initial=-np.inf)), op=MPI.MAX) - comm.allreduce(
        float(s.min(initial=np.inf)), op=MPI.MIN
    )
    n = max(MIN_LEVELS, min(N_LEVELS, int(math.floor(length / (2.0 * h)))))
    zd = np.asarray(z.x.array)[dofs]
    zf = zd.mean(axis=1)
    # a vertex with z > 1: on a valve bridge (a ventricle z overshoots 1 by round-off only)
    keep = np.all(zd <= 1.0 + Z_BRIDGE_TOL, axis=1)
    cut = bool(comm.allreduce(int(not keep.all()), op=MPI.MAX))  # a bridge was cut
    dofs, x, area, zf = dofs[keep], x[keep], area[keep], zf[keep]
    level = np.clip(np.floor(zf * n), 0, n - 1).astype(int)
    mid = x.mean(axis=1)
    rows = np.zeros((zf.size, n, 5))
    rows[np.arange(zf.size), level] = np.column_stack([area, area[:, None] * mid, area * zf])
    sums = exact_sum(comm, rows.reshape(zf.size, n * 5)).reshape(n, 5)
    present = sums[:, 0] > 0
    if not present.any():
        raise ValueError("no LV endocardial facet lies off the valve bridge (z <= 1)")
    # the angle of each facet around the straight long axis through the endocardial centre
    centre = _area_centre(V, ffun, [b.lv_endo])
    e1 = _unit(np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0]))
    e2 = np.cross(axis, e1)
    r = mid - centre
    angles = gather(comm, np.arctan2(r @ e2, r @ e1))
    full = present & (_max_gaps(gather(comm, level), angles, n) <= math.radians(MAX_GAP_DEG))
    centres = sums[:, 1:4] / np.where(present, sums[:, 0], 1.0)[:, None]
    zc = sums[:, 4] / np.where(present, sums[:, 0], 1.0)
    held_from = None
    if full.any():
        top = int(np.flatnonzero(full).max())
        centres[top + 1 :] = centres[top]
        if present[top + 1 :].any():
            held_from = float(zc[top])
    elif cut:
        _warn(
            V,
            "LV-only centreline: a valve bridge was cut and no z bin leaves a gap of at most "
            f"{MAX_GAP_DEG:g} degrees, so the centre is not held anywhere",
        )
    centres, zc = centres[present], zc[present]
    k = zc.size
    diff = np.zeros((k, 3))
    if k > 1:
        diff[0], diff[-1] = centres[1] - centres[0], centres[-1] - centres[-2]
        diff[1:-1] = centres[2:] - centres[:-2]
    norm = np.linalg.norm(diff, axis=1)
    tangents = np.where(
        (norm > ON_AXIS * h)[:, None], diff / np.maximum(norm, 1e-300)[:, None], -axis
    )
    tangents[tangents @ axis > 0] *= -1.0  # apex to base
    return Centreline(z=zc, centres=centres, tangents=tangents, n_levels=n, held_from=held_from)


def _plain_angle(
    anchor: Anchor, c: np.ndarray, t: np.ndarray, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """φ (n,) at the points ``x`` (n, 3) with centres ``c`` and tangents ``t`` (n, 3), and the
    distances from the centreline (n,)."""
    a = anchor.direction - (t @ anchor.direction)[:, None] * t
    a /= np.linalg.norm(a, axis=1)[:, None]
    d = x - c
    d -= np.einsum("ij,ij->i", d, t)[:, None] * t
    phi = np.arctan2(
        anchor.sign * np.einsum("ij,ij->i", np.cross(a, d), t), np.einsum("ij,ij->i", a, d)
    )
    phi[phi <= -np.pi] = np.pi  # (-π, π]
    return phi, np.linalg.norm(d, axis=1)


def _on_axis_means(V: dolfinx.fem.FunctionSpace, phi: np.ndarray, on: np.ndarray) -> np.ndarray:
    """φ at the ``on`` vertices replaced by the circular mean over their edge neighbours that are
    not ``on`` (0 without any): each owned edge once, gathered and summed in canonical order. On
    hexahedra a mean without direction (`ON_AXIS_RESULTANT`) takes the neighbour of lowest
    canonical id (tetrahedra keep the plain mean, unchanged).
    Collective."""
    mesh = V.mesh
    mesh.topology.create_entities(1)
    mesh.topology.create_connectivity(1, 0)
    n_edges = mesh.topology.index_map(1).size_local
    e = vertex_to_dof(V)[mesh.topology.connectivity(1, 0).array.reshape(-1, 2)[:n_edges]]
    canon = canonical_ids(V)
    rows = []
    for i, j in ((0, 1), (1, 0)):
        m = on[e[:, i]] & ~on[e[:, j]]
        rows.append(np.column_stack([canon[e[m, i]], canon[e[m, j]], phi[e[m, j]]]))
    allrows = gather(mesh.comm, np.vstack(rows))
    allrows = allrows[np.lexsort((allrows[:, 1], allrows[:, 0]))]
    mean: dict[int, float] = {}
    hexa = is_hex(mesh)
    for v in np.unique(allrows[:, 0]):
        rows_v = allrows[allrows[:, 0] == v]
        p = rows_v[:, 2]
        s, c = math.fsum(np.sin(p)), math.fsum(np.cos(p))
        if hexa and math.hypot(s, c) < ON_AXIS_RESULTANT * len(p):
            # neighbours all around the axis (a structured hexahedral apex): the mean has no
            # direction and would be round-off; the neighbour with the lowest canonical id
            mean[int(v)] = float(rows_v[np.argmin(rows_v[:, 1]), 2])
        else:
            mean[int(v)] = math.atan2(s, c)
    out = phi.copy()
    for dof in np.flatnonzero(on):
        out[dof] = mean.get(int(canon[dof]), 0.0)
    out[out <= -np.pi] = np.pi
    return out


def phi_lv(
    V: dolfinx.fem.FunctionSpace,
    z: dolfinx.fem.Function,
    line: Centreline,
    anchor: Anchor,
) -> dolfinx.fem.Function:
    """φ around the centreline (module docstring, step 4), a P1 function on ``V`` named
    ``"phi"``, values in (−π, π]. ``z``: on ``V``, its ghosts up to date. Collective."""
    zv = np.asarray(z.x.array)
    c, t = line.at(zv)
    phi, dist = _plain_angle(anchor, c, t, dof_coordinates(V))
    on = dist <= ON_AXIS * mean_edge_length(V.mesh)
    if V.mesh.comm.allreduce(int(on.any())):
        phi = _on_axis_means(V, phi, on)
    f = dolfinx.fem.Function(V, name="phi")
    f.x.array[:] = phi
    return f


def sign_check(
    anchor: Anchor,
    line: Centreline,
    b: LVBoundaries,
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
) -> dict[str, Any]:
    """The mirror check of the sign: with RV-facing surfaces and an AV, the AV centre (area
    centre, exact sums) must have φ > 0, the plain angle at the top level of the centreline (not
    the bridge's +π). Returns ``{"phi_av": φ, "ok": φ > 0}`` and stores it in
    ``anchor.info["phi_sign_check"]``; one warning (rank 0) if not ok; the sign is kept. ``{}``
    (and nothing stored) when the check does not apply. Collective."""
    if not b.rv_facing or b.av is None:
        return {}
    p = _area_centre(V, ffun, [b.av])
    if not np.all(np.isfinite(p)):
        return {}
    phi, _ = _plain_angle(anchor, line.centres[-1:], line.tangents[-1:], p[None, :])
    result = {"phi_av": float(phi[0]), "ok": bool(phi[0] > 0)}
    if not result["ok"]:
        _warn(
            V,
            f"LV-only phi: the aortic valve centre has phi = {phi[0]:.3f} <= 0, but it lies "
            "anterior of the septum: the mesh may be mirrored (pass anterior_point to override)",
        )
    anchor.info["phi_sign_check"] = result
    return result
