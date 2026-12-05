"""LV-only UVC as Cobiveco coordinates (`to_cobiveco`), no new computation.

=========  ==================================================================================
Cobiveco   from the LV-only UVC (``z``, ``rho``, ``phi``, ``bridge``)
=========  ==================================================================================
``ab``     ``z`` on the ventricle; ``1 + 2 (z - 1)`` on the bridge ([1, 1.25] to [1, 1.5])
``tm``     ``1 - rho`` (Cobiveco's tm is 1 on the endocardium)
``tv``     0
``rt``     ``(5/6 + ORIENTATION φ / 2π) mod 1`` on the ventricle (the septal anchor, φ = 0, is
           Cobiveco's mid-septum 5/6); ``1.25 + φ / 4π`` on the bridge (1.0 at the MV, 1.5 at
           the AV, as CobivecoX)
``rtSin``  ``sin(2π rt)`` and ``cos(2π rt)`` everywhere, the bridge included: CobivecoX stores
``rtCos``  them so (``rt`` is not wrapped there: 1.0 to 1.5 is half a turn)
``bridge`` the UVC ``bridge``
=========  ==================================================================================

The rt of the ventricle takes φ = 0 for the mid-septum, which it is when φ is anchored on the
septum: on RV_SEPTUM or SEPTAL_BRIDGE (clue ``"rv_septum"``) or on the user's ``septum_point``
(``"user"``). Anchored on the AV (``"aortic_valve"``, about 18° from the septum on the UKB LV)
or on the fixed direction (``"fixed"``), rt is shifted by that angle: `to_cobiveco` warns.

``ORIENTATION`` is the direction in which Cobiveco's rt increases around the axis relative to
the UVC's φ (positive towards the anterior side), measured on a CobivecoX case's LV
(``tests/uvc/test_convert.py::test_rt_orientation_matches_cobiveco``): see the constant.
"""

from __future__ import annotations

import logging

import dolfinx
import numpy as np

from .result import UVC

__all__ = ["ORIENTATION", "SEPTAL_CLUES", "to_cobiveco"]

logger = logging.getLogger("cardiac_coordinates")

#: the anchors of φ (``info["phi_anchor"]["clue"]``) for which φ = 0 is the septum
SEPTAL_CLUES = ("rv_septum", "user")

#: +1: rt increases with φ; -1: against it. Measured on the LV of CobivecoX case CHD0017001 (φ
#: anchored at the BiV septum's centre): over the 338 604 mesh edges between LV ventricle vertices
#: with |φ| > 0.5 that move in both rt and φ, rt and φ increase together on 1.5 % (4 962) and
#: in opposite directions on 98.5 %. Not ambiguous: rt increases against φ, so -1.
ORIENTATION = -1.0


def _function(V: dolfinx.fem.FunctionSpace, name: str, values: np.ndarray) -> dolfinx.fem.Function:
    f = dolfinx.fem.Function(V, name=name)
    f.x.array[:] = values
    return f


def to_cobiveco(result: UVC) -> dict[str, dolfinx.fem.Function]:
    """The Cobiveco coordinates of an LV-only UVC result (module docstring).

    Returns P1 functions on the space of ``result.z`` named ``ab``, ``tm``, ``tv``, ``rt``,
    ``rtSin``, ``rtCos`` and, if the result has a bridge, ``bridge`` (the same function values
    as ``result.bridge``). Raises ValueError for a biventricular result. Collective.

    rt takes φ = 0 for the mid-septum (5/6). A result whose φ is anchored elsewhere (the clue in
    ``result.info["phi_anchor"]`` is not one of `SEPTAL_CLUES`) is converted all the same, with
    one warning: its rt is shifted by the angle between that anchor and the septum.
    """
    if result.info.get("geometry") != "lv":
        raise ValueError(
            "to_cobiveco converts LV-only results; this one is "
            f"{result.info.get('geometry')!r} (BiV UVC has no rt of Cobiveco's kind)"
        )
    clue = (result.info.get("phi_anchor") or {}).get("clue")
    if clue not in SEPTAL_CLUES and result.z.function_space.mesh.comm.rank == 0:
        logger.warning(
            "to_cobiveco: phi = 0 (anchor %r) is not the septum, so rt = 5/6 is not Cobiveco's "
            "mid-septum; mark RV_SEPTUM or SEPTAL_BRIDGE, or give septum_point, for a septal "
            "anchor",
            clue,
        )
    V = result.z.function_space
    z, rho, phi = (np.asarray(f.x.array) for f in (result.z, result.rho, result.phi))
    ab = z.copy()
    rt = np.mod(5.0 / 6.0 + ORIENTATION * phi / (2.0 * np.pi), 1.0)
    on_bridge = np.zeros(z.shape, dtype=bool)
    if result.bridge is not None:
        on_bridge = np.asarray(result.bridge.x.array) == 1.0
        ab[on_bridge] = 1.0 + 2.0 * (z[on_bridge] - 1.0)
        rt[on_bridge] = 1.25 + phi[on_bridge] / (4.0 * np.pi)
    out = {
        "ab": _function(V, "ab", ab),
        "tm": _function(V, "tm", 1.0 - rho),
        "tv": _function(V, "tv", np.zeros_like(z)),
        "rt": _function(V, "rt", rt),
        "rtSin": _function(V, "rtSin", np.sin(2.0 * np.pi * rt)),
        "rtCos": _function(V, "rtCos", np.cos(2.0 * np.pi * rt)),
    }
    if result.bridge is not None:
        out["bridge"] = _function(V, "bridge", np.asarray(result.bridge.x.array))
    return out
