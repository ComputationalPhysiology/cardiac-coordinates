"""The boundaries UVC needs: `UVCBoundaries` and `boundaries`; `cobiveco_tags`, the facet tags
as the Cobiveco helpers see them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import dolfinx
import numpy as np

from ..markers import DEFAULT_NAMES, Boundaries, _facet_tag, boundaries_from_markers

__all__ = ["RV_SEPTUM", "UVCBoundaries", "boundaries", "cobiveco_tags"]

#: the default marker name of the optional RV septum surface (``names["rv_septum"]`` overrides it)
RV_SEPTUM = "RV_SEPTUM"


@dataclass(frozen=True)
class UVCBoundaries(Boundaries):
    """`markers.Boundaries` plus ``rv_septum``: the facet tags of the surfaces (None when absent).

    ``lv_endo``, ``rv_endo``, ``epi`` are required; either ``base`` or all four valves ``mv``,
    ``av``, ``tv``, ``pv`` (the base of the ventricles); ``rv_septum``, the RV septal surface,
    is optional (UVC finds the septum itself without it).
    """

    rv_septum: int | None = None


def boundaries(
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    names: Mapping[str, str] | None = None,
) -> UVCBoundaries:
    """Resolve the boundary tags UVC uses from a marker dictionary.

    As `markers.boundaries_from_markers` (``names`` overrides the marker name per key, here also
    ``"rv_septum"``, default ``"RV_SEPTUM"``), plus the optional RV septum.

    Raises
    ------
    ValueError
        For a missing required marker, a partial valve set, an unknown key in ``names``, a
        ``names["rv_septum"]`` that is not among the markers, or a mesh with neither a base nor
        the four valves. Raised before anything is computed (on every rank: it depends on the
        arguments only).
    """
    names = dict(names or {})
    named = "rv_septum" in names
    septum_name = names.pop("rv_septum", RV_SEPTUM)
    if named and septum_name not in markers:
        # a name given explicitly must exist; the default name may be absent
        raise ValueError(
            f"RV septum marker {septum_name!r} (names['rv_septum']) is not among the markers "
            f"{sorted(markers)}"
        )
    unknown = sorted(set(names) - set(DEFAULT_NAMES))
    if unknown:
        raise ValueError(
            f"unknown name keys {unknown}; valid keys are {sorted([*DEFAULT_NAMES, 'rv_septum'])}"
        )
    b = boundaries_from_markers(markers, names)
    if b.base is None and not b.valves:
        raise ValueError(
            "UVC needs the base of the ventricles: a BASE marker, or the four valve markers "
            f"MV, AV, TV, PV (available: {sorted(markers)}); use `names` to remap"
        )
    septum = (
        _facet_tag("rv_septum", septum_name, markers[septum_name])
        if (septum_name in markers)
        else None
    )
    return UVCBoundaries(**{f: getattr(b, f) for f in DEFAULT_NAMES}, rv_septum=septum)


def cobiveco_tags(
    mesh: dolfinx.mesh.Mesh, ffun: dolfinx.mesh.MeshTags, b: Boundaries
) -> dolfinx.mesh.MeshTags:
    """The facet tags as the Cobiveco helpers (`transventricular`, `axes.heart_axes`,
    `transmural.ridge_laplace`, `bridges.split_bridge`) must see them: the ``RV_SEPTUM`` facets
    carry the ``RV_ENDO`` value. Facet tags hold one value per facet, so an RV septum marker is
    disjoint from RV_ENDO, and these helpers, which know ``rv_endo`` only, would see the RV
    septum as a hole in the RV endocardium. ``ffun`` itself when ``b`` has no RV septum. Local
    (no communication)."""
    septum = getattr(b, "rv_septum", None)
    if septum is None:
        return ffun
    values = np.asarray(ffun.values).copy()
    values[values == septum] = b.rv_endo
    return dolfinx.mesh.meshtags(mesh, ffun.dim, ffun.indices, values)
