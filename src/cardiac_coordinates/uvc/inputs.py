"""The boundaries UVC needs: `UVCBoundaries` and `boundaries`; `cobiveco_tags`, the facet tags
as the Cobiveco helpers see them; for LV-only meshes `LVBoundaries`, `lv_boundaries`,
`is_lv_only` and `untagged_boundary_facets`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from mpi4py import MPI

import dolfinx
import numpy as np

from ..markers import DEFAULT_NAMES, Boundaries, _facet_tag, boundaries_from_markers

__all__ = [
    "LV_NAMES",
    "RV_SEPTUM",
    "LVBoundaries",
    "UVCBoundaries",
    "boundaries",
    "cobiveco_tags",
    "is_lv_only",
    "lv_boundaries",
    "untagged_boundary_facets",
]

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


#: the default marker names of an LV-only mesh, per key (``names`` overrides them per key)
LV_NAMES: dict[str, str] = {
    "lv_endo": "LV_ENDO",
    "epi": "EPI",
    "base": "BASE",
    "mv": "MV",
    "av": "AV",
    "rv_septum": "RV_SEPTUM",
    "septal_bridge": "SEPTAL_BRIDGE",
}
_LV_ABSENT = ("rv_endo", "tv", "pv")  # keys of the BiV set that an LV-only mesh must not have


@dataclass(frozen=True)
class LVBoundaries:
    """Facet tags of the surfaces of an LV-only mesh (None when absent).

    ``lv_endo`` and ``epi`` are required, and either ``base`` or both ``mv`` and ``av``.
    ``rv_septum`` and ``septal_bridge`` are the surfaces facing the (cut away) RV.
    """

    lv_endo: int
    epi: int
    base: int | None = None
    mv: int | None = None
    av: int | None = None
    rv_septum: int | None = None
    septal_bridge: int | None = None

    @property
    def valves(self) -> dict[str, int]:
        """The valve tags that are present, keyed by lower-case valve name."""
        return {k: getattr(self, k) for k in ("mv", "av") if getattr(self, k) is not None}

    @property
    def rv_facing(self) -> list[int]:
        """The tags of the surfaces that faced the RV (RV septum, septal bridge), those present."""
        return [t for t in (self.rv_septum, self.septal_bridge) if t is not None]

    def cobiveco(self) -> Boundaries:
        """As `markers.Boundaries` with ``rv_endo=None``: what the LV bridge and long axis take."""
        return Boundaries(
            lv_endo=self.lv_endo,
            rv_endo=None,  # type: ignore[arg-type]
            epi=self.epi,
            base=self.base,
            mv=self.mv,
            av=self.av,
        )


def is_lv_only(
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    names: Mapping[str, str] | None = None,
) -> bool:
    """True when the (remapped, default ``"RV_ENDO"``) RV endocardium is not among the markers."""
    return (dict(names or {}).get("rv_endo", DEFAULT_NAMES["rv_endo"])) not in markers


def lv_boundaries(
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    names: Mapping[str, str] | None = None,
) -> LVBoundaries:
    """Resolve the boundary tags of an LV-only mesh from a marker dictionary.

    ``names`` overrides the marker name per key of `LV_NAMES` (``"rv_endo"``, ``"tv"``, ``"pv"``
    may be given to rename the markers that must be absent).

    Raises
    ------
    ValueError
        For a missing ``lv_endo`` or ``epi``, a mesh with neither a base nor both MV and AV, one
        valve without the other, an RV endocardium, TV or PV marker (not an LV-only mesh), an
        unknown key in ``names``, or a marker without a facet tag. Raised before anything is
        computed (on every rank: it depends on the arguments only).
    """
    names = dict(names or {})
    unknown = sorted(set(names) - set(LV_NAMES) - set(_LV_ABSENT))
    if unknown:
        raise ValueError(
            f"unknown name keys {unknown}; valid keys are {sorted([*LV_NAMES, *_LV_ABSENT])}"
        )
    lookup = {**LV_NAMES, **names}
    for key in _LV_ABSENT:
        name = names.get(key, DEFAULT_NAMES[key])
        if name in markers:
            raise ValueError(
                f"marker {name!r} ({key}) is present"
                + (
                    ": TV/PV mean a BiV mesh, but the mesh has no RV_ENDO marker (or it is "
                    'named differently: give names={"rv_endo": ...})'
                    if key != "rv_endo"
                    else ": not an LV-only mesh (use the BiV UVC)"
                )
            )
    tags: dict[str, int | None] = {}
    for key in LV_NAMES:
        name = lookup[key]
        if name in markers:
            tags[key] = _facet_tag(key, name, markers[name])
        elif key in ("lv_endo", "epi"):
            raise ValueError(
                f"Required boundary {key!r} not found: no marker named {name!r} "
                f"(available: {sorted(markers)}); use `names` to remap"
            )
        else:
            tags[key] = None
    if (tags["mv"] is None) != (tags["av"] is None):
        missing = lookup["av"] if tags["av"] is None else lookup["mv"]
        raise ValueError(f"Partial valve set: missing {missing!r}; LV-only UVC needs MV and AV")
    if tags["base"] is None and tags["mv"] is None:
        raise ValueError(
            "UVC needs the base of the ventricle: a BASE marker, or the valve markers MV and AV "
            f"(available: {sorted(markers)}); use `names` to remap"
        )
    return LVBoundaries(**tags)  # type: ignore[arg-type]


def untagged_boundary_facets(
    mesh: dolfinx.mesh.Mesh, ffun: dolfinx.mesh.MeshTags, tags: Sequence[int]
) -> int:
    """The global number of exterior facets whose tag in ``ffun`` is none of ``tags``.

    Only owned facets are counted, so the number is the same on any number of ranks. Collective.
    """
    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_connectivity(fdim, tdim)
    exterior = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    imap = mesh.topology.index_map(fdim)
    exterior = exterior[exterior < imap.size_local]
    value = np.full(imap.size_local + imap.num_ghosts, -1)
    value[ffun.indices] = ffun.values
    tagged = np.isin(value[exterior], np.asarray(list(tags), dtype=value.dtype))
    return int(mesh.comm.allreduce(int(np.count_nonzero(~tagged)), op=MPI.SUM))
