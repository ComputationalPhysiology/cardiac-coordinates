"""Boundary markers and variant (Cobiveco or CobivecoX) detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = ["DEFAULT_NAMES", "Boundaries", "Variant", "boundaries_from_markers", "detect_variant"]

DEFAULT_NAMES: dict[str, str] = {
    "lv_endo": "LV_ENDO",
    "rv_endo": "RV_ENDO",
    "epi": "EPI",
    "base": "BASE",
    "mv": "MV",
    "av": "AV",
    "tv": "TV",
    "pv": "PV",
}
_REQUIRED = ("lv_endo", "rv_endo", "epi")
_VALVES = ("mv", "av", "tv", "pv")

Variant = Literal["cobiveco", "cobivecox"]


@dataclass(frozen=True)
class Boundaries:
    """Facet tag values of the boundary surfaces (None when absent)."""

    lv_endo: int
    rv_endo: int
    epi: int
    base: int | None = None
    mv: int | None = None
    av: int | None = None
    tv: int | None = None
    pv: int | None = None

    @property
    def valves(self) -> dict[str, int]:
        """The valve tags that are present, keyed by lower-case valve name."""
        return {k: getattr(self, k) for k in _VALVES if getattr(self, k) is not None}


def _facet_tag(key: str, name: str, value: int | tuple[int, int] | Sequence[int]) -> int:
    """The facet tag of a marker value: ``tag``, ``[tag]`` (fenicsx-ldrb) or ``(tag, dim)`` /
    ``[tag, dim]`` (cardiac-geometriesx; a list once read from JSON) with ``dim`` 2, as
    `inputs.read` reads them. Several tags for one surface are not supported (a ValueError, not
    the first tag alone)."""
    several = (
        f"Marker {name!r} ({key}) is {value!r}: one tag per surface is supported, as tag, "
        "[tag] or (tag, 2); give the surface one tag"
    )
    try:
        raw = np.ravel(np.asarray(value))
        if raw.dtype.kind not in "iu" and not (raw.dtype.kind == "f" and np.all(raw == raw // 1)):
            raise TypeError
        vals = [int(v) for v in raw]
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"Marker {name!r} ({key}) is {value!r}; expected tag, [tag] or (tag, dim)"
        ) from None
    if len(vals) == 0:
        raise ValueError(f"Marker {name!r} ({key}) has no tag")
    if len(vals) == 1:
        return vals[0]
    if len(vals) > 2:
        raise ValueError(several)
    tag, dim = vals
    if dim != 2:
        if dim in (0, 1, 3):
            raise ValueError(
                f"Marker {name!r} ({key}) has dimension {dim}; only facet (dim 2) markers are used"
            )
        raise ValueError(several)
    return tag


def boundaries_from_markers(
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    names: Mapping[str, str] | None = None,
) -> Boundaries:
    """Resolve the boundary tags from a marker dictionary.

    Values may be ``(tag, dim)`` tuples or ``[tag, dim]`` lists (cardiac-geometriesx), ``[tag]``
    lists (fenicsx-ldrb) or a bare ``tag``. A surface takes one tag: a value with several tags
    raises a ValueError. ``names`` overrides `DEFAULT_NAMES` per key.
    """
    names = dict(names or {})
    unknown = sorted(set(names) - set(DEFAULT_NAMES))
    if unknown:
        raise ValueError(f"unknown name keys {unknown}; valid keys are {sorted(DEFAULT_NAMES)}")
    lookup = {**DEFAULT_NAMES, **names}

    tags: dict[str, int | None] = {}
    for key in DEFAULT_NAMES:
        name = lookup[key]
        if name in markers:
            tags[key] = _facet_tag(key, name, markers[name])
        elif key in _REQUIRED:
            raise ValueError(
                f"Required boundary {key!r} not found: no marker named {name!r} "
                f"(available: {sorted(markers)}); use `names` to remap"
            )
        else:
            tags[key] = None

    present = [k for k in _VALVES if tags[k] is not None]
    if present and len(present) < len(_VALVES):
        missing = [lookup[k] for k in _VALVES if tags[k] is None]
        raise ValueError(
            f"Partial valve set: missing {missing}. CobivecoX needs all of "
            f"{[lookup[k] for k in _VALVES]}; Cobiveco needs none"
        )
    return Boundaries(**tags)  # type: ignore[arg-type]


def detect_variant(b: Boundaries, variant: Variant | None = None) -> Variant:
    """Pick the variant from the boundaries, or validate a forced choice."""
    has_valves = len(b.valves) == len(_VALVES)
    if variant is None:
        variant = "cobivecox" if has_valves else "cobiveco"
    if variant == "cobivecox":
        if not has_valves:
            raise ValueError("Variant 'cobivecox' requires all four valves (MV, AV, TV, PV)")
    elif variant == "cobiveco":
        if b.base is None:
            raise ValueError("Variant 'cobiveco' requires a BASE marker")
    else:
        raise ValueError(f"Unknown variant {variant!r}")
    return variant
