"""Boundary markers and variant (Cobiveco or CobivecoX) detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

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


def _facet_tag(key: str, name: str, value: tuple[int, int] | Sequence[int]) -> int:
    vals = [int(v) for v in value]
    if len(vals) == 2 and not isinstance(value, list):
        tag, dim = vals
        if dim != 2:
            raise ValueError(
                f"Marker {name!r} ({key}) has dimension {dim}; only facet (dim 2) markers are used"
            )
        return tag
    if len(vals) == 0:
        raise ValueError(f"Marker {name!r} ({key}) has no tag")
    return vals[0]


def boundaries_from_markers(
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    names: Mapping[str, str] | None = None,
) -> Boundaries:
    """Resolve the boundary tags from a marker dictionary.

    Values may be ``(tag, dim)`` tuples (cardiac-geometriesx) or ``[tag]`` lists (fenicsx-ldrb).
    ``names`` overrides `DEFAULT_NAMES` per key.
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
