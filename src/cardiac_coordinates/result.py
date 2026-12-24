# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), @cobiveco/cobiveco.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
"""`compute`: all coordinates of a biventricular mesh in one call, and the `Coordinates` result.

The call order is MATLAB's ``computeAllCobiveco`` (flat base) and ``computeAllCobivecoX`` (four
valves), without the remeshing steps (``prepareMesh1``, ``prepareMesh2``):

- both: `transventricular.transventricular`, `transmural.transmural`, `axes.heart_axes`;
- Cobiveco: `rotational.rotational`, `apicobasal.apicobasal`;
- CobivecoX: `bridges.split_bridges` (``createGraphandSplitMesh``), then
  `cobivecox.cobivecox_coordinates` (bridges, then ventricles).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any, ClassVar, Self

import dolfinx
import numpy as np

from .axes import HeartAxes
from .cells import check_supported
from .markers import Variant

__all__ = ["FIBER_METHODS", "METHODS", "CardiacCoordinates", "Coordinates", "compute"]


def array(a: np.ndarray) -> dict[str, list]:
    """An array as a JSON-able ``{"shape", "data"}`` (float64; JSON keeps every bit)."""
    a = np.asarray(a, dtype=np.float64)
    return {"shape": list(a.shape), "data": a.ravel().tolist()}


def from_array(d: dict[str, list]) -> np.ndarray:
    """The float64 array `array` stored."""
    return np.asarray(d["data"], dtype=np.float64).reshape(d["shape"])


#: the fiber methods whose Laplace solutions `compute` can add (``fiber_methods``)
FIBER_METHODS = ("bayer", "doste")


@dataclass
class CardiacCoordinates(ABC):
    """What every coordinate method's result holds, and what `io.save` and `io.load` need.

    - ``mesh``, ``ffun``, ``markers``: the input (``markers`` as ``name -> tuple`` of ints).
    - ``laplace``: the Laplace solutions (P1 or of the geometry's degree) by key.
    - ``options``: the options of the call.
    - ``version``: the package version.
    - ``regions``: None from the compute functions; the cell tags and markers of
      `regions.regions` when they were saved with the result (`io.save` ``regions=``) and read
      back by `io.load`.

    ``method`` names the coordinate method (the class attribute of each subclass, also the
    key in `METHODS` and the ``method`` attribute of a saved file). `fields` returns the
    coordinates under their output names.
    """

    method: ClassVar[str]

    mesh: dolfinx.mesh.Mesh
    ffun: dolfinx.mesh.MeshTags
    markers: dict[str, tuple[int, ...]]
    laplace: dict[str, dolfinx.fem.Function]
    options: dict[str, Any]
    version: str
    regions: tuple[dolfinx.mesh.MeshTags, dict[str, tuple[int, int]]] | None = field(
        default=None, kw_only=True
    )

    @abstractmethod
    def fields(self) -> dict[str, dolfinx.fem.Function]:
        """The coordinates under their output names."""

    @abstractmethod
    def attributes(self) -> dict[str, Any]:
        """What `io.save` stores besides the base's fields: JSON-able values by attribute name
        (arrays as ``{"shape", "data"}``, see `array`)."""

    def facet_tags(self) -> dict[str, dolfinx.mesh.MeshTags]:
        """Facet tags `io.save` stores besides ``ffun``, by name (default: none)."""
        return {}

    @classmethod
    @abstractmethod
    def from_file(
        cls,
        common: dict[str, Any],
        fields: dict[str, dolfinx.fem.Function],
        attributes: dict[str, Any],
        tags: dict[str, dolfinx.mesh.MeshTags],
    ) -> Self:
        """Rebuild the result `io.load` read: ``common`` holds the base's fields (``mesh``,
        ``ffun``, ``markers``, ``laplace``, ``options``, ``version``, ``regions``), ``fields``
        the functions by output name, ``attributes`` what `attributes` returned (as JSON read
        it back) and ``tags`` what `facet_tags` returned (by name)."""


#: the result class of each method, by `CardiacCoordinates.method` (read by `io.load`)
METHODS: dict[str, type[CardiacCoordinates]] = {}


@dataclass
class Coordinates(CardiacCoordinates):
    """The coordinates of a biventricular mesh and everything they were computed from.

    A `CardiacCoordinates` with ``method = "cobiveco"`` (the base's fields are documented there);
    those specific to Cobiveco and CobivecoX are (the base's fields come first positionally, and
    ``regions`` is keyword-only):

    - ``variant``: ``"cobiveco"`` (flat base) or ``"cobivecox"`` (four valves).
    - ``tv``, ``tm``, ``ab``, ``rt``, ``rt_sin``, ``rt_cos``: the coordinates, P1 functions on the
      mesh vertices (also on a higher-order mesh), with the names and conventions of the authors'
      ``result.vtu`` (``tv`` 0 LV, 1 RV; ``tm`` 0 epicardium and septum, 1 endocardium; ``ab`` 0
      apex, 1 base; ``rt`` in [0, 1] on the ventricles; for CobivecoX ``rt`` and ``ab`` from 1
      to 1.5 on the bridges, clipped to that range, see `cobivecox.cobivecox_coordinates`).
    - ``bridge``: CobivecoX only (else None): 0 ventricles, 1 LV bridge, 2 RV bridge.
    - ``laplace``: the raw Laplace solutions (P1): ``tv`` (0 LV_ENDO, 1 RV_ENDO), ``tm``
      (0 epicardium and septum, 1 endocardium), ``ridge`` (0 epicardium, 1 septum) on the whole
      mesh, and ``ab`` (the apicobasal Laplace solution, 0 near the apex, 1 on the base). For
      CobivecoX also the solutions on the parts (0 outside their part): ``tv_ventricles``,
      ``ridge_ventricles``, ``ab_ventricles`` (the same function as ``ab``), ``ab_lv_bridge``,
      ``rt_lv_bridge``, ``ab_rv_bridge``, ``rt_rv_bridge``. With ``fiber_methods``, the
      fiber-method Laplace solutions (Lagrange of the geometry's degree, fenicsx-ldrb's keys,
      see `fiber_laplace`): ``bayer/<key>`` (``apex``, ``lv``, ``rv``, ``epi``, ``lv_rv``) and
      ``doste/<key>`` (``phi``, ``lv_rv``, ``psi_lv_basal``, ``psi_lv_ot``, ``w_lv``,
      ``psi_rv_basal``, ``psi_rv_ot``, ``w_rv``).
    - ``axes``: the heart axes and the apex.
    - ``valve_centres``: CobivecoX only (else empty): centre of each valve (``mv``, ``av``, ``tv``,
      ``pv``).
    - ``options``: the options of the call (``variant`` as resolved, ``names``,
      ``petsc_options``, ``trajectory_petsc_options``, ``fiber_methods``; None means the package
      defaults, see `solvers`), and ``doste_apex``: with ``"doste"`` the apices used
      (`fiber_laplace.find_apex`) as ``{"lv": [x, y, z], "rv": [x, y, z] or None}`` in plain
      floats, else None. ``bridge_fallbacks``: CobivecoX only (else None), the bridge paths whose
      ends came from the fallback start search because the authors' rule failed on this mesh
      (`bridges.Bridges.fallbacks`, a list of plain dicts; empty when the authors' rule worked
      everywhere; see docs/differences.md). ``bridge_clipped``: CobivecoX only (else None), per
      bridge (``lv``, ``rv``) the largest change of ``rt`` and ``ab`` by their clipping to [1, 1.5]
      (`cobivecox.cobivecox_coordinates`; 0 where nothing was clipped).
    - ``regions``: loaded tags cover the ghost cells as well (io4dolfinx's ``read_meshtags``),
      whereas `regions.regions` returns the owned cells only.
    """

    method: ClassVar[str] = "cobiveco"

    variant: Variant
    tv: dolfinx.fem.Function
    tm: dolfinx.fem.Function
    ab: dolfinx.fem.Function
    rt: dolfinx.fem.Function
    rt_sin: dolfinx.fem.Function
    rt_cos: dolfinx.fem.Function
    bridge: dolfinx.fem.Function | None
    axes: HeartAxes
    valve_centres: dict[str, np.ndarray]

    def fields(self) -> dict[str, dolfinx.fem.Function]:
        """The coordinates under their output names: ``tv``, ``tm``, ``ab``, ``rt``, ``rtSin``,
        ``rtCos`` and, for CobivecoX, ``bridge``."""
        out = {
            "tv": self.tv,
            "tm": self.tm,
            "ab": self.ab,
            "rt": self.rt,
            "rtSin": self.rt_sin,
            "rtCos": self.rt_cos,
        }
        if self.bridge is not None:
            out["bridge"] = self.bridge
        return out

    def attributes(self) -> dict[str, Any]:
        """``variant``, ``axes`` and ``valve_centres`` (arrays as `array`)."""
        return {
            "variant": self.variant,
            "axes": {
                f.name: array(getattr(self.axes, f.name)) for f in dataclass_fields(HeartAxes)
            },
            "valve_centres": {k: array(v) for k, v in self.valve_centres.items()},
        }

    @classmethod
    def from_file(
        cls,
        common: dict[str, Any],
        fields: dict[str, dolfinx.fem.Function],
        attributes: dict[str, Any],
        tags: dict[str, dolfinx.mesh.MeshTags],
    ) -> Self:
        """The result `io.load` read (see `CardiacCoordinates.from_file`)."""
        return cls(
            **common,
            variant=attributes["variant"],
            tv=fields["tv"],
            tm=fields["tm"],
            ab=fields["ab"],
            rt=fields["rt"],
            rt_sin=fields["rtSin"],
            rt_cos=fields["rtCos"],
            bridge=fields.get("bridge"),
            axes=HeartAxes(**{k: from_array(v) for k, v in attributes["axes"].items()}),
            valve_centres={k: from_array(v) for k, v in attributes["valve_centres"].items()},
        )


METHODS[Coordinates.method] = Coordinates


def _named(f: dolfinx.fem.Function, name: str) -> dolfinx.fem.Function:
    f.name = name
    return f


def compute(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    *,
    names: Mapping[str, str] | None = None,
    variant: Variant | None = None,
    fiber_methods: Sequence[str] = (),
    petsc_options: dict | None = None,
    trajectory_petsc_options: dict | None = None,
) -> Coordinates:
    """Compute the Cobiveco or CobivecoX coordinates of a biventricular mesh. Collective.

    Parameters
    ----------
    mesh
        Tetrahedral or hexahedral mesh, of any geometry degree; any unit (all tolerances are
        relative to the mean edge length).
    ffun
        Facet tags of the boundary surfaces.
    markers
        ``name -> (tag, dim)`` (cardiac-geometriesx) or ``name -> [tag]`` (fenicsx-ldrb), with
        LV_ENDO, RV_ENDO, EPI and BASE, plus MV, AV, TV and PV for CobivecoX (default names, see
        `markers.DEFAULT_NAMES`). CobivecoX does not need BASE (UKB meshes have none; EPI then
        covers the whole epicardium, see docs/differences.md).
    names
        Remaps marker names per key, e.g. ``{"lv_endo": "LV", "rv_endo": "RV"}``.
    variant
        ``"cobiveco"`` or ``"cobivecox"``; by default CobivecoX when all four valves are present,
        else Cobiveco.
    fiber_methods
        Also solve the Laplace problems of these rule-based fiber methods, stored in
        ``Coordinates.laplace``: ``"bayer"`` (Bayer et al. 2012, `fiber_laplace.bayer_laplacians`;
        the base is BASE plus the valves) and ``"doste"`` (Doste et al. 2019, CobivecoX only,
        `fiber_laplace.doste_laplacians`, with the apices of `fiber_laplace.find_apex`).
    petsc_options
        PETSc options for the Laplace and extrapolation solves (default
        `solvers.default_petsc_options`, retried once with a direct solve on failure).
    trajectory_petsc_options
        PETSc options for the trajectory-distance solves (default
        `solvers.default_trajectory_petsc_options`, a direct solve).

    Raises
    ------
    ValueError
        If markers are missing, misnamed or partial (three of four valves), or do not fit
        ``variant``, or a fiber method is unknown or needs markers the mesh lacks (``"doste"``
        without CobivecoX valves); checked before any solve.
    """
    check_supported(mesh)
    return _compute(
        mesh,
        ffun,
        markers,
        names=names,
        variant=variant,
        fiber_methods=fiber_methods,
        petsc_options=petsc_options,
        trajectory_petsc_options=trajectory_petsc_options,
    )


def _compute(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: Mapping[str, tuple[int, int] | Sequence[int]],
    *,
    names: Mapping[str, str] | None = None,
    variant: Variant | None = None,
    fiber_methods: Sequence[str] = (),
    petsc_options: dict | None = None,
    trajectory_petsc_options: dict | None = None,
    info: dict | None = None,
) -> Coordinates:
    """`compute`; ``info`` (optional dict) receives the intermediate results ``septum``
    (`transventricular.Septum`), ``transmural`` (`transmural.Transmural`) and, for CobivecoX,
    ``cobivecox`` (the info of `cobivecox.cobivecox_coordinates`)."""
    from . import __version__
    from .apicobasal import apicobasal
    from .axes import heart_axes
    from .bridges import split_bridges
    from .cobivecox import cobivecox_coordinates
    from .fiber_laplace import (
        bayer_laplacians,
        bayer_markers,
        doste_laplacians,
        doste_markers,
        find_apex,
    )
    from .markers import boundaries_from_markers, detect_variant
    from .rotational import rotational
    from .transmural import transmural
    from .transventricular import transventricular

    fiber_methods = list(fiber_methods)
    unknown = [m for m in fiber_methods if m not in FIBER_METHODS]
    if unknown:
        raise ValueError(f"unknown fiber methods {unknown}; choose from {list(FIBER_METHODS)}")
    b = boundaries_from_markers(markers, names)
    variant = detect_variant(b, variant)
    fiber_markers = {"bayer": bayer_markers(b)}
    if "doste" in fiber_methods:
        if variant != "cobivecox":
            raise ValueError(
                "fiber method 'doste' needs the CobivecoX markers (all four valves); "
                f"this mesh is {variant!r}"
            )
        fiber_markers["doste"] = doste_markers(b)

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    septum = transventricular(V, ffun, b, petsc_options)
    tr = transmural(V, ffun, b, septum, variant, petsc_options, trajectory_petsc_options)
    axes = heart_axes(V, ffun, b, septum, variant)
    laplace = {"tv": septum.laplace, "tm": tr.laplace, "ridge": tr.ridge_laplace}
    bridge: dolfinx.fem.Function | None = None
    bridge_fallbacks: list[dict] | None = None
    bridge_clipped: dict | None = None
    valve_centres: dict[str, np.ndarray] = {}
    if variant == "cobiveco":
        rot = rotational(V, ffun, b, septum, tr, axes, petsc_options, trajectory_petsc_options)
        ab = apicobasal(V, ffun, b, tr, rot, axes, petsc_options=petsc_options)
        rt, rt_sin, rt_cos = rot.rt, rot.rt_sin, rot.rt_cos
        laplace["ab"] = rot.ab_laplace
    else:
        br = split_bridges(V, ffun, b, septum, axes, tr.ridge_laplace, petsc_options)
        cinfo: dict = {}
        cx = cobivecox_coordinates(
            V, ffun, b, septum, tr, axes, br, petsc_options, trajectory_petsc_options, info=cinfo
        )
        rt, rt_sin, rt_cos, ab, bridge = (cx[k] for k in ("rt", "rtSin", "rtCos", "ab", "bridge"))
        extra = {k.removeprefix("laplace/"): f for k, f in cx.items() if k.startswith("laplace/")}
        laplace["ab"] = extra["ab_ventricles"]
        laplace.update(extra)
        valve_centres = {k: np.asarray(v, dtype=float).copy() for k, v in br.valve_centres.items()}
        bridge_fallbacks = [dict(r) for r in br.fallbacks]
        bridge_clipped = cinfo["bridge_clipped"]
        if info is not None:
            info["cobivecox"] = cinfo
    if info is not None:
        info.update(septum=septum, transmural=tr)
    doste_apex: dict[str, list[float] | None] | None = None
    for method in dict.fromkeys(fiber_methods):
        m = fiber_markers[method]
        if method == "bayer":
            sol = bayer_laplacians(mesh, ffun, m, petsc_options)
        else:
            apex_lv = find_apex(mesh, ffun, m["lv"], m["mv"])
            apex_rv = find_apex(mesh, ffun, m["rv"], m["tv"])
            doste_apex = {"lv": [float(c) for c in apex_lv], "rv": [float(c) for c in apex_rv]}
            sol = doste_laplacians(mesh, ffun, m, apex_lv, apex_rv, petsc_options)
        laplace.update({f"{method}/{k}": _named(f, f"{method}/{k}") for k, f in sol.items()})

    return Coordinates(
        mesh=mesh,
        ffun=ffun,
        markers={k: tuple(int(t) for t in v) for k, v in markers.items()},
        variant=variant,
        tv=_named(septum.tv, "tv"),
        tm=_named(tr.tm, "tm"),
        ab=_named(ab, "ab"),
        rt=_named(rt, "rt"),
        rt_sin=_named(rt_sin, "rtSin"),
        rt_cos=_named(rt_cos, "rtCos"),
        bridge=None if bridge is None else _named(bridge, "bridge"),
        laplace=laplace,
        axes=axes,
        valve_centres=valve_centres,
        options={
            "variant": variant,
            "names": dict(names or {}),
            "petsc_options": None if petsc_options is None else dict(petsc_options),
            "trajectory_petsc_options": (
                None if trajectory_petsc_options is None else dict(trajectory_petsc_options)
            ),
            "fiber_methods": fiber_methods,
            "doste_apex": doste_apex,
            "bridge_fallbacks": bridge_fallbacks,
            "bridge_clipped": bridge_clipped,
        },
        version=__version__,
    )
