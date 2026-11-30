# Ported from Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), computeTransmural.m.
# Copyright 2021 Steffen Schuler, Karlsruhe Institute of Technology. Licensed under Apache-2.0.
# Modified: ported to Python/dolfinx without remeshing.
"""Transmural coordinate (0 on epicardium and septum, 1 on endocardium) and ridge Laplace."""

from __future__ import annotations

from dataclasses import dataclass

import dolfinx
import numpy as np

from .markers import Boundaries, Variant
from .solvers import laplace, normalized_gradient, trajectory_distance
from .transventricular import Septum, boundary_dofs

__all__ = ["Transmural", "ridge_laplace", "transmural"]


@dataclass(frozen=True)
class Transmural:
    """Transmural result (all P1 functions).

    - ``laplace``: 0 on epi and septum, 1 on endo; its normalised gradient gives the trajectories.
    - ``d_epi``, ``d_endo``: trajectory distances from the epi/septal and the endo surfaces.
    - ``tm``: ``d_epi / (d_epi + d_endo)`` clipped to [0, 1]; 0 where both distances vanish.
    - ``ridge_laplace``: 0 on epi, 1 on septum.
    """

    laplace: dolfinx.fem.Function
    d_epi: dolfinx.fem.Function
    d_endo: dolfinx.fem.Function
    tm: dolfinx.fem.Function
    ridge_laplace: dolfinx.fem.Function


def _epi_dofs(V, ffun, b: Boundaries, septum: Septum, variant: Variant) -> np.ndarray:
    """Epicardial dofs of ``computeTransmural.m``: EPI (plus BASE for CobivecoX) minus septal."""
    epi_tags = [b.epi]
    if variant == "cobivecox" and b.base is not None:
        epi_tags.append(b.base)
    return np.setdiff1d(boundary_dofs(V, ffun, epi_tags), septum.septal_dofs).astype(np.int32)


def ridge_laplace(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    septum: Septum,
    variant: Variant,
    petsc_options: dict | None = None,
) -> dolfinx.fem.Function:
    """The ridge Laplace solution alone (0 on the epicardial set, 1 on the septal vertices), as
    `Transmural.ridge_laplace`."""
    # computeTransmural.m: the CobivecoX branch comments "exclude the basal part", but
    # idsEpiNoBase = setdiff(idsEpi, idsSept) and idsEpi already holds classes 1|2 (EPI and BASE).
    # The code wins: the ridge zero set is the same epicardial set as for the tm Laplace.
    epi = _epi_dofs(V, ffun, b, septum, variant)
    return laplace(
        V, [(epi, 0.0), (septum.septal_dofs, 1.0)], petsc_options=petsc_options,
        name="ridge_laplace",
    )  # fmt: skip


def transmural(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    b: Boundaries,
    septum: Septum,
    variant: Variant,
    petsc_options: dict | None = None,
    trajectory_petsc_options: dict | None = None,
) -> Transmural:
    """Transmural coordinate and ridge Laplace on the P1 space ``V``.

    As in ``computeTransmural.m``: the epicardial set is EPI (plus BASE for CobivecoX; the flat
    Cobiveco base is not part of it), the septal vertices are removed from the epicardial and
    endocardial sets, and the ridge Laplace uses the same epicardial set (see the comment below).
    ``trajectory_petsc_options`` governs the trajectory-distance solves (default
    `solvers.default_trajectory_petsc_options`, a direct solve), ``petsc_options`` all others.
    """
    sept = septum.septal_dofs
    epi = _epi_dofs(V, ffun, b, septum, variant)
    endo = np.setdiff1d(boundary_dofs(V, ffun, [b.lv_endo, b.rv_endo]), sept)
    # Cobiveco labels every surface vertex with one class and the epicardial classes (1 base,
    # 2 epi) come before the endocardial ones (3, 4), so a vertex on the rim between the base or
    # epicardium and an endocardium is not endocardial. Without this, such a vertex would carry
    # two contradicting Dirichlet values.
    outer = [b.epi] + ([b.base] if b.base is not None else [])
    endo = np.setdiff1d(endo, boundary_dofs(V, ffun, outer)).astype(np.int32)
    zero = np.union1d(epi, sept).astype(np.int32)

    u = laplace(V, [(zero, 0.0), (endo, 1.0)], petsc_options=petsc_options, name="tm_laplace")
    T = normalized_gradient(u)
    d_epi = trajectory_distance(V, T, zero, trajectory_petsc_options, name="d_epi")
    T_neg = dolfinx.fem.Function(T.function_space)
    T_neg.x.array[:] = -T.x.array
    d_endo = trajectory_distance(V, T_neg, endo, trajectory_petsc_options, name="d_endo")

    tm = dolfinx.fem.Function(V, name="tm")
    a, c = d_epi.x.array, d_endo.x.array
    total = a + c
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(total != 0.0, a / total, 0.0)
    tm.x.array[:] = np.clip(np.nan_to_num(ratio, nan=0.0), 0.0, 1.0)
    # exact boundary values
    tm.x.array[zero] = 0.0
    tm.x.array[endo] = 1.0
    tm.x.scatter_forward()

    ridge = ridge_laplace(V, ffun, b, septum, variant, petsc_options)
    return Transmural(laplace=u, d_epi=d_epi, d_endo=d_endo, tm=tm, ridge_laplace=ridge)
