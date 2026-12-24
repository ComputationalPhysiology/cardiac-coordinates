"""Test helper: coordinates on a hexahedral mesh against the same mesh split into tetrahedra.

The split (`hexsplit.split_hexahedra`, 24 tetrahedra per hexahedron around the face and cell
centres) covers the same domain and keeps every hexahedral node, so the two results are compared
node by node at the hexahedral nodes. Serial only (the split is).
"""

from __future__ import annotations

import warnings

import numpy as np
from hexsplit import p1_values_at_nodes, split_hexahedra

#: the coordinates compared, per method; ``rt`` and ``phi`` are angles (periods 1 and 2 pi)
COORDINATES = {
    "cobiveco": ("tv", "tm", "ab", "rt"),
    "cobivecox": ("tv", "tm", "ab", "rt"),
    "uvc": ("z", "rho", "phi"),
}
PERIOD = {"rt": 1.0, "phi": 2.0 * np.pi}


def compute(method: str, mesh, ffun, markers, **kwargs):
    import cardiac_coordinates
    from cardiac_coordinates import uvc

    fn = uvc.compute if method == "uvc" else cardiac_coordinates.compute
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Optimization of lambda failed")
        return fn(mesh, ffun, markers, **kwargs)


def difference(name: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b|, on the circle for the angles."""
    d = np.abs(a - b)
    if name in PERIOD:
        p = PERIOD[name]
        d = np.minimum(d % p, p - d % p)
    return d


def agreement(method: str, mesh, ffun, markers, **kwargs) -> dict[str, tuple[float, float]]:
    """Per coordinate: (median, 95th percentile) of the node-by-node difference between the
    coordinates on the hexahedral ``mesh`` and on its split into tetrahedra."""
    tet, tet_ffun, nodes = split_hexahedra(mesh, ffun)
    h = compute(method, mesh, ffun, markers, **kwargs)
    t = compute(method, tet, tet_ffun, markers, **kwargs)
    out = {}
    for name in COORDINATES[method]:
        a = p1_values_at_nodes(getattr(h, name))[:, 0]
        b = p1_values_at_nodes(getattr(t, name))[nodes, 0]
        d = difference(name, a, b)
        out[name] = (float(np.median(d)), float(np.quantile(d, 0.95)))
    return out
