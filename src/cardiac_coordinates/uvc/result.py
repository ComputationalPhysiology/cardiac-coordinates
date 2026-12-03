"""`UVC`: the result of the Universal Ventricular Coordinates (Bayer et al. 2018)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Self

import dolfinx
import numpy as np

from ..result import METHODS, CardiacCoordinates, array, from_array

__all__ = ["UVC"]

#: the name of the septum facet tags in a saved file
SEPTUM_TAGS = "septum_facets"


@dataclass
class UVC(CardiacCoordinates):
    """The Universal Ventricular Coordinates of a biventricular or LV-only mesh.

    A `CardiacCoordinates` with ``method = "uvc"`` (the base's fields are documented there);
    those specific to UVC are:

    - ``z``, ``rho``, ``phi``, ``nu``, ``phi_sin``, ``phi_cos``: the coordinates, P1 functions on
      the mesh vertices (also on a higher-order mesh): ``z`` apicobasal, ``rho`` transmural,
      ``phi`` rotational, ``nu`` ventricle (-1 LV, +1 RV; -1 everywhere on an LV-only mesh),
      ``phi_sin`` and ``phi_cos`` the sine and cosine of ``phi``.
    - ``bridge``: when ``compute`` cut valve bridges off (``bridges=...``, else None): 0
      ventricles, 1 LV bridge, 2 RV bridge (a vertex on both bridges is 2); 0 on a bridge whose
      cut failed.
    - ``septum_facets``: the RV septum: the facets of ``mesh`` owned by this rank (local indices);
      empty on an LV-only mesh.
    - ``apex``: the apex used, a point (3,).
    - ``info``: what the computation did, JSON-able: ``geometry`` (``"biv"`` or ``"lv"``), the
      fallbacks taken and the numbers that justify the choices; on an LV-only mesh also
      ``phi_anchor`` (the anchor of φ and its sign rule, ``phi_sign_check``) and
      ``centreline_levels``. ``options`` records ``septum_point`` and ``anterior_point`` (None
      unless given; LV-only meshes) besides the other inputs of ``compute``.
    """

    method: ClassVar[str] = "uvc"

    z: dolfinx.fem.Function
    rho: dolfinx.fem.Function
    phi: dolfinx.fem.Function
    nu: dolfinx.fem.Function
    phi_sin: dolfinx.fem.Function
    phi_cos: dolfinx.fem.Function
    bridge: dolfinx.fem.Function | None
    septum_facets: np.ndarray
    apex: np.ndarray
    info: dict[str, Any]

    def fields(self) -> dict[str, dolfinx.fem.Function]:
        """The coordinates under their output names: ``z``, ``rho``, ``phi``, ``nu``,
        ``phi_sin``, ``phi_cos`` and, with valve bridges, ``bridge``."""
        out = {
            "z": self.z,
            "rho": self.rho,
            "phi": self.phi,
            "nu": self.nu,
            "phi_sin": self.phi_sin,
            "phi_cos": self.phi_cos,
        }
        if self.bridge is not None:
            out["bridge"] = self.bridge
        return out

    def attributes(self) -> dict[str, Any]:
        """``apex`` (as `array`) and ``info``."""
        return {"apex": array(self.apex), "info": self.info}

    def facet_tags(self) -> dict[str, dolfinx.mesh.MeshTags]:
        """The septum facets as tags (value 1), which io4dolfinx reads on any number of ranks;
        none for an empty septum (io4dolfinx cannot write tags without a facet on any rank, and
        `from_file` reads the absence as an empty septum). Collective."""
        fdim = self.mesh.topology.dim - 1
        # tags hold each facet once: the owned ones (a loaded result has no others)
        idx = np.unique(np.asarray(self.septum_facets, dtype=np.int32))
        if self.mesh.comm.allreduce(int(idx.size)) == 0:
            return {}
        return {
            SEPTUM_TAGS: dolfinx.mesh.meshtags(
                self.mesh, fdim, idx, np.ones(len(idx), dtype=np.int32)
            )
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
        t = tags.get(SEPTUM_TAGS)
        if t is None:  # an empty septum is not stored
            septum = np.empty(0, dtype=np.int32)
        else:
            owned = t.indices < common["mesh"].topology.index_map(t.dim).size_local
            septum = np.sort(t.indices[owned & (t.values == 1)]).astype(np.int32)
        return cls(
            **common,
            z=fields["z"],
            rho=fields["rho"],
            phi=fields["phi"],
            nu=fields["nu"],
            phi_sin=fields["phi_sin"],
            phi_cos=fields["phi_cos"],
            bridge=fields.get("bridge"),
            septum_facets=septum,
            apex=from_array(attributes["apex"]),
            info=attributes["info"],
        )


METHODS[UVC.method] = UVC
