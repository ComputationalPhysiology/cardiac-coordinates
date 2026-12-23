"""The cell types cardiac-coordinates supports: tetrahedra and hexahedra."""

from __future__ import annotations

import dolfinx

__all__ = ["check_supported", "is_hex"]

_SUPPORTED = (dolfinx.mesh.CellType.tetrahedron, dolfinx.mesh.CellType.hexahedron)


def is_hex(mesh: dolfinx.mesh.Mesh) -> bool:
    """Whether ``mesh`` is hexahedral."""
    return mesh.topology.cell_type == dolfinx.mesh.CellType.hexahedron


def check_supported(mesh: dolfinx.mesh.Mesh) -> None:
    """Raise a ValueError unless ``mesh`` is tetrahedral or hexahedral (one cell type)."""
    types = mesh.topology.entity_types[mesh.topology.dim]
    if len(types) != 1:
        names = ", ".join(t.name for t in types)
        raise ValueError(
            f"cardiac-coordinates supports tetrahedral and hexahedral meshes, got a mixed mesh "
            f"({names})"
        )
    if types[0] not in _SUPPORTED:
        raise ValueError(
            f"cardiac-coordinates supports tetrahedral and hexahedral meshes, got {types[0].name}"
        )
