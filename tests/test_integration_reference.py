"""The reference data of the released fenicsx-ldrb and cardiac-geometriesx rebuilds on any number
of ranks."""

from mpi4py import MPI

import dolfinx
import integration_reference as ref
import numpy as np
import pytest


@pytest.mark.mpi
@pytest.mark.parametrize("name", ref.NAMES)
def test_reference_roundtrip(name):
    comm = MPI.COMM_WORLD
    r = ref.load(name, comm)
    stored = np.load(ref.DATA / f"{name}.npz")
    topology = r.mesh.topology

    ncells = topology.index_map(topology.dim).size_local
    assert comm.allreduce(ncells, op=MPI.SUM) == len(stored["cells"])
    assert r.params["versions"]["fenicsx-ldrb"] == "0.5.0"
    assert r.signatures

    # facet tags per marker: each tagged facet is found exactly once among the owned facets
    imap = topology.index_map(topology.dim - 1)
    owned = r.ffun.indices[r.ffun.indices < imap.size_local]
    values = r.ffun.values[np.searchsorted(r.ffun.indices, owned)]
    assert r.markers
    for marker, (tag, dim) in r.markers.items():
        assert dim == 2
        count = comm.allreduce(int(np.sum(values == tag)), op=MPI.SUM)
        assert count == np.sum(stored["facet_values"] == tag), marker

    for key, array in r.expected.items():
        if array.shape == (len(stored["cells"]),):
            assert len(r.cell_values(key)) == ncells
        elif array.shape == (len(stored["points"]),):
            assert len(r.vertex_values(key)) == len(r.mesh.geometry.x)


@pytest.mark.mpi
def test_laplace_reference_meets_its_boundary_values():
    """Mapping P1 data by original vertex index puts the values at the right vertices: the stored
    Laplace solution is 0 on the ENDO and 1 on the EPI facets."""
    comm = MPI.COMM_WORLD
    r = ref.load("lv_ellipsoid", comm)
    mesh = r.mesh
    values = r.vertex_values("laplace_endo_epi")
    fdim = mesh.topology.dim - 1
    geometry = dolfinx.mesh.entities_to_geometry(mesh, fdim, r.ffun.indices)
    for marker, value in (("ENDO", 0.0), ("EPI", 1.0)):
        nodes = np.unique(geometry[r.ffun.values == r.markers[marker][0]])
        assert np.allclose(values[nodes], value, atol=1e-10)
