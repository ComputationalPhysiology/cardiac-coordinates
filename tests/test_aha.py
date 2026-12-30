"""The template (landmark) and prolate-ellipsoid regions of ``cardiac_coordinates.aha`` give the
tags of cardiac-geometriesx 0.23.x (in ``tests/data/integration``), on any number of ranks."""

import subprocess
import sys
import textwrap

from mpi4py import MPI

import fenicsx_compat
import integration_reference as ref
import numpy as np
import pytest

from cardiac_coordinates import aha


def _tags(tags, mesh):
    """The tags of the owned cells, 0 where a cell is untagged (as in the reference)."""
    n = mesh.topology.index_map(mesh.topology.dim).size_local
    values = np.zeros(n, dtype=np.int32)
    values[tags.indices] = tags.values
    return values


def _biv_aha(r):
    return _tags(aha.biv_aha(r.mesh, r.ffun, r.markers, r.landmarks)[0], r.mesh)


def _biv_regions(r, fraction):
    return _tags(aha.biv_regions(r.mesh, r.ffun, r.markers, r.landmarks, fraction)[0], r.mesh)


def _lv_aha(r):
    return _tags(aha.lv_aha(r.mesh, **r.params["lv_aha_kwargs"])[0], r.mesh)


CASES = {"half": 0.5, "third": 1 / 3}


@pytest.mark.mpi
def test_biv_aha_matches_release():
    r = ref.load("ukb_biv_10", MPI.COMM_WORLD)
    assert np.array_equal(_biv_aha(r), r.cell_values("biv_aha"))


@pytest.mark.mpi
@pytest.mark.parametrize("case", ["half", "third"])
def test_biv_regions_matches_release(case):
    r = ref.load("ukb_biv_10", MPI.COMM_WORLD)
    assert np.array_equal(_biv_regions(r, CASES[case]), r.cell_values(f"biv_regions_{case}"))


@pytest.mark.mpi
def test_lv_aha_matches_release():
    r = ref.load("lv_ellipsoid", MPI.COMM_WORLD)
    assert np.array_equal(_lv_aha(r), r.cell_values("lv_aha"))


@pytest.mark.mpi
def test_transventricular_matches_release():
    r = ref.load("ukb_biv_10", MPI.COMM_WORLD)
    u = aha.transventricular(r.mesh, r.ffun, r.markers)
    values = _at_nodes(r.mesh, u)
    assert np.allclose(values, r.vertex_values("transventricular"), atol=1e-8)


def _at_nodes(mesh, u):
    """The P1 function at the geometry nodes (via the cell dofmap)."""
    V = u.function_space
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    geometry = fenicsx_compat.dofmap(mesh)[:ncells]
    dofs = np.stack([V.dofmap.cell_dofs(c) for c in range(ncells)])
    out = np.zeros(len(mesh.geometry.x))
    out[geometry.ravel()] = u.x.array[dofs.ravel()]
    return out


@pytest.mark.mpi
def test_regions_rank_independent():
    """The tags equal the reference on every rank count (the reference is by original index)."""
    comm = MPI.COMM_WORLD
    r = ref.load("ukb_biv_10", comm)
    assert np.array_equal(_biv_aha(r), r.cell_values("biv_aha"))
    for case, fraction in CASES.items():
        assert np.array_equal(_biv_regions(r, fraction), r.cell_values(f"biv_regions_{case}"))
    lv = ref.load("lv_ellipsoid", comm)
    assert np.array_equal(_lv_aha(lv), lv.cell_values("lv_aha"))


@pytest.mark.mpi
@pytest.mark.parametrize("case", ["test_aha_args", "defaults"])
def test_ldrb_aha_matches_release(case):
    """The levels equal fenicsx-ldrb 0.5.0's `gernerate_aha_biv` (DG_0), by original cell index;
    also on 2 ranks (`mpirun -n 2 python -m pytest -m mpi`)."""
    r = ref.load("ukb_biv_clipped_10", MPI.COMM_WORLD)
    kwargs = r.params[f"ldrb_aha_{case}_kwargs"]
    f = aha.ldrb_aha(r.mesh, r.ffun, r.params["ldrb_markers"], **kwargs)
    n = r.mesh.topology.index_map(r.mesh.topology.dim).size_local
    assert np.array_equal(f.x.array[:n], r.cell_values(f"ldrb_aha_{case}"))


@pytest.mark.mpi
@pytest.mark.parametrize("form", ["numpy scalar", "numpy list", "numpy array"])
def test_ldrb_aha_accepts_numpy_integers(form):
    """Markers given as numpy integers (scalars, lists of them, arrays) give the released levels."""
    r = ref.load("ukb_biv_clipped_10", MPI.COMM_WORLD)
    markers = r.params["ldrb_markers"]
    if form == "numpy scalar":
        assert all(len(v) == 1 for v in markers.values())
        markers = {k: np.int32(v[0]) for k, v in markers.items()}
    elif form == "numpy list":
        markers = {k: [np.int64(x) for x in v] for k, v in markers.items()}
    else:
        markers = {k: np.asarray(v, dtype=np.int32) for k, v in markers.items()}
    f = aha.ldrb_aha(r.mesh, r.ffun, markers, **r.params["ldrb_aha_defaults_kwargs"])
    n = r.mesh.topology.index_map(r.mesh.topology.dim).size_local
    assert np.array_equal(f.x.array[:n], r.cell_values("ldrb_aha_defaults"))


def test_no_runtime_dependency():
    code = textwrap.dedent(
        """
        import sys
        sys.modules["ldrb"] = None
        sys.modules["cardiac_geometries"] = None
        import cardiac_coordinates.aha
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("value", [3, [3], (3, 2), [3, 2], np.array([3, 2])])
def test_marker_forms(value):
    assert aha._marker({"MV": value}, "MV") == 3


def test_marker_several_tags_raise():
    """Several tags for one surface raise instead of silently keeping the first."""
    with pytest.raises(ValueError, match="one tag per surface"):
        aha._marker({"MV": [3, 5, 6]}, "MV")
