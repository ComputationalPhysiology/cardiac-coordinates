"""Save and load of a hand-built `UVC`."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates import load, save
from cardiac_coordinates.parallel import dof_coordinates, gather
from cardiac_coordinates.uvc import UVC

NAMES = ("z", "rho", "phi", "nu", "phi_sin", "phi_cos")
INFO = {"fallbacks": ["apex"], "septum": {"area_fraction": 0.31, "reaches_base": False}, "n": 3}


@pytest.fixture
def shared_tmp(tmp_path):
    comm = MPI.COMM_WORLD
    return comm.bcast(tmp_path if comm.rank == 0 else None, root=0)


def _septum_facets(mesh, ffun, markers):
    """Facets of the RV_ENDO surface owned by this rank (some septum stand-in)."""
    n = mesh.topology.index_map(mesh.topology.dim - 1).size_local
    tag = markers["RV_ENDO"][0]
    idx = ffun.indices[ffun.values == tag]
    return np.sort(idx[idx < n]).astype(np.int32)


def _build(biv_flat, with_bridge):
    mesh, ffun, markers = biv_flat
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    x = V.tabulate_dof_coordinates()
    funcs = {}
    for i, k in enumerate((*NAMES, "bridge")):
        f = dolfinx.fem.Function(V)
        f.x.array[:] = np.sin(x[:, 0] * (i + 1)) + x[:, 1] * 0.37 * i + x[:, 2]
        funcs[k] = f
    return UVC(
        mesh=mesh,
        ffun=ffun,
        markers=markers,
        laplace={"lv": funcs["z"]},
        options={"threshold": 0.51},
        version="0.0",
        bridge=funcs["bridge"] if with_bridge else None,
        septum_facets=_septum_facets(mesh, ffun, markers),
        apex=np.array([0.1, -0.2, 0.3]),
        info=dict(INFO),
        **{k: funcs[k] for k in NAMES},
    )


def _gathered(c):
    out = {}
    for k, f in {**c.fields(), **{"laplace/" + k: f for k, f in c.laplace.items()}}.items():
        V = f.function_space
        n = V.dofmap.index_map.size_local
        x = gather(V.mesh.comm, dof_coordinates(V)[:n])
        v = gather(V.mesh.comm, f.x.array[:n])
        o = np.lexsort(x.T)
        out[k] = (x[o], v[o])
    return out


def _septum_centres(c):
    """Septum facet midpoints, gathered and sorted (indices are rank-local)."""
    mesh = c.mesh
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, 0)
    mid = dolfinx.mesh.compute_midpoints(mesh, fdim, np.asarray(c.septum_facets, dtype=np.int32))
    mid = gather(mesh.comm, mid)
    return mid[np.lexsort(mid.T)]


@pytest.mark.mpi
@pytest.mark.parametrize("with_bridge", [False, True])
def test_uvc_roundtrip(biv_flat, shared_tmp, with_bridge):
    c = _build(biv_flat, with_bridge)
    fn = shared_tmp / f"uvc{int(with_bridge)}.vtkhdf"
    save(c, fn)
    d = load(fn)
    assert type(d) is UVC
    assert d.method == "uvc"
    assert list(d.fields()) == list(c.fields())
    assert (d.bridge is None) == (not with_bridge)
    ga, gb = _gathered(c), _gathered(d)
    assert set(ga) == set(gb)
    for k in ga:
        assert np.array_equal(ga[k][0], gb[k][0]), k
        assert np.array_equal(ga[k][1], gb[k][1]), k
    for k, f in d.fields().items():
        assert f.name == k
    assert np.array_equal(c.apex, d.apex)
    assert d.apex.dtype == np.float64
    assert d.info == c.info
    assert d.markers == c.markers
    assert d.options == c.options
    assert d.version == c.version
    assert len(_septum_centres(c)) > 0
    assert np.array_equal(_septum_centres(c), _septum_centres(d))


def test_uvc_roundtrip_adios2(biv_flat, shared_tmp):
    c = _build(biv_flat, True)
    fn = shared_tmp / "uvc.bp"
    save(c, fn, backend="adios2")
    d = load(fn, backend="adios2")
    assert type(d) is UVC
    assert d.info == c.info
    assert np.array_equal(_septum_centres(c), _septum_centres(d))


def test_load_non_string_method_raises(biv_flat, shared_tmp):
    import h5py

    from cardiac_coordinates.io import ATTRIBUTES

    fn = shared_tmp / "bad.vtkhdf"
    save(_build(biv_flat, False), fn)
    MPI.COMM_WORLD.Barrier()
    if MPI.COMM_WORLD.rank == 0:
        with h5py.File(fn, "r+") as h:
            h[ATTRIBUTES].attrs["method"] = "[1]"
    MPI.COMM_WORLD.Barrier()
    with pytest.raises(ValueError, match="method"):
        load(fn)
