import dataclasses
import warnings

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest

from cardiac_coordinates import Coordinates, compute, load, save
from cardiac_coordinates.parallel import dof_coordinates, gather

# On the coarse BiV ellipsoids the lambda search of the apicobasal extrapolation falls back to the
# initial lambda with this warning (MATLAB's catch; docs/differences.md): expected there.
LAMBDA = "Optimization of lambda failed"


@pytest.fixture
def shared_tmp(tmp_path):
    """A folder that is the same on every rank (tmp_path differs per rank under mpirun)."""
    comm = MPI.COMM_WORLD
    return comm.bcast(tmp_path if comm.rank == 0 else None, root=0)


@pytest.fixture(scope="module")
def flat(biv_flat):
    """Cobiveco coordinates of `biv_flat`, with the Bayer Laplace solutions (keys with ``/``)."""
    mesh, ffun, markers = biv_flat
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=LAMBDA)
        return compute(mesh, ffun, markers, fiber_methods=("bayer",))


def _functions(c: Coordinates) -> dict[str, dolfinx.fem.Function]:
    return {**c.fields(), **{f"laplace/{k}": f for k, f in c.laplace.items()}}


def _gathered(c: Coordinates):
    """Every field and Laplace solution, gathered on every rank over the owned dofs and sorted by
    exact dof coordinates (vertices, plus the mid-edge nodes for Lagrange of geometry degree 2),
    as ``name -> (coordinates, values)``."""
    out = {}
    for k, f in _functions(c).items():
        V = f.function_space
        n = V.dofmap.index_map.size_local
        x = gather(V.mesh.comm, dof_coordinates(V)[:n])
        v = gather(V.mesh.comm, f.x.array[:n])
        o = np.lexsort(x.T)
        out[k] = (x[o], v[o])
    return out


def _facet_rows(mesh: dolfinx.mesh.Mesh, ffun: dolfinx.mesh.MeshTags) -> np.ndarray:
    """Owned tagged facets as rows (sorted vertex coordinates, tag), gathered and sorted."""
    fdim = mesh.topology.dim - 1
    owned = ffun.indices[ffun.indices < mesh.topology.index_map(fdim).size_local]
    values = ffun.values[: len(owned)]
    nodes = dolfinx.mesh.entities_to_geometry(mesh, fdim, owned, False)[:, :3]
    pts = mesh.geometry.x[nodes]  # (n, 3 vertices, 3)
    pts = np.array([p[np.lexsort(p.T)] for p in pts]).reshape(len(owned), 9)
    rows = gather(mesh.comm, np.hstack([pts, values[:, None].astype(float)]))
    return rows[np.lexsort(rows.T)]


def _assert_same(a: Coordinates, b: Coordinates, ga=None) -> None:
    """``b`` (loaded) equals ``a`` (saved): every field, Laplace solution and attribute. ``ga``
    is `_gathered` of ``a`` when it was taken on another communicator."""
    ga = _gathered(a) if ga is None else ga
    gb = _gathered(b)
    assert set(ga) == set(gb)
    for k in ga:
        assert np.array_equal(ga[k][0], gb[k][0]), k
        assert np.array_equal(ga[k][1], gb[k][1]), k
    for k, f in b.fields().items():
        assert f.name == k
        assert f.function_space.element.basix_element.degree == 1
    for k, f in a.laplace.items():
        g = b.laplace[k]
        assert g.function_space.element.basix_element.degree == (
            f.function_space.element.basix_element.degree
        )
    assert b.markers == a.markers
    assert b.variant == a.variant
    assert b.version == a.version
    assert b.options == a.options
    for field in dataclasses.fields(a.axes):
        x, y = getattr(a.axes, field.name), getattr(b.axes, field.name)
        assert isinstance(y, np.ndarray) and y.dtype == np.float64, field.name
        assert np.array_equal(x, y), field.name
    assert set(b.valve_centres) == set(a.valve_centres)
    for k in a.valve_centres:
        assert np.array_equal(a.valve_centres[k], b.valve_centres[k]), k
    assert (b.bridge is None) == (a.bridge is None)


@pytest.mark.mpi
def test_roundtrip_vtkhdf(flat, shared_tmp):
    fn = shared_tmp / "coords.vtkhdf"
    save(flat, fn)
    c = load(fn)
    assert isinstance(c, Coordinates)
    assert c.mesh.comm.size == MPI.COMM_WORLD.size
    _assert_same(flat, c)
    assert any(k.startswith("bayer/") for k in c.laplace)
    assert np.array_equal(_facet_rows(flat.mesh, flat.ffun), _facet_rows(c.mesh, c.ffun))


@pytest.mark.mpi
def test_roundtrip_other_ranks(flat, shared_tmp):
    """Saved on all ranks of COMM_WORLD (2 under mpirun -n 2), loaded on one rank."""
    comm = MPI.COMM_WORLD
    fn = shared_tmp / "coords.vtkhdf"
    save(flat, fn)
    ga = _gathered(flat)
    facets = _facet_rows(flat.mesh, flat.ffun)
    if comm.rank == 0:
        c = load(fn, comm=MPI.COMM_SELF)
        assert c.mesh.comm.size == 1
        _assert_same(flat, c, ga=ga)
        assert np.array_equal(facets, _facet_rows(c.mesh, c.ffun))
    comm.barrier()


def _cobivecox_like(c: Coordinates) -> Coordinates:
    """``c`` dressed as a CobivecoX result: a bridge field, valve centres and the ``ab`` /
    ``ab_ventricles`` alias (the same Function, as `compute` returns for CobivecoX)."""
    V = c.tv.function_space
    bridge = dolfinx.fem.Function(V, name="bridge")
    bridge.x.array[:] = np.round(2 * c.ab.x.array)
    ab = c.laplace["ab"]
    laplace = {**c.laplace, "ab_ventricles": ab, "rt_lv_bridge": c.laplace["tm"]}
    return dataclasses.replace(
        c,
        variant="cobivecox",
        bridge=bridge,
        laplace=laplace,
        valve_centres={"mv": np.array([1.0, 2.0, 3.0]), "av": np.array([0.1, -0.2, 1 / 3])},
    )


@pytest.mark.mpi
def test_roundtrip_cobivecox_aliases(flat, shared_tmp):
    cx = _cobivecox_like(flat)
    fn = shared_tmp / "cx.vtkhdf"
    save(cx, fn)
    c = load(fn)
    _assert_same(cx, c)
    assert c.bridge is not None and c.bridge.name == "bridge"
    assert c.laplace["ab"] is c.laplace["ab_ventricles"]
    assert c.laplace["rt_lv_bridge"] is c.laplace["tm"]
    assert c.laplace["ab"] is not c.ab


@pytest.mark.mpi
def test_roundtrip_p2(biv_fine_p2, flat, shared_tmp):
    """On a geometry of degree 2: P1 coordinates stay P1 and exact at the vertices, the
    Lagrange-2 Laplace solutions (fiber methods) come back in Lagrange 2."""
    mesh, ffun, markers = biv_fine_p2
    V1 = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    V2 = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))

    def p1(name, expr):
        f = dolfinx.fem.Function(V1, name=name)
        f.interpolate(expr)
        return f

    # `_gathered` sorts Lagrange-2 dofs by geometry nodes too: check that they coincide
    assert np.allclose(dof_coordinates(V2), V2.tabulate_dof_coordinates(), rtol=0, atol=1e-12)
    lap2 = dolfinx.fem.Function(V2, name="bayer/apex")
    lap2.interpolate(lambda x: np.sin(x[0]) * x[1] + x[2] ** 2)
    c = Coordinates(
        mesh=mesh,
        ffun=ffun,
        markers={k: tuple(v) for k, v in markers.items()},
        variant="cobiveco",
        tv=p1("tv", lambda x: (x[0] > 0).astype(float)),
        tm=p1("tm", lambda x: np.cos(x[0] * x[1])),
        ab=p1("ab", lambda x: np.exp(x[2] / 10)),
        rt=p1("rt", lambda x: np.arctan2(x[1], x[0]) / (2 * np.pi) % 1.0),
        rt_sin=p1("rtSin", lambda x: np.sin(x[1])),
        rt_cos=p1("rtCos", lambda x: np.cos(x[1])),
        bridge=None,
        laplace={"tv": p1("lap_tv", lambda x: x[0] ** 3), "bayer/apex": lap2},
        axes=flat.axes,
        valve_centres={},
        options={"variant": "cobiveco", "fiber_methods": ["bayer"], "petsc_options": None},
        version="0.0.0",
    )
    fn = shared_tmp / "p2.vtkhdf"
    save(c, fn)
    c2 = load(fn)
    _assert_same(c, c2)
    assert c2.laplace["bayer/apex"].function_space.element.basix_element.degree == 2
    assert np.array_equal(_facet_rows(mesh, ffun), _facet_rows(c2.mesh, c2.ffun))


def test_save_writes_method(flat, shared_tmp):
    import io4dolfinx

    from cardiac_coordinates.io import ATTRIBUTES, _decode

    fn = shared_tmp / "method.vtkhdf"
    save(flat, fn)
    raw = io4dolfinx.read_attributes(fn, MPI.COMM_WORLD, ATTRIBUTES, backend="h5py")
    assert _decode(raw["method"]) == "cobiveco"


def _drop_attribute(fn, name):
    import h5py

    from cardiac_coordinates.io import ATTRIBUTES

    MPI.COMM_WORLD.Barrier()
    if MPI.COMM_WORLD.rank == 0:
        with h5py.File(fn, "r+") as h:
            del h[ATTRIBUTES].attrs[name]
    MPI.COMM_WORLD.Barrier()


def test_load_file_without_method_is_cobiveco(flat, shared_tmp):
    fn = shared_tmp / "old.vtkhdf"
    save(flat, fn)
    _drop_attribute(fn, "method")
    c = load(fn)
    assert type(c) is Coordinates
    _assert_same(flat, c)


def test_unknown_method_raises(flat, shared_tmp):
    import h5py

    from cardiac_coordinates.io import ATTRIBUTES

    fn = shared_tmp / "unknown.vtkhdf"
    save(flat, fn)
    MPI.COMM_WORLD.Barrier()
    if MPI.COMM_WORLD.rank == 0:
        with h5py.File(fn, "r+") as h:
            h[ATTRIBUTES].attrs["method"] = '"nonsense"'
    MPI.COMM_WORLD.Barrier()
    with pytest.raises(ValueError, match="nonsense"):
        load(fn)


def test_pyvista_backend_error(flat, shared_tmp):
    with pytest.raises(ValueError, match="VTKHDF.*ADIOS2"):
        save(flat, shared_tmp / "coords.vtu", backend="pyvista")
    with pytest.raises(ValueError, match="VTKHDF.*ADIOS2"):
        load(shared_tmp / "coords.vtu", backend="pyvista")


@pytest.mark.mpi
@pytest.mark.parametrize("backend", ["adios2", "h5py"])
def test_roundtrip_adios2(flat, shared_tmp, backend):
    """The function-checkpoint backends (ADIOS2, and h5py which needs no extra package)."""
    if backend == "adios2":
        pytest.importorskip("adios2")
    cx = _cobivecox_like(flat)
    fn = shared_tmp / ("coords.bp" if backend == "adios2" else "coords.h5")
    save(cx, fn, backend=backend)
    c = load(fn, backend=backend)
    _assert_same(cx, c)
    assert c.laplace["ab"] is c.laplace["ab_ventricles"]
    assert np.array_equal(_facet_rows(cx.mesh, cx.ffun), _facet_rows(c.mesh, c.ffun))


def test_load_rejects_other_files(flat, shared_tmp):
    import io4dolfinx

    fn = shared_tmp / "mesh_only.vtkhdf"
    io4dolfinx.write_mesh(fn, flat.mesh, mode=io4dolfinx.FileMode.write, backend="vtkhdf")
    with pytest.raises(ValueError, match="not written by cardiac_coordinates.save"):
        load(fn)
    with pytest.raises(FileNotFoundError):
        load(shared_tmp / "missing.vtkhdf")


def _region_rows(mesh: dolfinx.mesh.Mesh, tags: dolfinx.mesh.MeshTags) -> np.ndarray:
    """Owned tagged cells as rows (sorted vertex coordinates, tag), gathered and sorted."""
    tdim = mesh.topology.dim
    owned = tags.indices < mesh.topology.index_map(tdim).size_local
    cells, values = tags.indices[owned], tags.values[owned]
    nodes = dolfinx.mesh.entities_to_geometry(mesh, tdim, cells, False)[:, :4]
    pts = mesh.geometry.x[nodes]
    pts = np.array([p[np.lexsort(p.T)] for p in pts]).reshape(len(cells), 12)
    rows = gather(mesh.comm, np.hstack([pts, values[:, None].astype(float)]))
    return rows[np.lexsort(rows.T)]


@pytest.mark.mpi
@pytest.mark.parametrize("backend", ["vtkhdf", "h5py", "adios2"])
def test_roundtrip_regions(flat, shared_tmp, backend):
    """Regions saved into the result file (cell tags ``regions`` and their markers) come back
    with `load` as ``Coordinates.regions``; a result saved without them loads with None, and a
    loaded result saves its regions again."""
    from cardiac_coordinates import region_markers, regions

    if backend == "adios2":
        pytest.importorskip("adios2")
    tags, markers, _ = regions(flat)
    assert flat.regions is None
    suffix = {"vtkhdf": ".vtkhdf", "h5py": ".h5", "adios2": ".bp"}[backend]
    fn = shared_tmp / f"regions{suffix}"
    save(flat, fn, backend=backend, regions=(tags, markers))
    c = load(fn, backend=backend)
    _assert_same(flat, c)
    assert c.regions is not None
    ltags, lmarkers = c.regions
    assert lmarkers == markers == region_markers()
    assert ltags.dim == 3 and ltags.name == "regions"
    assert np.array_equal(_region_rows(flat.mesh, tags), _region_rows(c.mesh, ltags))

    fn2 = shared_tmp / f"again{suffix}"
    save(c, fn2, backend=backend)  # the loaded regions
    c2 = load(fn2, backend=backend)
    assert c2.regions is not None and c2.regions[1] == markers
    assert np.array_equal(_region_rows(flat.mesh, tags), _region_rows(c2.mesh, c2.regions[0]))

    fn3 = shared_tmp / f"none{suffix}"
    save(flat, fn3, backend=backend)
    assert load(fn3, backend=backend).regions is None


@pytest.mark.mpi
def test_roundtrip_regions_other_ranks(flat, shared_tmp):
    """Regions saved on all ranks of COMM_WORLD, loaded on one rank (and the triple `regions`
    returns is accepted)."""
    from cardiac_coordinates import regions

    comm = MPI.COMM_WORLD
    result = regions(flat)
    fn = shared_tmp / "regions.vtkhdf"
    save(flat, fn, regions=result)
    rows = _region_rows(flat.mesh, result[0])
    if comm.rank == 0:
        c = load(fn, comm=MPI.COMM_SELF)
        assert c.regions is not None and c.regions[1] == result[1]
        assert np.array_equal(rows, _region_rows(c.mesh, c.regions[0]))
    comm.barrier()


@pytest.mark.mpi
@pytest.mark.parametrize("suffix", [".bp", ".h5", ".vtkhdf"])
def test_backend_from_suffix(flat, shared_tmp, suffix):
    """Without ``backend``, save and load pick it from the suffix as the CLI does (``.bp``
    ADIOS2, ``.h5`` h5py, else VTKHDF), so a CLI output loads without naming the backend."""
    from cardiac_coordinates.io import backend_from_suffix

    if suffix == ".bp":
        pytest.importorskip("adios2")
    fn = shared_tmp / f"coords{suffix}"
    save(flat, fn)
    c = load(fn)
    _assert_same(flat, c)
    # the file is in the suffix's format: it also loads with the backend named
    _assert_same(flat, load(fn, backend=backend_from_suffix(fn)))
    assert backend_from_suffix(fn) == {".bp": "adios2", ".h5": "h5py"}.get(suffix, "vtkhdf")


def test_backend_from_suffix_default():
    from cardiac_coordinates.io import backend_from_suffix

    assert backend_from_suffix("x.VTKHDF") == "vtkhdf"
    assert backend_from_suffix("x.H5") == "h5py"
    assert backend_from_suffix("x") == "vtkhdf"
    assert backend_from_suffix("x.vtu") == "vtkhdf"


def test_load_other_format_version(flat, shared_tmp, monkeypatch):
    """A file of another format version says so (and to upgrade), not "not written by save"."""
    import cardiac_coordinates.io as cio

    fn = shared_tmp / "future.vtkhdf"
    monkeypatch.setattr(cio, "FORMAT", 2)
    save(flat, fn)
    monkeypatch.setattr(cio, "FORMAT", 1)
    with pytest.raises(ValueError, match=r"file format 2.*reads format 1.*cardiac-coordinates"):
        load(fn)
