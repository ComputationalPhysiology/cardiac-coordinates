from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from cardiac_coordinates.parallel import canonical_ids, dof_coordinates, gather, or_reduce
from cardiac_coordinates.uvc import boundaries
from cardiac_coordinates.uvc.septum import rv_septum
from cardiac_coordinates.uvc.split import (
    THRESHOLD,
    Split,
    _dirichlet_dofs,
    _largest_component,
    fill,
    split,
)

# --- helpers ----------------------------------------------------------------------------------


def _inputs(name, request):
    """(V, ffun, b, septum facets) of a fixture: geo1 with Cobiveco's own RV septum (class 6, the
    input of ``@uvc``), the ellipsoids with the default (ridge Laplace) septum."""
    geo = request.getfixturevalue(name)
    mesh, ffun, markers = geo[:3]
    b = boundaries(markers)
    septum = geo[3] if name.startswith("geo1") else rv_septum(mesh, ffun, b)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    return V, ffun, b, septum


_cache: dict = {}


def _split(name, request):
    key = (name, MPI.COMM_WORLD.size)
    if key not in _cache:
        V, ffun, b, septum = _inputs(name, request)
        _cache[key] = (V, ffun, b, septum, split(V, ffun, b, septum))
    return _cache[key]


def _by_canon(V, values):
    """Owned ``values`` of all ranks ordered by canonical id (the same on every rank)."""
    n = V.dofmap.index_map.size_local
    canon = gather(V.mesh.comm, canonical_ids(V)[:n])
    vals = gather(V.mesh.comm, np.asarray(values)[:n])
    return vals[np.argsort(canon)]


def _canon_values(s: Split):
    """Per side, the parent canonical id of each submesh dof (as float): `fill` then gives each
    vertex the canonical id of the vertex its value comes from."""
    canon = canonical_ids(s.nu.function_space).astype(float)
    return s.lv.from_parent(canon), s.rv.from_parent(canon)


def _cell_components(V, cell_mask):
    """Face-connected components of the owned cells in ``cell_mask``, gathered by canonical keys
    (an implementation independent of the module's): (keys (m, 4) sorted rows, labels (m,))."""
    canon = canonical_ids(V)
    n_owned = V.mesh.topology.index_map(V.mesh.topology.dim).size_local
    cd = V.dofmap.list[:n_owned][np.asarray(cell_mask)[:n_owned]]
    keys = gather(V.mesh.comm, np.sort(canon[cd], axis=1).reshape(-1, 4))
    keys = keys[np.lexsort(keys.T[::-1])]
    m = keys.shape[0]
    faces = np.concatenate([keys[:, [1, 2, 3]], keys[:, [0, 2, 3]], keys[:, [0, 1, 3]],
                            keys[:, [0, 1, 2]]])  # fmt: skip
    owner = np.tile(np.arange(m), 4)
    o = np.lexsort(faces.T[::-1])
    faces, owner = faces[o], owner[o]
    same = np.all(faces[1:] == faces[:-1], axis=1)
    a, b = owner[:-1][same], owner[1:][same]
    graph = coo_matrix((np.ones(a.size), (a, b)), shape=(m, m))
    return keys, connected_components(graph, directed=False)[1]


def _cell_keys(V, cells):
    """Canonical keys of the owned ones of the local ``cells`` of all ranks, as a set."""
    canon = canonical_ids(V)
    n_owned = V.mesh.topology.index_map(V.mesh.topology.dim).size_local
    cells = np.asarray(cells)
    cd = V.dofmap.list[cells[cells < n_owned]]
    return {tuple(r) for r in gather(V.mesh.comm, np.sort(canon[cd], axis=1).reshape(-1, 4))}


FIXTURES = ["biv_flat", "biv_fine", "geo1"]


# --- unit tests on a cube ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def cube():
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 6, 6, 6)
    return dolfinx.fem.functionspace(mesh, ("Lagrange", 1))


def _cells_where(V, pred):
    """Bool per local cell (owned and ghost): all vertices of the cell satisfy ``pred(x)``."""
    x = dof_coordinates(V)
    return np.all(pred(x[V.dofmap.list]), axis=1)


def test_largest_component_picks_the_bigger_block(cube):
    big = _cells_where(cube, lambda x: x[..., 0] <= 0.5 + 1e-12)
    small = _cells_where(cube, lambda x: x[..., 0] >= 5 / 6 - 1e-12)
    got = _largest_component(cube, big | small)
    assert got.dtype == bool and got.shape == big.shape
    assert np.array_equal(got, big)


def test_largest_component_face_connectivity_and_ties(cube):
    """Two equal blocks touching along an edge only are two components (``@uvc``'s
    vtkTetConnectivityFilter links cells by faces); the tie goes to the smallest canonical key,
    the block at the origin."""

    def block(x0, y0):
        return _cells_where(
            cube,
            lambda x: (x[..., 0] >= x0 - 1e-12) & (x[..., 0] <= x0 + 0.5 + 1e-12)
            & (x[..., 1] >= y0 - 1e-12) & (x[..., 1] <= y0 + 0.5 + 1e-12),
        )  # fmt: skip

    a, b = block(0.0, 0.0), block(0.5, 0.5)
    assert not np.any(a & b)
    assert np.array_equal(_largest_component(cube, a | b), a)
    assert np.array_equal(_largest_component(cube, b | a), a)


# --- the split on meshes ----------------------------------------------------------------------


@pytest.mark.parametrize("name", FIXTURES)
def test_nu_side_and_boundary_values(name, request):
    V, ffun, b, septum, s = _split(name, request)
    assert set(np.unique(s.nu.x.array)) <= {-1.0, 1.0}
    assert np.array_equal(s.nu.x.array, s.side.astype(float))
    lap = s.laplace.x.array
    # @uvc: round(lap - 0.01) == 0 is the LV, so LV iff lap < 0.51
    assert np.array_equal(s.side == -1, lap < THRESHOLD)
    assert V.mesh.comm.allreduce(int(np.sum(s.side[: V.dofmap.index_map.size_local] == 1))) > 0
    lv, sept, fw = _dirichlet_dofs(V, ffun, b, septum)
    assert np.all(lap[lv] == 0.0) and np.all(s.side[lv] == -1)
    assert np.all(lap[sept] == 0.5)
    assert np.all(lap[fw] == 1.0) and np.all(s.side[fw] == 1)
    # the three Dirichlet sets are disjoint (the lowest @uvc class wins at a rim vertex)
    assert not (set(lv) & set(sept) or set(lv) & set(fw) or set(sept) & set(fw))
    for dofs in (lv, sept, fw):
        assert V.mesh.comm.allreduce(dofs.size) > 0


@pytest.mark.parametrize("name", FIXTURES)
def test_each_side_is_its_largest_component(name, request):
    V, ffun, b, septum, s = _split(name, request)
    for sub, sign in ((s.lv, -1), (s.rv, 1)):
        on_side = np.all(s.side[V.dofmap.list] == sign, axis=1)
        keys, labels = _cell_components(V, on_side)
        sizes = np.bincount(labels)
        largest = {tuple(k) for k in keys[labels == np.argmax(sizes)]}
        assert _cell_keys(V, sub.cells) == largest
        # the submesh is one face-connected component on its own
        sub_keys, sub_labels = _cell_components(sub.V, np.ones(sub.parent_cells.size, bool))
        assert np.unique(sub_labels).size == 1
        assert sub_keys.shape[0] == sizes.max()


@pytest.mark.parametrize("name", FIXTURES)
def test_interface_faces_the_other_side(name, request):
    V, ffun, b, septum, s = _split(name, request)
    cd = V.dofmap.list
    for sub, iface, other in ((s.lv, s.interface_lv, 1), (s.rv, s.interface_rv, -1)):
        assert V.mesh.comm.allreduce(int(iface.size)) > 0
        # an interface vertex shares a cell with a vertex of the other side
        near_other = np.zeros(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts, bool)
        near_other[cd[np.any(s.side[cd] == other, axis=1)]] = True
        near_other = or_reduce(V, near_other)
        assert np.all(near_other[sub.parent_dofs[iface]])
        # and lies on the side's submesh
        assert np.all(s.side[sub.parent_dofs[iface]] == (-other))


@pytest.mark.parametrize("name", FIXTURES)
def test_fill_takes_own_side_and_nearest_vertex(name, request):
    V, ffun, b, septum, s = _split(name, request)
    out = fill(s, *_canon_values(s))
    canon = canonical_ids(V)
    n = V.dofmap.index_map.size_local
    x = dof_coordinates(V)
    covered = np.zeros(out.size, bool)
    for sub in (s.lv, s.rv):
        covered[sub.parent_dofs] = True
    covered = or_reduce(V, covered)
    assert np.array_equal(out[covered], canon[covered].astype(float))
    # an uncovered vertex takes the value of the nearest covered vertex of its side
    all_canon = gather(V.mesh.comm, canon[:n])
    all_x = gather(V.mesh.comm, x[:n])
    all_cov = gather(V.mesh.comm, covered[:n])
    all_side = gather(V.mesh.comm, s.side[:n])
    for i in np.flatnonzero(~covered):
        cand = np.flatnonzero(all_cov & (all_side == s.side[i]))
        d = np.linalg.norm(all_x[cand] - x[i], axis=1)
        tied = cand[d <= d.min() * (1 + 1e-9)]
        assert out[i] == float(all_canon[tied].min())
    uncovered = V.mesh.comm.allreduce(int(np.sum(~covered[:n])))  # collective on every rank
    if V.mesh.comm.rank == 0:
        print(f"{name}: uncovered vertices", uncovered)


@pytest.mark.mpi
@pytest.mark.parametrize("name", FIXTURES)
def test_same_split_and_fill_on_any_number_of_ranks(name, request):
    *_, par = _split(name, request)
    *_, ser = _split(name + "_serial", request)
    Vp, Vs = par.nu.function_space, ser.nu.function_space
    side_p, side_s = _by_canon(Vp, par.side), _by_canon(Vs, ser.side)
    lap_s = _by_canon(Vs, ser.laplace.x.array)
    near = np.abs(lap_s - THRESHOLD) < 1e-6
    # Krylov solves: only a vertex within 1e-6 of the threshold may change side (none measured)
    assert np.all((side_p == side_s) | near)
    if np.all(side_p == side_s):
        assert np.array_equal(_by_canon(Vp, fill(par, *_canon_values(par))),
                              _by_canon(Vs, fill(ser, *_canon_values(ser))))  # fmt: skip
        for a, c in (("interface_lv", "lv"), ("interface_rv", "rv")):
            got = []
            for res, V in ((par, Vp), (ser, Vs)):
                flags = np.zeros(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts)
                flags[getattr(res, c).parent_dofs[getattr(res, a)]] = 1
                got.append(_by_canon(V, or_reduce(V, flags > 0)))
            assert np.array_equal(*got)


def test_empty_septum_warns_once_and_is_recorded(request, caplog):
    """No RV-septum Dirichlet vertex (an empty septum): the split still works (0 and 1 only),
    with one warning on rank 0 and ``info["septum_empty"]``."""
    import logging

    V, ffun, b, septum = _inputs("biv_fine", request)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="cardiac_coordinates"):
        s = split(V, ffun, b, np.empty(0, dtype=np.int32), None, info)
    assert info["septum_empty"] is True
    msgs = [m for m in caplog.messages if "septum" in m]
    assert len(msgs) == (1 if MPI.COMM_WORLD.rank == 0 else 0), msgs
    assert np.all(np.isfinite(s.laplace.x.array))
    ok: dict = {}
    split(V, ffun, b, septum, None, ok)
    assert "septum_empty" not in ok
