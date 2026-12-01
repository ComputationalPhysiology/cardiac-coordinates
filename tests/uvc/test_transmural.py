from mpi4py import MPI

import numpy as np
import pytest

from cardiac_coordinates.parallel import canonical_ids, gather, or_reduce
from cardiac_coordinates.uvc.split import (
    _dirichlet_dofs,
    _facet_mask,
    _owned_facets,
)
from cardiac_coordinates.uvc.transmural import rho

from .test_split import FIXTURES, _by_canon, _split

# Krylov differences between rank counts: measured max |d rho| 1 vs 2 ranks 5e-10 (biv_flat) and
# 6.9e-10 (geo1)
RHO_TOL = 1e-7

_rho_cache: dict = {}


def _rho(name, request):
    key = (name, MPI.COMM_WORLD.size)
    V, ffun, b, septum, s = _split(name, request)
    if key not in _rho_cache:
        _rho_cache[key] = rho(s, ffun, b, septum)
    return V, ffun, b, septum, s, _rho_cache[key]


def _covered(V, sub):
    flags = np.zeros(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts, bool)
    flags[sub.parent_dofs] = True
    return or_reduce(V, flags)


@pytest.mark.parametrize("name", FIXTURES)
def test_rho_boundary_values_and_range(name, request):
    V, ffun, b, septum, s, r = _rho(name, request)
    assert r.function_space is V
    x = r.x.array
    assert x.min() >= -1e-10 and x.max() <= 1 + 1e-10
    mesh = V.mesh
    base_tags = ([b.base] if b.base is not None else []) + list(b.valves.values())
    base = _facet_mask(V, _owned_facets(mesh, ffun, base_tags))
    epi = _facet_mask(V, _owned_facets(mesh, ffun, [b.epi]))
    sept = _facet_mask(V, np.asarray(septum, dtype=np.int32))
    iface = np.zeros(x.size, bool)
    iface[s.lv.parent_dofs[s.interface_lv]] = True
    iface = or_reduce(V, iface)
    lv_d, _, fw_d = _dirichlet_dofs(V, ffun, b, septum)
    lv_end = np.zeros(x.size, bool)
    lv_end[lv_d] = True
    fw = np.zeros(x.size, bool)
    fw[fw_d] = True
    cov_lv, cov_rv = _covered(V, s.lv), _covered(V, s.rv)
    lv_side, rv_side = (s.side == -1), (s.side == 1)
    # LV: 0 on the endocardium; 1 on epi, septum and interface (not base, not endo)
    zero_lv = lv_end & cov_lv
    one_lv = (epi | sept | iface) & lv_side & cov_lv & ~base & ~lv_end
    # RV: 0 on the free wall; 1 on the epicardium (not base)
    # epi wins over the free wall at a rim vertex (lower class)
    one_rv = epi & ~base & rv_side & cov_rv
    zero_rv = fw & rv_side & cov_rv & ~epi
    for name_, m, v in (("lv0", zero_lv, 0.0), ("lv1", one_lv, 1.0),
                        ("rv0", zero_rv, 0.0), ("rv1", one_rv, 1.0)):  # fmt: skip
        assert mesh.comm.allreduce(int(m[: V.dofmap.index_map.size_local].sum())) > 0, name_
        assert np.all(np.abs(x[m] - v) < 1e-10), (name_, np.abs(x[m] - v).max())


@pytest.mark.mpi
@pytest.mark.parametrize("name", ["biv_flat", "geo1"])
def test_rho_same_on_any_number_of_ranks(name, request):
    *_, par = _rho(name, request)
    *_, ser = _rho(name + "_serial", request)
    d = np.abs(
        _by_canon(par.function_space, par.x.array) - _by_canon(ser.function_space, ser.x.array)
    )
    assert d.max() < RHO_TOL, d.max()


@pytest.mark.mpi
@pytest.mark.parametrize("name", ["biv_flat"])
def test_interface_is_every_interior_face_of_exactly_one_cell(name, request):
    """Independent count: faces keyed by their sorted global vertex ids, gathered over the ranks."""
    V, ffun, b, septum, s = _split(name, request)
    mesh = V.mesh
    canon = canonical_ids(V)
    n_owned = mesh.topology.index_map(mesh.topology.dim).size_local
    tri = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])

    def faces(cells_dofs):
        k = np.sort(canon[cells_dofs], axis=1)
        return k[:, tri].reshape(-1, 3)

    def uniq(a):
        return np.unique(gather(mesh.comm, a).reshape(-1, 3), axis=0, return_counts=True)

    whole, wc = uniq(faces(V.dofmap.list[:n_owned]))
    interior = {tuple(f) for f, c in zip(whole, wc) if c == 2}
    for sub, iface in ((s.lv, s.interface_lv), (s.rv, s.interface_rv)):
        sn = sub.mesh.topology.index_map(sub.mesh.topology.dim).size_local
        pc = canon[sub.parent_dofs]
        k = np.sort(pc[sub.V.dofmap.list[:sn]], axis=1)[:, tri].reshape(-1, 3)
        fs, fc = np.unique(gather(mesh.comm, k).reshape(-1, 3), axis=0, return_counts=True)
        expect_faces = [tuple(f) for f, c in zip(fs, fc) if c == 1 and tuple(f) in interior]
        assert expect_faces
        expect = {int(i) for f in expect_faces for i in f}
        sdofs = sub.V.dofmap.index_map.size_local
        own = iface[iface < sdofs]
        got = {int(i) for i in gather(mesh.comm, pc[own])}
        assert got == expect
