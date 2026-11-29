import dolfinx
import numpy as np
import pytest

from cardiac_coordinates.markers import boundaries_from_markers
from cardiac_coordinates.parallel import gather
from cardiac_coordinates.transmural import transmural
from cardiac_coordinates.transventricular import boundary_dofs, transventricular


def _setup(geo):
    mesh, ffun, markers = geo
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    b = boundaries_from_markers(markers)
    return mesh, ffun, V, b


def _sets(V, ffun, b, s, variant):
    epi = boundary_dofs(V, ffun, [b.epi])
    base = boundary_dofs(V, ffun, [b.base])
    endo = boundary_dofs(V, ffun, [b.lv_endo, b.rv_endo])
    return epi, base, endo, s.septal_dofs


@pytest.mark.parametrize("variant", ["cobiveco", "cobivecox"])
def test_tm_range_and_boundaries(biv_fine, variant):
    mesh, ffun, V, b = _setup(biv_fine)
    s = transventricular(V, ffun, b)
    t = transmural(V, ffun, b, s, variant)
    epi, base, endo, sept = _sets(V, ffun, b, s, variant)
    for f in (t.tm, t.d_epi, t.d_endo, t.laplace, t.ridge_laplace):
        assert np.all(np.isfinite(f.x.array))
    assert t.tm.x.array.min() >= 0.0 and t.tm.x.array.max() <= 1.0
    assert np.all(t.tm.x.array[sept] == 0.0)
    assert np.all(t.tm.x.array[epi] == 0.0)
    if variant == "cobivecox":
        assert np.all(t.tm.x.array[base] == 0.0)
    # rim vertices shared with BASE/EPI are epicardial (Cobiveco's surface classes)
    endo_off = np.setdiff1d(endo, np.concatenate([sept, epi, base]))
    assert endo_off.size > 0
    assert np.all(t.tm.x.array[endo_off] == 1.0)
    assert mesh.comm.allreduce(int(np.sum((t.tm.x.array > 0.1) & (t.tm.x.array < 0.9)))) > 0


@pytest.mark.parametrize("variant", ["cobiveco", "cobivecox"])
def test_ridge_boundaries(biv_fine, variant):
    mesh, ffun, V, b = _setup(biv_fine)
    s = transventricular(V, ffun, b)
    t = transmural(V, ffun, b, s, variant)
    epi, base, endo, sept = _sets(V, ffun, b, s, variant)
    r = t.ridge_laplace.x.array
    assert np.all(r[sept] == 1.0)
    zero = np.setdiff1d(np.union1d(epi, base) if variant == "cobivecox" else epi, sept)
    assert np.all(r[zero] == 0.0)
    assert r.min() >= -1e-3 and r.max() <= 1 + 1e-3


@pytest.mark.mpi
def test_tm_mpi(biv_fine, biv_fine_serial):
    def run(geo):
        mesh, ffun, V, b = _setup(geo)
        s = transventricular(V, ffun, b)
        t = transmural(V, ffun, b, s, "cobivecox")
        n = V.dofmap.index_map.size_local
        x = V.tabulate_dof_coordinates()[:n]
        return gather(mesh.comm, x), gather(mesh.comm, t.tm.x.array[:n])

    x, tm = run(biv_fine)
    x1, tm1 = run(biv_fine_serial)
    assert x.shape == x1.shape
    o, o1 = np.lexsort(np.round(x, 8).T), np.lexsort(np.round(x1, 8).T)
    assert np.allclose(x[o], x1[o1], atol=1e-8)
    assert np.allclose(tm[o], tm1[o1], atol=1e-6)
