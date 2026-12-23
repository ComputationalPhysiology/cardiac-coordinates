"""Cobiveco, CobivecoX and UVC on hexahedral meshes (cardiac-geometriesx ``cell_type=
"hexahedron"``): the solves in Q1, the geometric steps on the 24-tet virtual split
(`cardiac_coordinates.virtual`) or on quads split into two triangles."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl

from cardiac_coordinates import cells, solvers
from cardiac_coordinates.parallel import gather


def _unit_cube(cell_type):
    return dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, cell_type)


def test_check_supported_accepts():
    for ct in (dolfinx.mesh.CellType.tetrahedron, dolfinx.mesh.CellType.hexahedron):
        cells.check_supported(_unit_cube(ct))
    assert cells.is_hex(_unit_cube(dolfinx.mesh.CellType.hexahedron))
    assert not cells.is_hex(_unit_cube(dolfinx.mesh.CellType.tetrahedron))


def test_check_supported_rejects_prism():
    with pytest.raises(ValueError, match="prism"):
        cells.check_supported(_unit_cube(dolfinx.mesh.CellType.prism))


def test_trajectory_forms_hex(hex_biv):
    mesh, _, _ = hex_biv
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    T = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (3,))))
    T.x.array[0::3] = 1.0
    a, L = solvers._trajectory_forms(V, T)
    w = next(c for c in a.coefficients() if c.ufl_function_space().ufl_element().degree == 0)
    W = w.function_space
    vol = dolfinx.fem.assemble_vector(dolfinx.fem.form(ufl.TestFunction(W) * ufl.dx)).array
    n = W.dofmap.index_map.size_local
    assert np.allclose(w.x.array[:n] * vol[:n], 1.0, rtol=1e-12)
    total = mesh.comm.allreduce(float(vol[:n].sum()), op=MPI.SUM)
    exact = mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(domain=mesh))), op=MPI.SUM
    )
    assert np.isclose(total, exact, rtol=1e-12)


def test_compute_rejects_prism():
    import cardiac_coordinates
    from cardiac_coordinates import uvc

    mesh = _unit_cube(dolfinx.mesh.CellType.prism)
    ffun = dolfinx.mesh.meshtags(mesh, 2, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))
    for fn in (cardiac_coordinates.compute, uvc.compute):
        with pytest.raises(ValueError, match="prism"):
            fn(mesh, ffun, {"LV_ENDO": [1], "RV_ENDO": [2], "EPI": [3], "BASE": [4]})


# --- quad facets as triangles (Rule 2) ------------------------------------------------------------


def test_triangulate_diagonal():
    from cardiac_coordinates.surfaces import triangulate

    # a quad in tensor order (a, b, c, d) = dofs (0, 1, 2, 3); cyclic a, b, d, c
    x = np.array([[1.0, 0, 0], [0.0, 0, 0], [1.0, 1, 0], [0.0, 1, 0]])  # smallest at b (dof 1)
    tri = triangulate(np.array([[0, 1, 2, 3]]), x)
    assert sorted(map(sorted, tri.tolist())) == [[0, 1, 2], [1, 2, 3]]  # diagonal b-c
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [1.0, 1, 0]])  # smallest at a
    tri = triangulate(np.array([[0, 1, 2, 3]]), x)
    assert sorted(map(sorted, tri.tolist())) == [[0, 1, 3], [0, 2, 3]]  # diagonal a-d
    tets = np.array([[4, 5, 6]])
    assert np.array_equal(triangulate(tets, np.zeros((7, 3))), tets)


def _epi(markers):
    return int(markers["EPI"][0])


def test_hex_boundary_surface_area(hex_biv):
    from cardiac_coordinates.axes import triangle_areas
    from cardiac_coordinates.surfaces import boundary_surface

    mesh, ffun, markers = hex_biv
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    surf = boundary_surface(V, ffun, [_epi(markers)])
    n_owned = mesh.topology.index_map(2).size_local
    quads = ffun.find(_epi(markers))
    nq = mesh.comm.allreduce(int((quads < n_owned).sum()), op=MPI.SUM)
    assert surf.triangles.shape == (2 * nq, 3)
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=ffun)
    exact = mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ds(_epi(markers)))), op=MPI.SUM
    )
    assert np.isclose(triangle_areas(surf.points, surf.triangles).sum(), exact, rtol=1e-3)


@pytest.mark.mpi
def test_hex_surface_partition_independent(hex_biv, hex_biv_serial):
    from cardiac_coordinates.surfaces import boundary_surface

    def canonical(mesh, ffun, markers):
        V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
        s = boundary_surface(V, ffun, [_epi(markers)])
        # triangles by their exact corner coordinates (partition-independent), sorted
        t = s.points[s.triangles]
        t = np.sort(t.view([("", t.dtype)] * 3).reshape(t.shape[:2]), axis=1)
        return np.sort(t.reshape(len(t), -1), axis=0)

    assert np.array_equal(canonical(*hex_biv), canonical(*hex_biv_serial))


# --- end to end -----------------------------------------------------------------------------------

LAMBDA = "ignore:Optimization of lambda failed"
_cache: dict = {}


def _coords(name, request, **kwargs):
    """Cobiveco/CobivecoX (``cc``) or UVC (``uvc``) on a hex fixture, cached per number of ranks."""
    import warnings

    import cardiac_coordinates
    from cardiac_coordinates import uvc

    method, fixture = name.split(":")
    key = (name, MPI.COMM_WORLD.size, repr(sorted(kwargs.items())))
    if key not in _cache:
        mesh, ffun, markers = request.getfixturevalue(fixture)
        fn = cardiac_coordinates.compute if method == "cc" else uvc.compute
        if fixture.startswith("hex_lv"):
            kwargs = {"names": {"lv_endo": "ENDO"}, **kwargs}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Optimization of lambda failed")
            _cache[key] = fn(mesh, ffun, markers, **kwargs)
    return _cache[key]


def _gathered(c):
    """Exact vertex coordinates and every field and Laplace solution over the owned vertices,
    gathered and sorted by coordinates."""
    from cardiac_coordinates.parallel import dof_coordinates

    funcs = {**c.fields(), **{f"laplace/{k}": f for k, f in c.laplace.items()}}
    V = next(iter(funcs.values())).function_space
    n = V.dofmap.index_map.size_local
    x = gather(V.mesh.comm, dof_coordinates(V)[:n])
    o = np.lexsort(x.T)
    return x[o], {k: gather(V.mesh.comm, f.x.array[:n])[o] for k, f in funcs.items()}


RANGES = {
    "tm": (0, 1),
    "ab": (0, 1),
    "rt": (0, 1),
    "tv": (0, 1),
    "z": (0, 1),
    "rho": (0, 1),
    "phi": (-np.pi, np.pi),
    "nu": (-1, 1),
}


def _check_ranges(c):
    _, v = _gathered(c)
    for k, a in v.items():
        assert np.all(np.isfinite(a)), k
        if k in RANGES:
            lo, hi = RANGES[k]
            if getattr(c, "variant", None) == "cobivecox" and k in ("ab", "rt"):
                hi = 1.5  # the valve bridges (docs/method.md)
            assert a.min() >= lo - 1e-9 and a.max() <= hi + 1e-9, (k, a.min(), a.max())


@pytest.mark.parametrize(
    "name", ["cc:hex_biv", "uvc:hex_biv", "uvc:hex_lv", "cc:hex_ukb"], ids=lambda s: s
)
def test_methods_on_hex(name, request):
    c = _coords(name, request)
    assert c.mesh.topology.cell_name() == "hexahedron"
    if name.startswith("cc:"):
        assert c.variant == ("cobivecox" if name.endswith("ukb") else "cobiveco")
    _check_ranges(c)


def test_uvc_septum_normals_hex(request):
    """The paper's region growing on the quads of the RV endocardium. On this mesh (larger facets
    than the tet mesh of the same char_length) the default t_sept 0.005 stops at 0.7% and falls
    back; t_sept 0.01 grows 37.6% (tets at 0.005: 37.1%)."""
    c = _coords("uvc:hex_biv", request, septum_method="normals", t_sept=0.01)
    assert c.info["septum_method"] == "normals"
    assert 0.3 < c.info["septum_area_fraction"] < 0.45
    _check_ranges(c)
    assert c.mesh.comm.allreduce(len(c.septum_facets), op=MPI.SUM) > 0


#: direct solves (MUMPS LU) for every solve
DIRECT = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


def _partition_differences(name, request, **kwargs):
    par = _coords(name, request, **kwargs)
    ser = _coords(name + "_serial", request, **kwargs)
    x, a = _gathered(par)
    xs, b = _gathered(ser)
    assert np.array_equal(x, xs)
    assert set(a) == set(b)
    out = {}
    for k in a:
        d = np.abs(a[k] - b[k])
        if k in ("rt",):
            d = np.minimum(d % 1.0, 1.0 - d % 1.0)
        out[k] = float(d.max())
    return par, ser, out


@pytest.mark.mpi
@pytest.mark.parametrize(
    "name",
    [
        "cc:hex_biv",
        "uvc:hex_biv",
        "uvc:hex_lv",
        pytest.param("cc:hex_ukb", marks=pytest.mark.slow),
    ],
    ids=lambda s: s,
)
def test_hex_partition_independent(name, request):
    # hex UKB with direct solves: there the default iterative solves' noise is amplified (see
    # test_cobivecox_hex_ukb_partition_default_solvers); the method itself is exact
    kwargs = {"petsc_options": DIRECT} if name == "cc:hex_ukb" else {}
    par, ser, diff = _partition_differences(name, request, **kwargs)
    for k, d in diff.items():
        assert d < 1e-6, (k, d)
    if name.startswith("uvc:"):
        assert par.info.get("septum_method") == ser.info.get("septum_method")
        assert np.array_equal(par.apex, ser.apex)


@pytest.mark.mpi
@pytest.mark.slow
def test_cobivecox_hex_ukb_partition_default_solvers(request):
    """With the default iterative solves (rtol 1e-10) the Laplace solutions agree to 3e-9 between
    partitions on hex UKB, but near the base, where the cut faces step around hexahedra, the
    tangent field turns with that noise: rt differs by up to 6e-6 and ab by up to a few 1e-3
    (docs/hexahedral.md). Every Laplace solution and tm stay at solver round-off."""
    _, _, diff = _partition_differences("cc:hex_ukb", request)
    for k, d in diff.items():
        if k.startswith("laplace/") or k in ("tv", "tm", "bridge"):
            assert d < 1e-7, (k, d)
    assert diff["rt"] < 1e-4 and diff["ab"] < 1e-2, diff


@pytest.mark.slow
def test_cobivecox_hex_ukb_base_rt(request):
    """rt along the base of the hexahedral UKB ventricles is not stuck at the anterior ridge
    value 2/3. The septal curve closes over the base there (no BASE); cut at the point nearest
    the long axis, the whole base crossing was anterior, and 43% of the base-band vertices had
    rt = 2/3 exactly (tets: 11%)."""
    c = _coords("cc:hex_ukb_serial", request)
    _, v = _gathered(c)
    band = (v["bridge"] == 0) & (v["laplace/ab_ventricles"] > 0.99)
    frac = float(np.isclose(v["rt"][band], 2.0 / 3.0, atol=1e-12).mean())
    assert frac < 0.1, frac


@pytest.mark.slow
@pytest.mark.filterwarnings(LAMBDA)
def test_cobivecox_hex_order2(hex_ukb_order2):
    import cardiac_coordinates

    mesh, ffun, markers = hex_ukb_order2
    assert mesh.geometry.cmap.degree == 2
    c = cardiac_coordinates.compute(mesh, ffun, markers)
    assert c.variant == "cobivecox"
    _check_ranges(c)


@pytest.mark.slow
def test_uvc_lv_hex_order2(hex_lv_order2):
    from cardiac_coordinates import uvc

    mesh, ffun, markers = hex_lv_order2
    assert mesh.geometry.cmap.degree == 2
    c = uvc.compute(mesh, ffun, markers, names={"lv_endo": "ENDO"})
    _check_ranges(c)


@pytest.mark.mpi
@pytest.mark.filterwarnings(LAMBDA)
def test_cli_hex(hex_biv, tmp_path):
    import io4dolfinx

    from cardiac_coordinates import load
    from cardiac_coordinates.cli import main

    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path if comm.rank == 0 else None, root=0)
    mesh, ffun, markers = hex_biv
    path = folder / "heart.vtkhdf"
    io4dolfinx.write_mesh(path, mesh, mode=io4dolfinx.FileMode.write, backend="vtkhdf")
    io4dolfinx.write_meshtags(path, mesh, ffun, meshtag_name="facet_tags", backend="vtkhdf")
    mfile = folder / "m.json"
    if comm.rank == 0:
        import json

        mfile.write_text(json.dumps({k: list(v) for k, v in markers.items()}))
    comm.barrier()
    out = folder / "out.vtkhdf"
    assert main([str(path), "-o", str(out), "--markers", str(mfile)]) == 0
    got = load(out, comm)
    assert got.variant == "cobiveco"
    assert got.mesh.topology.cell_name() == "hexahedron"


# --- same-domain agreement with the 24-tet split -----------------------------------------------

#: (median, 95th percentile) bounds of the node-by-node difference between the coordinates on the
#: hexahedral mesh and on the same mesh split into tetrahedra (`agreement`): 1.5 times the values
#: measured on 2026-12-23 (docs/hexahedral_agreement.py), rounded up to 2 digits; a measured 0
#: (the nodes on Dirichlet surfaces are the majority) gets 1e-6. UVC on these coarse meshes
#: differs in discrete choices (the apex vertex, the side of single nodes, the free base rim) that
#: converge with refinement (docs/hexahedral.md).
AGREEMENT_BOUNDS = {
    "cobiveco-biv": {
        "tv": (1e-6, 1e-6),
        "tm": (1e-6, 0.035),
        "ab": (0.011, 0.056),
        "rt": (0.0032, 0.038),
    },
    "uvc-biv": {"z": (0.069, 0.13), "rho": (1e-6, 0.24), "phi": (0.081, 0.33)},
    "uvc-lv": {"z": (0.00017, 0.0075), "rho": (1e-6, 0.34), "phi": (0.0014, 0.0063)},
    "cobivecox-ukb": {
        "tv": (1e-6, 1e-6),
        "tm": (0.00032, 0.084),
        "ab": (0.038, 0.17),
        "rt": (0.0056, 0.11),
    },
}
_AGREEMENT_CASES = {
    "cobiveco-biv": ("cobiveco", "hex_biv_serial", {}),
    "uvc-biv": ("uvc", "hex_biv_serial", {}),
    "uvc-lv": ("uvc", "hex_lv_serial", {"names": {"lv_endo": "ENDO"}}),
    "cobivecox-ukb": ("cobivecox", "hex_ukb_serial", {}),
}


@pytest.mark.parametrize(
    "case",
    [
        "cobiveco-biv",
        "uvc-biv",
        "uvc-lv",
        pytest.param("cobivecox-ukb", marks=pytest.mark.slow),
    ],
)
def test_agreement(case, request):
    if MPI.COMM_WORLD.rank != 0:
        return  # serial on rank 0 (the split is serial)
    from agreement import agreement

    method, fixture, kwargs = _AGREEMENT_CASES[case]
    mesh, ffun, markers = request.getfixturevalue(fixture)
    markers = {k: [int(v[0])] for k, v in markers.items()}
    got = agreement(method, mesh, ffun, markers, **kwargs)
    for name, (median_bound, p95_bound) in AGREEMENT_BOUNDS[case].items():
        median, p95 = got[name]
        assert median <= median_bound, (name, median)
        assert p95 <= p95_bound, (name, p95)
