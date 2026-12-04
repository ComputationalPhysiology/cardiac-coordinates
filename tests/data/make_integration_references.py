"""Reference data for the integration of fenicsx-ldrb and cardiac-geometriesx into
cardiac-coordinates: what the released packages compute on three fixed meshes, stored in
``tests/data/integration/<name>.npz`` (read by ``tests/integration_reference.py``).

gmsh meshes vary from run to run and the old code is going away, so the moved code is tested
against these files. Run once, serially, with the released packages (fenicsx-ldrb 0.5.0 and
cardiac-geometriesx 0.23.x) and without a cardiac-coordinates worktree that has them moved::

    python tests/data/make_integration_references.py --scratch /tmp/claude-0/int-refs

ukb-atlas must be installed (the UKB mean shape, 10 mm). Each file holds the mesh in the order of
the original input (points by original vertex index, cells by original cell index, so that
``mesh.geometry.input_global_indices`` and ``mesh.topology.original_cell_index`` of a mesh built
from it on any number of ranks index the arrays), the facet tags as sorted vertex triples of
original vertex indices, and ``expected__<name>`` arrays: cell data by original cell index, P1
data by original vertex index. ``meta`` is a JSON string.
"""

import argparse
import inspect
import json
import math
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "integration"


def vertex_data(f):
    """P1 function -> array by original input vertex index."""
    mesh = f.function_space.mesh
    assert f.function_space.element.space_dimension == 4 and f.function_space.value_shape == ()
    gdm = mesh.geometry.dofmaps[0]
    inp = mesh.geometry.input_global_indices
    out = np.full(mesh.geometry.x.shape[0], np.nan)
    for c in range(gdm.shape[0]):
        out[inp[gdm[c]]] = f.x.array[f.function_space.dofmap.cell_dofs(c)]
    assert not np.isnan(out).any()
    return out


def cell_data(values, mesh, cells=None):
    """Cell values (by local cell, or at ``cells``) -> array by original cell index."""
    n = mesh.topology.index_map(mesh.topology.dim).size_local
    out = np.zeros(n, dtype=values.dtype)
    cells = np.arange(n) if cells is None else cells
    out[mesh.topology.original_cell_index[cells]] = values
    return out


def dg0_data(f):
    mesh = f.function_space.mesh
    n = mesh.topology.index_map(mesh.topology.dim).size_local
    vals = np.array([f.x.array[f.function_space.dofmap.cell_dofs(c)[0]] for c in range(n)])
    return cell_data(vals, mesh)


def tags_data(tags):
    mesh = tags.topology
    n = mesh.index_map(mesh.dim).size_local
    out = np.zeros(n, dtype=np.int32)
    out[mesh.original_cell_index[tags.indices]] = tags.values
    return out


def mesh_arrays(mesh, ffun):
    assert mesh.comm.size == 1
    inp = mesh.geometry.input_global_indices
    x = np.zeros_like(mesh.geometry.x)
    x[inp] = mesh.geometry.x
    cells = np.zeros(mesh.geometry.dofmaps[0].shape, dtype=np.int64)
    cells[mesh.topology.original_cell_index] = inp[mesh.geometry.dofmaps[0]]
    fdim = mesh.topology.dim - 1
    geo = dolfinx.mesh.entities_to_geometry(mesh, fdim, ffun.indices)
    facets = np.sort(inp[geo], axis=1).astype(np.int64)
    order = np.lexsort(facets.T[::-1])
    return dict(
        points=x,
        cells=cells,
        facets=facets[order],
        facet_values=ffun.values[order].astype(np.int32),
    )


def signatures():
    import cardiac_geometries.aha as cg_aha
    import ldrb.aha
    import ldrb.doste
    import ldrb.ldrb
    import ldrb.utils
    from cardiac_geometries.fibers import utils as fibers_utils

    funcs = {
        "ldrb.ldrb.scalar_laplacians": ldrb.ldrb.scalar_laplacians,
        "ldrb.ldrb.apex_to_base": ldrb.ldrb.apex_to_base,
        "ldrb.doste.scalar_laplacians": ldrb.doste.scalar_laplacians,
        "ldrb.doste.find_apex": ldrb.doste.find_apex,
        "ldrb.utils.laplace_space": ldrb.utils.laplace_space,
        "ldrb.utils.closest_dofs": ldrb.utils.closest_dofs,
        "ldrb.aha.gernerate_aha_biv": ldrb.aha.gernerate_aha_biv,
        "cardiac_geometries.fibers.utils.laplace": fibers_utils.laplace,
    }
    for name, f in inspect.getmembers(cg_aha, inspect.isfunction):
        if f.__module__ == cg_aha.__name__ and not name.startswith("_"):
            funcs[f"cardiac_geometries.aha.{name}"] = f
    return {k: str(inspect.signature(f)) for k, f in sorted(funcs.items())}


def versions():
    from importlib.metadata import version

    return {p: version(p) for p in ("fenicsx-ldrb", "cardiac-geometriesx", "ukb-atlas")} | {
        "dolfinx": dolfinx.__version__
    }


def clean(obj):
    """JSON-able copy (tuples and numpy scalars become lists and numbers)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save(name, mesh, ffun, expected, params, landmarks=None, markers=None):
    meta = dict(
        params=clean(params | {"versions": versions()}),
        markers=clean(markers),
        landmarks=landmarks,
        signatures=signatures(),
    )
    arrays = mesh_arrays(mesh, ffun) | {f"expected__{k}": v for k, v in expected.items()}
    np.savez_compressed(OUT / f"{name}.npz", meta=np.array(json.dumps(meta)), **arrays)
    print(name, {k: v.shape for k, v in arrays.items()})


def ukb_biv(name, scratch, clipped):
    import cardiac_geometries as cg
    import ldrb
    import ldrb.aha
    import ldrb.doste
    import ldrb.ldrb
    from cardiac_geometries import aha as cg_aha

    outdir = scratch / name
    geo = cg.mesh.ukb(
        outdir,
        mode=-1,
        std=1.5,
        case="ED",
        char_length_max=10,
        char_length_min=10,
        create_fibers=False,
        clipped=clipped,
    )
    mesh, ffun = geo.mesh, geo.ffun
    markers = {k: v for k, v in geo.markers.items() if v[1] == 2}
    expected = {}
    params = {}
    landmarks = None
    ldrb_markers = ldrb.ldrb.transform_markers(geo.markers)
    params["ldrb_markers"] = ldrb_markers

    if not clipped:
        landmarks = json.loads((outdir / "landmarks_ED.json").read_text())
        tags, _ = cg_aha.biv_aha(mesh, ffun, geo.markers, landmarks)
        expected["biv_aha"] = tags_data(tags)
        for key, frac in (("half", 0.5), ("third", 1 / 3)):
            tags, _ = cg_aha.biv_regions(
                mesh, ffun, geo.markers, landmarks, rv_septum_fraction=frac
            )
            expected[f"biv_regions_{key}"] = tags_data(tags)
            params[f"biv_regions_{key}_rv_septum_fraction"] = frac
        expected["transventricular"] = vertex_data(cg_aha.transventricular(mesh, ffun, geo.markers))

        for key, f in ldrb.ldrb.scalar_laplacians(mesh, ldrb_markers, ffun).items():
            expected[f"ldrb_{key}"] = vertex_data(f)
        expected["ldrb_apex_to_base"] = vertex_data(
            ldrb.ldrb.apex_to_base(mesh, ldrb_markers["base"], ffun)
        )

        doste = cg.mesh.doste_markers(geo.markers)
        params["doste_markers"] = doste
        apex_lv = ldrb.doste.find_apex(mesh, ffun, doste["lv"], doste["mv"])
        apex_rv = ldrb.doste.find_apex(mesh, ffun, doste["rv"], doste["tv"])
        expected["doste_apex_lv"] = np.asarray(apex_lv)
        expected["doste_apex_rv"] = np.asarray(apex_rv)
        sols = ldrb.doste.scalar_laplacians(mesh, ffun, doste, apex_lv, apex_rv)
        for key, f in sols.items():
            expected[f"doste_{key}"] = vertex_data(f)
    else:
        calls = {
            "test_aha_args": dict(base_max=0.748, mid_base=0.71, apex_mid=0.65),
            "defaults": {},
        }
        for key, kw in calls.items():
            f = ldrb.aha.gernerate_aha_biv(
                mesh=mesh, ffun=ffun, markers=ldrb_markers, function_space="DG_0", **kw
            )
            expected[f"ldrb_aha_{key}"] = dg0_data(f)
            params[f"ldrb_aha_{key}_kwargs"] = kw
    save(name, mesh, ffun, expected, params, landmarks, markers)


def lv_ellipsoid(name, scratch):
    import cardiac_geometries as cg
    from cardiac_geometries.fibers import utils as fibers_utils

    geo = cg.mesh.lv_ellipsoid(scratch / name, aha=True, create_fibers=False)
    mesh, ffun = geo.mesh, geo.ffun
    # the arguments cardiac-geometriesx passes to lv_aha (the defaults of lv_ellipsoid)
    params = dict(
        lv_aha_kwargs=dict(
            r_long_endo=17.0,
            r_short_endo=7.0,
            mu_base=-math.acos(5 / 17),
            dmu_factor=1 / 4,
        )
    )
    expected = {"lv_aha": tags_data(geo.cfun)}
    markers = {k: v for k, v in geo.markers.items() if v[1] == 2}
    cell_markers = {k: v for k, v in geo.markers.items() if v[1] == 3}
    params["aha_markers"] = cell_markers
    f = fibers_utils.laplace(mesh, ffun, markers["ENDO"][0], markers["EPI"][0], "P_1")
    expected["laplace_endo_epi"] = vertex_data(f)
    save(name, mesh, ffun, expected, params, None, markers)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scratch", type=Path, required=True)
    args = p.parse_args()
    assert MPI.COMM_WORLD.size == 1, "run serially"
    OUT.mkdir(exist_ok=True)
    ukb_biv("ukb_biv_10", args.scratch, clipped=False)
    ukb_biv("ukb_biv_clipped_10", args.scratch, clipped=True)
    lv_ellipsoid("lv_ellipsoid", args.scratch)


if __name__ == "__main__":
    main()
