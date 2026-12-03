# # UVC on the UK Biobank mean shape
#
# This demo computes the Universal Ventricular Coordinates (UVC) of Bayer et al. (2018) on the UK
# Biobank mean shape with its four valves, cuts off the two valve bridges, and saves the result to a
# file that `cardiac_coordinates.load` reads again. The method and its options are described in
# [UVC](/docs/uvc.md).
#
# UVC has four coordinates: `z` from the apex (0) to the base (1), `rho` from the endocardium (0)
# to the epicardium (1), `phi` around the ventricle (0 at the septum, ±π at the LV free wall) and
# `nu`, the ventricle (−1 LV, +1 RV).

from pathlib import Path

from mpi4py import MPI

import cardiac_geometries
import dolfinx
import numpy as np
import pyvista

import cardiac_coordinates
from cardiac_coordinates import uvc

comm = MPI.COMM_WORLD
outdir = Path("uvc_ukb")

# The mean shape at end diastole, meshed at `char_length` 3 mm (about 10 000 vertices). UVC
# needs 3.5 mm or finer on this shape: on coarser meshes the septum has no interior vertex in its
# apical half, and the rotational step raises (see
# [UVC](/docs/uvc.md#ukb-mean-shape-char_length-at-most-35-mm)).
#
# ```{note}
# gmsh does not mesh the atlas identically on every run. On some meshes the start search of the
# valve bridge cut, ported from the CobivecoX authors' code with its tolerances, finds no vertex
# close enough to a start point at the mitral valve. The cut then uses a documented fallback for
# that path, logs a warning and records it in `info["bridges"]["lv"]["start_fallbacks"]`. Should
# a cut still fail, `uvc.compute` does not raise: it warns, records the reason in
# `info["bridge_fallback"]` and keeps that bridge's valves in the base.
# ```

geo = cardiac_geometries.mesh.ukb(
    outdir,
    mode=-1,
    case="ED",
    char_length_max=3.0,
    char_length_min=3.0,
    create_fibers=False,
    comm=comm,
)
coords = uvc.compute(geo.mesh, geo.ffun, geo.markers)
print("bridges built:", sorted(coords.info.get("bridges", {})))

# The markers are those of the Cobiveco demos (`LV_ENDO`, `RV_ENDO`, `EPI` and the four valves; no
# `BASE`). The RV septum has no marker here, so it is found from the Cobiveco ridge Laplace
# solution (`septum_method="laplace"`, the default) and returned as `septum_facets`. The apex is
# Cobiveco's. `info` records the choices made and any fallback taken.

print(geo.markers)
print(coords.method, sorted(coords.fields()))
print("apex:", np.round(coords.apex, 1), coords.info["apex_method"])
print("junction split:", coords.info["junction_split"])
print(
    "bridges:", {k: (v["vertices"], v["ring"]) for k, v in coords.info.get("bridges", {}).items()}
)

# The bridges are the wall between the mitral and the aortic valve (LV, `bridge` = 1) and between
# the tricuspid and the pulmonary valve (RV, `bridge` = 2). Each has its own `z` from 1 at the
# ring on the free wall to 1.25 at the ring on the septum, and `phi` from −π at the inflow valve to
# +π at the outflow valve, so `z > 1` only in the bridges.

bridge = np.rint(coords.bridge.x.array).astype(int)
for label, name in enumerate(("ventricles", "LV bridge", "RV bridge")):
    on = bridge == label
    print(
        f"{name:10s} {on.sum():5d} vertices, z in [{coords.z.x.array[on].min():.2f}, "
        f"{coords.z.x.array[on].max():.2f}], phi in [{coords.phi.x.array[on].min():.2f}, "
        f"{coords.phi.x.array[on].max():.2f}]"
    )

# ## Plots


def plot(f: dolfinx.fem.Function, title: str, cmap="viridis", clim=None) -> None:
    grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(f.function_space))
    grid.point_data[title] = f.x.array
    plotter = pyvista.Plotter(window_size=[800, 600])
    plotter.add_mesh(grid, scalars=title, cmap=cmap, clim=clim)
    plotter.add_title(title)
    if not pyvista.OFF_SCREEN:
        plotter.show()
    else:
        plotter.screenshot(outdir / f"{title}.png")


plot(coords.z, "z", clim=(0, 1.25))
plot(coords.rho, "rho", clim=(0, 1))
plot(coords.phi, "phi", cmap="twilight", clim=(-np.pi, np.pi))
plot(coords.nu, "nu", cmap="coolwarm")
plot(coords.bridge, "bridge")

# ## Options
#
# `bridges=()` keeps every valve facet in the base, as Cobiveco's `@uvc` does (the reference
# comparison in [UVC](/docs/uvc.md#reference-comparison) runs so); `apex`, `septum_method`,
# `septum_seed` and `z_fronts` are the other options. Without bridges `z` is at most 1 and the
# valves are the base.
#
# ```{note}
# Without bridges the rotational step can raise a `ValueError` on some 3 mm meshes, as it does
# on coarser ones (see [UVC](/docs/uvc.md#ukb-mean-shape-char_length-at-most-35-mm)); the demo
# then prints the error instead of stopping.
# ```

try:
    plain = uvc.compute(geo.mesh, geo.ffun, geo.markers, bridges=())
except ValueError as e:
    print(f"bridges=() failed on this mesh: {e}")
else:
    print(plain.bridge, plain.info["base_from_valves"], float(plain.z.x.array.max()))

# ## Save and load
#
# `save` writes the coordinates, the Laplace solutions, the options and the info; `load` returns a
# `UVC` again (the file says which method made it). The command line does the same with
# `cardiac-coordinates INPUT -o OUTPUT --method uvc`.

filename = outdir / "uvc.vtkhdf"
cardiac_coordinates.save(coords, filename)
loaded = cardiac_coordinates.load(filename, comm=comm)
print(type(loaded).__name__, loaded.options["bridges"], sorted(loaded.fields()))

# The mesh is read back (and may be distributed differently), so the vertex order can differ; the
# values per vertex are the same. For example, the number of vertices on each bridge:


def bridge_counts(c: uvc.UVC) -> np.ndarray:
    n = c.bridge.function_space.dofmap.index_map.size_local
    local = np.bincount(np.rint(c.bridge.x.array[:n]).astype(int), minlength=3)
    return comm.allreduce(local)


print(bridge_counts(coords), bridge_counts(loaded))
assert np.array_equal(bridge_counts(coords), bridge_counts(loaded))
