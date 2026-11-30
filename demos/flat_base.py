# # Cobiveco on a BiV ellipsoid with a flat base
#
# This demo computes the Cobiveco coordinates (Schuler et al. 2021) of an idealised biventricular
# mesh whose base is a flat cut, derives the AHA and RV regions from them, and saves the result
# to a file that can be loaded again without recomputing.
#
# The mesh comes from [cardiac-geometriesx](https://computationalphysiology.github.io/cardiac-geometriesx),
# which is only needed for the demo: `cardiac_coordinates` takes any dolfinx mesh with facet tags.

from pathlib import Path

from mpi4py import MPI

import cardiac_geometries
import dolfinx
import numpy as np
import pyvista

import cardiac_coordinates

comm = MPI.COMM_WORLD
outdir = Path("biv_flat")

# The BiV ellipsoid has the facet markers `LV`, `RV`, `EPI` and `BASE`. Its unit is arbitrary;
# every tolerance in the package is relative to the mean edge length.

geo = cardiac_geometries.mesh.biv_ellipsoid(outdir, char_length=0.3, comm=comm)
print(geo.markers)

# ## Coordinates
#
# `compute` takes the mesh, the facet tags and the markers. The package's marker names are
# `LV_ENDO`, `RV_ENDO`, `EPI` and `BASE` (plus `MV`, `AV`, `TV` and `PV` for CobivecoX); `names`
# maps them to the names this mesh uses. Without valve markers the Cobiveco variant runs.
# On a mesh this coarse the smoothing parameter of the apicobasal coordinate cannot meet its
# target, and the package falls back to the initial value with a warning, as the authors' code
# does (see [Differences](/docs/differences.md)).

coords = cardiac_coordinates.compute(
    geo.mesh, geo.ffun, geo.markers, names={"lv_endo": "LV", "rv_endo": "RV"}
)
print(coords.variant)
print(list(coords.fields()))

# The coordinates are P1 functions on the mesh vertices: `tv` (0 LV, 1 RV), `tm` (0 epicardium,
# 1 endocardium), `ab` (0 apex, 1 base) and `rt` (rotational, 0 and 2/3 at the two septal
# junctions, the septum in [2/3, 1]), plus `rtSin` and `rtCos`.

for name, f in coords.fields().items():
    print(f"{name:6s} min {f.x.array.min():.3f} max {f.x.array.max():.3f}")

# The heart axes and the apex are part of the result:

print("long axis (base to apex):", coords.axes.long_axis)
print("apex:", coords.axes.apex)

# ## Plots


def plot(f: dolfinx.fem.Function, title: str) -> None:
    grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(f.function_space))
    grid.point_data[title] = f.x.array
    plotter = pyvista.Plotter(window_size=[800, 600])
    plotter.add_mesh(grid, scalars=title, cmap="viridis")
    plotter.add_title(title)
    plotter.view_xz()
    if not pyvista.OFF_SCREEN:
        plotter.show()
    else:
        plotter.screenshot(outdir / f"{title}.png")


plot(coords.ab, "ab")
plot(coords.rt, "rt")
plot(coords.tm, "tm")

# ## Regions
#
# `regions` tags every cell with one of the 17 AHA segments (LV, 1-17), the 15 RV regions of
# Zhong et al. (2012) (18-32) or the LVOT (33), see [Regions](/docs/regions.md). A flat-base
# mesh has no valves, so the RV outlet, the RV inlet and the LVOT stay empty; `regions` says so.

tags, region_markers, empty = cardiac_coordinates.regions(coords)
print("empty regions:", empty)
counts = np.bincount(tags.values, minlength=34)
for name, (tag, _) in region_markers.items():
    print(f"{tag:2d} {name:22s} {counts[tag]:6d} cells")

grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(geo.mesh, 3, tags.indices))
grid.cell_data["regions"] = tags.values
plotter = pyvista.Plotter(window_size=[800, 600])
plotter.add_mesh(grid, scalars="regions", cmap="tab20", show_edges=False)
plotter.view_xz()
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    plotter.screenshot(outdir / "regions.png")

# ## Save and load
#
# `save` writes the mesh, the facet tags, every coordinate and Laplace solution, the axes and the
# options to one VTKHDF file (ParaView opens it directly). Passing the regions stores them too.
# `load` reads it back on any number of ranks, without recomputing.

filename = outdir / "coordinates.vtkhdf"
cardiac_coordinates.save(coords, filename, regions=(tags, region_markers))
loaded = cardiac_coordinates.load(filename, comm=comm)
print(loaded.variant, sorted(loaded.laplace))
assert np.allclose(loaded.axes.apex, coords.axes.apex)
assert loaded.regions is not None
