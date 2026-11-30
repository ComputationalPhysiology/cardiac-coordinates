# # CobivecoX on the UK Biobank mean shape
#
# The UK Biobank atlas (generated with [ukb-atlas](https://computationalphysiology.github.io/ukb-atlas)
# and meshed by [cardiac-geometriesx](https://computationalphysiology.github.io/cardiac-geometriesx))
# has outflow tracts and the four valves: the mitral (`MV`), aortic (`AV`), tricuspid (`TV`) and
# pulmonary (`PV`) valves. With all four valves marked, `compute` runs the CobivecoX variant
# (Pankewitz et al. 2024), which adds the intervalvular bridges between the valves.
#
# These meshes have no `BASE` marker: `EPI` covers the whole epicardium, the rim between the
# valves included. The authors' code always has one; this package treats a missing `BASE` as
# empty (see [Differences](/docs/differences.md#cobivecox-without-base-ukb-meshes)).

from pathlib import Path

from mpi4py import MPI

import cardiac_geometries
import dolfinx
import numpy as np
import pyvista

import cardiac_coordinates

comm = MPI.COMM_WORLD
outdir = Path("ukb_mean")

# The mean shape at end diastole, at the default mesh size of 5 mm.
#
# The marker names already match the package's defaults. `fiber_methods` adds the Laplace
# solutions of the rule-based fiber methods of Bayer et al. (2012) and Doste et al. (2019), with
# the keys of [fenicsx-ldrb](https://finsberg.github.io/fenicsx-ldrb), solved with the same
# markers.
#
# ```{note}
# The loop below meshes the atlas again if `compute` fails to find the start of a bridge path.
# This is a known limitation of the start search, which is ported from the authors' code with
# its tolerances (see [Differences](/docs/differences.md#cobivecox-without-base-ukb-meshes)).
# The search looks for the endocardial vertex nearest to a point at a fixed angle around a valve.
# gmsh does not mesh the atlas identically on every run, and on about one mesh in ten (at 3 to
# 5 mm; always at 6 and 10 mm) it finds no vertex within its tolerance and `compute` raises a
# `ValueError`. A new mesh then works. Any other error is raised as it is.
# ```

#: the `ValueError` messages of the bridge start search (`bridges.split_bridges`)
START_SEARCH_ERRORS = ("no graph vertex within", "no path between graph vertices")
ATTEMPTS = 3

for attempt in range(1, ATTEMPTS + 1):
    geo = cardiac_geometries.mesh.ukb(
        outdir,
        mode=-1,
        case="ED",
        char_length_max=5.0,
        char_length_min=5.0,
        create_fibers=False,
        comm=comm,
    )
    try:
        coords = cardiac_coordinates.compute(
            geo.mesh, geo.ffun, geo.markers, fiber_methods=["doste"]
        )
    except ValueError as e:
        if attempt == ATTEMPTS or not any(m in str(e) for m in START_SEARCH_ERRORS):
            raise
        print(f"attempt {attempt}: {e}; meshing again")
    else:
        break

print(geo.markers)
print(coords.variant)
print(sorted(coords.laplace))
print("valve centres:", {k: np.round(v, 1) for k, v in coords.valve_centres.items()})

# CobivecoX adds the field `bridge` (0 ventricles, 1 LV bridge, 2 RV bridge). On the bridges,
# `rt` holds the inflow-outflow coordinate, from 1 at the inflow valve (MV, TV) to 1.5 at the
# outflow valve (AV, PV), and `ab` runs from 1 at the cut face to 1.5 at the far side, as in the
# authors' code.

bridge = np.rint(coords.bridge.x.array).astype(int)
for label, name in enumerate(("ventricles", "LV bridge", "RV bridge")):
    on = bridge == label
    print(
        f"{name:10s} {on.sum():5d} vertices, rt in [{coords.rt.x.array[on].min():.2f}, "
        f"{coords.rt.x.array[on].max():.2f}], ab in [{coords.ab.x.array[on].min():.2f}, "
        f"{coords.ab.x.array[on].max():.2f}]"
    )

# ## Plots


def plot(f: dolfinx.fem.Function, title: str, clim=None) -> None:
    grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(f.function_space))
    grid.point_data[title] = f.x.array
    plotter = pyvista.Plotter(window_size=[800, 600])
    plotter.add_mesh(grid, scalars=title, cmap="viridis", clim=clim)
    plotter.add_title(title)
    if not pyvista.OFF_SCREEN:
        plotter.show()
    else:
        plotter.screenshot(outdir / f"{title}.png")


plot(coords.ab, "ab", clim=(0, 1.5))
plot(coords.rt, "rt", clim=(0, 1.5))
plot(coords.bridge, "bridge")

# ## Regions
#
# The ventricles get the 17 AHA segments and Zhong's 15 RV regions; the LV bridge is the LVOT
# (33) and the RV bridge is split at `rt = 1.25` into the inlet (32, tricuspid side) and the
# outlet (31, pulmonary side). With `levels="short-axis"` the levels come from planes
# perpendicular to the long axis instead of from `ab`.

tags, region_markers, empty = cardiac_coordinates.regions(coords)
print("empty regions:", empty)
counts = np.bincount(tags.values, minlength=34)
for name, (tag, _) in region_markers.items():
    print(f"{tag:2d} {name:22s} {counts[tag]:6d} cells")

grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(geo.mesh, 3, tags.indices))
grid.cell_data["regions"] = tags.values
plotter = pyvista.Plotter(window_size=[800, 600])
plotter.add_mesh(grid, scalars="regions", cmap="tab20")
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    plotter.screenshot(outdir / "regions.png")

# ## Save and load
#
# The result file holds the coordinates, every Laplace solution (here also the Doste ones), the
# axes, the valve centres and the regions.

filename = outdir / "coordinates.vtkhdf"
cardiac_coordinates.save(coords, filename, regions=(tags, region_markers))
loaded = cardiac_coordinates.load(filename, comm=comm)
print(loaded.variant, loaded.options["fiber_methods"], sorted(loaded.valve_centres))

# The mesh is read back (and may be distributed differently), so the vertex order can differ;
# the values per vertex are the same. For example, the number of vertices on each bridge:


def bridge_counts(c: cardiac_coordinates.Coordinates) -> np.ndarray:
    n = c.bridge.function_space.dofmap.index_map.size_local
    local = np.bincount(np.rint(c.bridge.x.array[:n]).astype(int), minlength=3)
    return comm.allreduce(local)


print(bridge_counts(coords), bridge_counts(loaded))
assert np.array_equal(bridge_counts(coords), bridge_counts(loaded))
