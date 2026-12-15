# # CobivecoX on a patient from the authors' dataset
#
# Pankewitz et al. (2024) published the input meshes and their CobivecoX coordinates for ten
# patients with tetralogy of Fallot (Zenodo, [10.5281/zenodo.10577973](https://doi.org/10.5281/zenodo.10577973),
# CC BY 4.0). This demo reads one case in the authors' file layout, computes the coordinates,
# compares them with the authors' result on the same mesh, and shows the command-line tool that
# does the same without Python code.
#
# Reading the authors' `.vtu` and `.ply` files needs pyvista
# (`pip install cardiac-coordinates[cobiveco-files]`).

from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
import pyvista

import cardiac_coordinates
from cardiac_coordinates import datasets
from cardiac_coordinates.compare import reference_values

comm = MPI.COMM_WORLD

# ## The data
#
# `datasets.cobivecox_zip` finds the zip file (196 MB) in the folder named by the environment
# variable `CARDIAC_COORDINATES_DATA`, else in `~/.cache/cardiac-coordinates`, and downloads it
# there otherwise; size and checksum are checked. We extract one case. The download is tried
# once: if Zenodo does not answer, the rest of this demo is skipped (`available`).

case = "CHD4918401"
zip_path, available = None, True
if comm.rank == 0:
    try:
        zip_path = datasets.cobivecox_zip()
    except OSError as error:  # a timeout or an unreachable server
        print(f"Could not download the CobivecoX data ({error}); the rest of this demo is skipped.")
        available = False
available = comm.bcast(available, root=0)
if available:
    folder = (
        datasets.extract_case(zip_path, case, Path("cobivecox_data")) if comm.rank == 0 else None
    )
    folder = comm.bcast(folder, root=0)
    print(sorted(p.name for p in folder.iterdir()))

# The folder holds the volume mesh (`result.vtu`, which also carries the authors' coordinates)
# and one `.ply` file per surface: the endocardia, the epicardium without and with the base
# (`epi_no_base`, `epi_base`) and the four valves. `from_cobiveco_folder` labels each boundary
# facet with the surface that has a triangle on its three vertices.

if available:
    mesh, ffun, markers = cardiac_coordinates.from_cobiveco_folder(folder, comm)
    print(markers)
    print("vertices:", mesh.geometry.index_map().size_global)

# ## Coordinates

if available:
    coords = cardiac_coordinates.compute(mesh, ffun, markers)
    print(coords.variant)

# ## Comparison with the authors' result
#
# The authors' `result.vtu` is on the same mesh, so the comparison is vertex by vertex. `rt` is
# compared as a circular quantity on the ventricles (0 and 1 are the same place). See
# [Reference comparison](/docs/reference.md) for all ten cases.

if available:
    V = coords.tv.function_space
    n = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n]
    ref = reference_values(x, folder / "result.vtu", ["tv", "tm", "rt", "ab"])
    ours = {k: getattr(coords, k).x.array[:n] for k in ("tv", "tm", "rt", "ab")}
    ventricles = (np.rint(coords.bridge.x.array[:n]) == 0) & (ref["ab"] <= 1) & (ref["rt"] <= 1)
    print("tv: vertices that differ:", int(np.sum(ours["tv"] != ref["tv"])), "of", n)
    d_rt = np.abs(ours["rt"] - ref["rt"])[ventricles] % 1.0
    errors = {
        "tm": np.abs(ours["tm"] - ref["tm"]),
        "rt (ventricles)": np.minimum(d_rt, 1.0 - d_rt),
        "ab (ventricles)": np.abs(ours["ab"] - ref["ab"])[ventricles],
    }
    for name, d in errors.items():
        print(f"|d {name}|: median {np.median(d):.4f}, 95th percentile {np.percentile(d, 95):.4f}")

# The difference in `ab` on the surface, next to our `ab`:

if available:
    grid = pyvista.UnstructuredGrid(*dolfinx.plot.vtk_mesh(V))
    grid.point_data["ab"] = coords.ab.x.array
    grid.point_data["|ab - ab_ref|"] = np.zeros_like(coords.ab.x.array)
    grid.point_data["|ab - ab_ref|"][:n] = np.abs(ours["ab"] - ref["ab"])
    plotter = pyvista.Plotter(shape=(1, 2), window_size=[1200, 600])
    plotter.subplot(0, 0)
    plotter.add_mesh(grid.copy(), scalars="ab", cmap="viridis", clim=(0, 1.5))
    plotter.subplot(0, 1)
    plotter.add_mesh(grid.copy(), scalars="|ab - ab_ref|", cmap="magma", clim=(0, 0.05))
    plotter.link_views()
    if not pyvista.OFF_SCREEN:
        plotter.show()
    else:
        plotter.screenshot(f"{case}_ab.png")

# ## Regions, save and load

if available:
    tags, region_markers, empty = cardiac_coordinates.regions(coords)
    print("empty regions:", empty)
    filename = Path(f"{case}.vtkhdf")
    cardiac_coordinates.save(coords, filename, regions=(tags, region_markers))
    loaded = cardiac_coordinates.load(filename, comm=comm)
    print(loaded.variant, loaded.version, loaded.regions[0].name)

# ## The same from the command line
#
# The command-line tool reads a mesh file with facet tags, or a folder in the authors' layout,
# and writes the result file. It runs under `mpirun`:
#
# ```bash
# mpirun -n 4 cardiac-coordinates cobivecox_data/CHD4918401 -o CHD4918401.vtkhdf --regions
# ```
#
# The options `--names`, `--fiber-methods`, `--petsc-option` and `--trajectory-petsc-option` take
# one item each and can be repeated, before or after the input. PETSc options are `KEY=VALUE`
# without the leading dash, e.g. `--petsc-option ksp_type=cg --petsc-option pc_type=hypre`. See
# `cardiac-coordinates --help`.
