# # LV-only UVC on the UK Biobank mean shape and an LV ellipsoid
#
# This demo computes the Universal Ventricular Coordinates (UVC) of a mesh with only the left
# ventricle, which Bayer et al. (2018) and Cobiveco's `@uvc` do not cover (they need both
# ventricles). `cardiac_coordinates.uvc.compute` takes such a mesh when it has no `RV_ENDO` marker.
# `phi` is then a plain angle around the centreline of the LV cavity, our own definition
# ([UVC](/docs/uvc.md#lv-only-meshes), [Differences](/docs/differences.md#lv-only-uvc)). The demo
# shows which clue anchored `phi`, and the same coordinates as Cobiveco's (`uvc.to_cobiveco`).

from pathlib import Path

from mpi4py import MPI

import cardiac_geometries
import dolfinx
import numpy as np
import pyvista

import cardiac_coordinates
from cardiac_coordinates import uvc

comm = MPI.COMM_WORLD
outdir = Path("uvc_lv_only")

# ## The UK Biobank LV
#
# `geometry="lv"` meshes the left ventricle of the mean shape with the markers `LV_ENDO`, `EPI`,
# `MV`, `AV` and the two surfaces that faced the RV, `RV_SEPTUM` and `SEPTAL_BRIDGE`, at
# `char_length` 3 mm (about 5 800 vertices). There is no `RV_ENDO`, so `compute` takes the mesh as
# LV-only (`info["geometry"]`).

geo = cardiac_geometries.mesh.ukb(
    outdir / "ukb",
    mode=-1,
    case="ED",
    char_length_max=3.0,
    char_length_min=3.0,
    create_fibers=False,
    geometry="lv",
    comm=comm,
)
markers = {k: v for k, v in geo.markers.items() if v[1] == 2}
print(markers)
coords = uvc.compute(geo.mesh, geo.ffun, markers)
print(coords.method, coords.info["geometry"], sorted(coords.fields()))

# ## The anchor of phi
#
# phi = 0 is a direction away from the long axis, from the strongest clue the markers give: the
# RV septum, else the septal bridge (`rv_septum`), else the aortic valve, else a fixed axis.
# `septum_point` gives the direction yourself. The anterior side is phi > 0, by the chirality of
# the heart; `anterior_point` overrides it. `info["phi_anchor"]` records the choice, and for the
# RV septum clue a check that the aortic valve then has phi > 0.

anchor = coords.info["phi_anchor"]
print("clue:", anchor["clue"], "sign rule:", anchor["sign_rule"])
print("direction:", np.round(anchor["direction"], 2))
print("sign check:", anchor.get("phi_sign_check"))
print("centreline z levels:", coords.info["centreline_levels"])
print("untagged boundary facets:", coords.info["untagged_boundary_facets"])

# The LV bridge (the wall between the mitral and the aortic valve) is cut off as in the BiV
# UVC: `z` runs from 1 to 1.25 on it, and `phi` from -π at the mitral to +π at the aortic valve.

bridge = np.rint(coords.bridge.x.array).astype(int)
for label, name in enumerate(("ventricle", "LV bridge")):
    on = bridge == label
    print(
        f"{name:10s} {on.sum():5d} vertices, z in [{coords.z.x.array[on].min():.2f}, "
        f"{coords.z.x.array[on].max():.2f}], phi in [{coords.phi.x.array[on].min():.2f}, "
        f"{coords.phi.x.array[on].max():.2f}]"
    )

# ## As Cobiveco coordinates
#
# `to_cobiveco` converts the result without computing anything new: `ab` is `z` (rescaled to
# [1, 1.5] on the bridge), `tm` is `1 - rho`, `tv` is 0, and `rt` is `phi` turned into Cobiveco's
# direction and offset (the septum, phi = 0, at `rt` = 5/6), with `rtSin` and `rtCos`.

cobiveco = uvc.to_cobiveco(coords)
for name, f in cobiveco.items():
    a = f.x.array
    print(f"{name:7s} in [{a.min():.2f}, {a.max():.2f}]")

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
        plotter.screenshot(outdir / f"ukb_{title}.png")


plot(coords.z, "z", clim=(0, 1.25))
plot(coords.rho, "rho", clim=(0, 1))
plot(coords.phi, "phi", cmap="twilight", clim=(-np.pi, np.pi))
plot(cobiveco["rt"], "rt", cmap="twilight", clim=(0, 1.5))

# ## The LV ellipsoid
#
# The ellipsoid of cardiac-geometriesx has `ENDO`, `EPI` and `BASE` and nothing that faced an RV,
# so no clue: phi = 0 is the global x axis, or the global y axis when x is within 25° of the long
# axis (the ellipsoid's), and the demo says so. Here the long axis is x, so phi = 0 is along y. A
# `septum_point` gives phi = 0 a meaning. Then phi = 0 is the direction from the axis to the
# point, and `anterior_point` says which side is positive.

ell = cardiac_geometries.mesh.lv_ellipsoid(outdir / "ellipsoid", psize_ref=3, comm=comm)
ell_markers = {{"ENDO": "LV_ENDO"}.get(k, k): v for k, v in ell.markers.items() if v[1] == 2}
fixed = uvc.compute(ell.mesh, ell.ffun, ell_markers)
print(
    "no clue:", fixed.info["phi_anchor"]["clue"], np.round(fixed.info["phi_anchor"]["direction"], 2)
)

given = uvc.compute(
    ell.mesh, ell.ffun, ell_markers, septum_point=[0.0, 0.0, -10.0], anterior_point=[0.0, 10.0, 0.0]
)
print("septum_point:", given.info["phi_anchor"]["clue"], given.info["phi_anchor"]["sign_rule"])
print(
    "phi in [{:.2f}, {:.2f}], z in [{:.2f}, {:.2f}]".format(
        given.phi.x.array.min(),
        given.phi.x.array.max(),
        given.z.x.array.min(),
        given.z.x.array.max(),
    )
)
plot(given.phi, "ellipsoid_phi", cmap="twilight", clim=(-np.pi, np.pi))

# ## Save and load
#
# `save` and `load` handle the result as for the BiV UVC; the command line has `--septum-point` and
# `--anterior-point` for the two options.

filename = outdir / "uvc_lv.vtkhdf"
cardiac_coordinates.save(coords, filename)
loaded = cardiac_coordinates.load(filename, comm=comm)
print(type(loaded).__name__, loaded.info["geometry"], loaded.info["phi_anchor"]["clue"])
