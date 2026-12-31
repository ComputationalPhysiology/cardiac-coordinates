# Changelog

## Unreleased

- UVC: no more "the apical line does not cut the first zero surface in two" on meshes where the septal
  and the free-wall part of that surface do not touch at the apex. Only the larger part was kept, now
  both are. It happened on 3 of 632 gmsh meshes of the UKB mean shape at 3 mm. Meshes too coarse for
  the surface to reach the apex still raise the error.
- Works on DOLFINx 0.10 again, which the package has declared support for. The geometry's degree and
  dofmap are read through fenicsx-compat, now a direct dependency, and CI also runs on 0.10.
- UVC: φ in the RV no longer depends on the number of MPI ranks where the LV's second Laplace
  solution is 0 up to solver noise at the vertex an RV interface point takes its sign from (values
  within `rotational.LAP2_ZERO_RTOL` of its largest magnitude count as 0). On the CobivecoX patient
  CHD3568301, 0.3.0 gave an RV φ that differed by more than 0.1 at 760 vertices between 1 and 4 ranks.
- petsc4py is optional. Without it (DOLFINx on Windows), the solves are direct with SuperLU_DIST in
  parallel or scipy's SuperLU in serial (`cardiac_coordinates.linalg`; `CARDIAC_COORDINATES_SOLVER`
  overrides the choice). PETSc options are then ignored with a warning.
- CI: Windows tests against the PETSc-free DOLFINx wheels, and the Linux tests also run with
  PETSc blocked (`CARDIAC_COORDINATES_SIMULATE_NO_PETSC=1`).

## 0.1.0 (unreleased)

First release.

### Coordinates

- `compute`: Cobiveco (flat base) and CobivecoX (four valves) coordinates (`tv`, `tm`, `ab`,
  `rt`, `rtSin`, `rtCos`, and `bridge` for CobivecoX) as P1 functions on the input mesh, without
  remeshing, in parallel with MPI. A port of the authors' MATLAB code; the differences are listed in
  `docs/differences.md`.
- `cardiac_coordinates.uvc`: Universal Ventricular Coordinates (`z`, `rho`, `phi`, `nu`) of Bayer
  et al. (2018) on biventricular meshes and on meshes of the left ventricle alone, with valve
  bridges; `uvc.to_cobiveco` converts an LV-only result.
- On request (`fiber_methods`), the Laplace solutions of the rule-based fiber methods of Bayer et
  al. (2012) and Doste et al. (2019), for fenicsx-ldrb.

### Regions

- `regions`: the 17 AHA segments, the 15 RV regions of Zhong et al. (2012) and the LVOT from the
  coordinates.
- `cardiac_coordinates.aha`: the region methods of cardiac-geometriesx 0.23 (from the UKB
  landmarks: `biv_aha`, `biv_regions`; the prolate-ellipsoid `lv_aha`; `transventricular`), with
  the same tags, and `ldrb_aha`, the AHA levels of fenicsx-ldrb's `gernerate_aha_biv`.

### Input, output and command line

- `read` reads meshes with facet tags (VTKHDF, ADIOS2, HDF5 through io4dolfinx) and the authors'
  Cobiveco/CobivecoX folders (extra `cobiveco-files`).
- `save` and `load` write a result to one file and read it back on any number of ranks.
- The `cardiac-coordinates` command computes and saves coordinates and regions.
- `datasets.cobivecox_zip` downloads the CobivecoX patient data (Zenodo) for the reference tests.
