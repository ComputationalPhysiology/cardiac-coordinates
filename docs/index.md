# User guide

This page is about Cobiveco and CobivecoX (`cardiac_coordinates.compute`). The Universal Ventricular
Coordinates of Bayer et al. 2018 (`cardiac_coordinates.uvc.compute`) take the same markers (plus an
optional `RV_SEPTUM`) and are saved, loaded and run from the command line the same way; their
options and result are in [UVC](uvc.md).

## Input

`compute(mesh, ffun, markers)` takes a tetrahedral or hexahedral dolfinx mesh
([Hexahedral meshes](hexahedral.md)), its facet tags and a dictionary of markers,
`name -> (tag, dim)` as in cardiac-geometriesx (also as a `[tag, dim]` list, as read from JSON) or
`name -> [tag]` as in fenicsx-ldrb. Each surface takes one tag; a marker with several tags
raises a `ValueError`. Every boundary facet should carry one marker:

| Key | Default name | Needed for |
|---|---|---|
| `lv_endo` | `LV_ENDO` | both |
| `rv_endo` | `RV_ENDO` | both |
| `epi` | `EPI` | both |
| `base` | `BASE` | Cobiveco; optional for CobivecoX |
| `mv`, `av`, `tv`, `pv` | `MV`, `AV`, `TV`, `PV` | CobivecoX |

`names` remaps the names per key, for example `names={"lv_endo": "LV", "rv_endo": "RV"}` for
cardiac-geometriesx's BiV ellipsoid. With all four valves, CobivecoX runs; with none, Cobiveco;
`variant="cobiveco"` or `"cobivecox"` forces one. Missing, misnamed or partial markers (three of
four valves) raise a `ValueError` that names what is missing, before any solve.

To read the input from files:

- `read(filename, comm)` reads any mesh with facet tags that io4dolfinx reads (VTKHDF, ADIOS2,
  h5py backends), including the files of cardiac-geometriesx, and finds the markers in the file or
  in a JSON file next to it.
- `from_cobiveco_folder(folder, comm)` reads a folder in the authors' layout: a `.vtu` volume
  (`<case>.vtu` or `result.vtu`) and one `.ply` file per surface (`endo_lv`, `endo_rv`,
  `epi_no_base` or `epi`, `epi_base` or `base`, `mv`, `av`, `tv`, `pv`). It needs pyvista
  (`pip install cardiac-coordinates[cobiveco-files]`).

The mesh can be in any unit and of any geometry degree. The coordinates are P1 on the vertices.

## The result

`compute` returns a `Coordinates` object:

- `tv`, `tm`, `ab`, `rt`, `rt_sin`, `rt_cos` and, for CobivecoX, `bridge`: dolfinx Functions;
  `fields()` returns them under their output names (`rtSin`, `rtCos`);
- `laplace`: the Laplace solutions behind them (`tv`, `tm`, `ridge`, `ab`, and for CobivecoX the
  solutions on the ventricles and bridges), and with `fiber_methods=["bayer", "doste"]` those of
  the fiber methods, keyed `bayer/<key>` and `doste/<key>` as in fenicsx-ldrb;
- `axes`: the long axis, the left-right and anterior-posterior axes, the apex and the transform `R`;
- `valve_centres` (CobivecoX), `variant`, `options`, `version`.

## Regions

`regions(coords)` returns the region cell tags, their markers and the names of empty regions; see
[Regions](regions.md). `levels="short-axis"` takes the levels from planes perpendicular to the long
axis, and `rv_septum_fraction` sets the RV's share of the septum.

## Save and load

`save(coords, "result.vtkhdf", regions=(tags, markers))` writes everything to one file, and
`load("result.vtkhdf", comm)` reads it back without recomputing, on any number of ranks. The default
backend is VTKHDF, which ParaView opens directly; `backend="adios2"` and `"h5py"` store the
functions as io4dolfinx checkpoints. Things to know:

- The mesh is read back and distributed again, so the vertex order of the loaded functions can
  differ from the computed ones; the values per vertex are the same.
- Region tags read back cover the ghost cells as well; `regions()` returns the owned cells only.
- The options are stored as JSON: tuples come back as lists, and non-string dictionary keys as
  strings.

## Command line

```bash
cardiac-coordinates INPUT -o OUTPUT [--variant cobiveco|cobivecox] [--names KEY=NAME]
    [--fiber-methods bayer|doste] [--regions [--levels ab|short-axis] [--rv-septum-fraction F]]
    [--petsc-option KEY=VALUE] [--trajectory-petsc-option KEY=VALUE]
cardiac-coordinates INPUT -o OUTPUT --method uvc [--names KEY=NAME] [--apex X Y Z]
    [--septum-method laplace|normals [--septum-seed X Y Z] [--t-sept T]]
    [--bridges lv [rv] | --no-bridges] [--z-fronts single|per_source] [--petsc-option KEY=VALUE]
    [--septum-point X Y Z] [--anterior-point X Y Z]   # LV-only meshes (no RV_ENDO marker)
```

`--method cobiveco` is the default. The options of one method are an error with the other (exit
code 2).

`INPUT` is a mesh file or a folder in the authors' layout; the output is what `save` writes. The tool
runs under `mpirun`. `--names`, `--fiber-methods`, `--petsc-option` and
`--trajectory-petsc-option` take one item each and can be repeated, before or after `INPUT`.
PETSc options are `KEY=VALUE` without the leading dash:
`--petsc-option ksp_type=cg --petsc-option pc_type=hypre --petsc-option ksp_rtol=1e-10`
(`--petsc-option -ksp_type=cg` is read as an unknown option; `--petsc-option=-ksp_type=cg` works).
Values `true`/`false`, integers and floats are converted; other values are strings. Where the
authors' start search of a CobivecoX bridge path fails, a documented fallback is used and logged
([Differences](differences.md#cobivecox-without-base-ukb-meshes)); a bridge path that cannot be
found even then (`BridgePathError`, a mesh too coarse or irregular near the valves) ends with exit
code 2 and a message saying which path failed.

## Solvers

By default the Laplace problems and the apicobasal extrapolation use CG with GAMG (relative
tolerance 1e-10), retried once with a direct solve (MUMPS LU) if they fail, and the trajectory
distances use MUMPS LU ([Method](method.md#solvers)). `petsc_options` and `trajectory_petsc_options`
replace these defaults:

```python
coords = cardiac_coordinates.compute(
    mesh,
    ffun,
    markers,
    petsc_options={"ksp_type": "cg", "pc_type": "hypre", "ksp_rtol": 1e-10},
)
```

- Options you pass are used as they are and never retried.
- A solve that does not converge raises `RuntimeError`, also without
  `ksp_error_if_not_converged`.
- The apicobasal extrapolation starts from the previous solution, except with `ksp_type: preonly`
  (a direct solve, for example `{"ksp_type": "preonly", "pc_type": "lu",
  "pc_factor_mat_solver_type": "mumps"}`), which starts from zero.

## Warnings

- `Optimization of lambda failed ... Using default value instead.` The smoothing weight of the
  apicobasal coordinate could not be tuned to its target misfit, and the initial value is used, as
  in the authors' code. This is common: it happens on coarse meshes and on most of the authors' own
  CobivecoX cases. See [Differences](differences.md).
- A logged warning (logger `cardiac_coordinates`) that a default solve was retried with a direct
  solver. The result is valid.

## Parallel runs

Every function is collective: call it on all ranks. Results do not depend on the number of ranks,
up to solver tolerance. Only rank 0 logs.
