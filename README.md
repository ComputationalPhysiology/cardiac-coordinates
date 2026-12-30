# cardiac-coordinates

Biventricular coordinates for FEniCSx (dolfinx). The package is a Python port of the authors'
MATLAB code for Cobiveco (Schuler et al. 2021) and its extension to hearts with four valves,
CobivecoX (Pankewitz et al. 2024). It works on the input mesh as it is, without remeshing, and
runs in parallel with MPI.

From a tetrahedral or hexahedral mesh with tagged boundary surfaces, `compute` returns:

- the coordinates `tv` (transventricular, 0 LV, 1 RV), `tm` (transmural), `ab` (apicobasal),
  `rt` (rotational), `rtSin` and `rtCos`, plus `bridge` for CobivecoX. These are P1 functions with
  the names and conventions of the authors' `result.vtu`;
- the Laplace solutions behind them and, on request, those of the rule-based fiber methods of
  Bayer et al. (2012) and Doste et al. (2019);
- the heart axes, the apex and the valve centres.

`regions` derives the 17 AHA segments, the 15 RV regions of Zhong et al. (2012) and the LVOT from
the coordinates. `save` and `load` write the result to one file and read it back without
recomputing.

`cardiac_coordinates.aha` holds the region methods that cardiac-geometriesx used (from the UKB
landmarks, and the prolate-ellipsoid regions of the LV), with the same tags, and
`cardiac_coordinates.fiber_laplace` the Laplace problems of the fiber methods. cardiac-geometriesx
and fenicsx-ldrb call these.

`cardiac_coordinates.uvc` computes the Universal Ventricular Coordinates of Bayer et al. (2018)
(`z`, `rho`, `phi`, `nu`) as Cobiveco's MATLAB class `@uvc` does, on biventricular meshes and on
meshes of the left ventricle alone. `save`, `load` and the command line handle them the same way.

## Install

The package needs dolfinx 0.10 or newer. With dolfinx installed:

```bash
python3 -m pip install cardiac-coordinates
```

To read the authors' Cobiveco/CobivecoX folders (`.vtu` and `.ply` files), install the extra
`cobiveco-files` (adds pyvista):

```bash
python3 -m pip install "cardiac-coordinates[cobiveco-files]"
```

A conda-forge package is planned.

### Docker

Releases after 0.5.0 are also published as a Docker image (amd64 and arm64), based on the DOLFINx
image and including `cobiveco-files` and an h5py with MPI support. Its entry point is the
`cardiac-coordinates` command:

```bash
docker run --rm -v $PWD:/home/shared -w /home/shared ghcr.io/computationalphysiology/cardiac-coordinates:latest --help
```

To work in Python, start a shell instead:

```bash
docker run --rm -it -v $PWD:/home/shared -w /home/shared --entrypoint /bin/bash ghcr.io/computationalphysiology/cardiac-coordinates:latest
```

### Without PETSc (Windows)

petsc4py is optional. Where DOLFINx is built without PETSc (as on Windows), every linear solve
is direct, so PETSc options are ignored, with a warning. Parallel runs use SuperLU_DIST, and serial
runs (or builds without SuperLU_DIST) use scipy's SuperLU. The apicobasal extrapolation is then
solved on rank 0. The results agree with the PETSc solvers to their tolerance (1e-10).
`cardiac_coordinates.linalg.BACKEND` names the backend in use. The environment variable
`CARDIAC_COORDINATES_SOLVER` (`petsc`, `superlu_dist` or `scipy`) overrides it.

### AI agent skill

cardiac-coordinates ships an [agent skill](https://agentskills.io) that helps you compute
ventricular coordinates and regions: it checks your environment, your facet markers and the mesh
size, asks what the coordinates are for, proposes Cobiveco, CobivecoX or UVC, and computes, checks
and saves the result. It also points to the skills of the related packages, e.g. for making the mesh.

- **Claude Code:** `/plugin marketplace add ComputationalPhysiology/cardiac-coordinates` then
  `/plugin install cardiac-coordinates@cardiac-coordinates`
- **Other agents** (Codex, Gemini CLI, GitHub Copilot, Cursor, OpenCode, ...):
  `npx skills add ComputationalPhysiology/cardiac-coordinates --skill ventricular-coordinates`
- **Manually:** copy [`plugins/cardiac-coordinates/skills/ventricular-coordinates`](https://github.com/ComputationalPhysiology/cardiac-coordinates/tree/main/plugins/cardiac-coordinates/skills/ventricular-coordinates)
  into your agent's skills directory (e.g. `~/.claude/skills/`).

Then ask for what you want in plain words, for example

> Tag the AHA segments on my biventricular mesh

and the agent loads the skill on its own; or invoke it explicitly (`/cardiac-coordinates:ventricular-coordinates` in Claude Code,
`/ventricular-coordinates` if you copied the folder). Update it with `/plugin marketplace update cardiac-coordinates` or
`npx skills update`.

## Quick start

The surfaces need facet tags named `LV_ENDO`, `RV_ENDO` and `EPI`, plus `BASE` for a flat base
(Cobiveco) or the valves `MV`, `AV`, `TV` and `PV` (CobivecoX). Other names can be remapped with
`names`.

```python
from mpi4py import MPI
import cardiac_coordinates

# a dolfinx mesh, its facet tags, and markers name -> (tag, dim)
mesh, ffun, markers = cardiac_coordinates.read("heart.vtkhdf", MPI.COMM_WORLD)

coords = cardiac_coordinates.compute(mesh, ffun, markers)
print(coords.variant)  # "cobiveco" (flat base) or "cobivecox" (four valves)
ab = coords.ab  # a dolfinx Function on the mesh vertices

tags, region_markers, empty = cardiac_coordinates.regions(coords)
cardiac_coordinates.save(coords, "coordinates.vtkhdf", regions=(tags, region_markers))
coords = cardiac_coordinates.load("coordinates.vtkhdf", MPI.COMM_WORLD)
```

For the Universal Ventricular Coordinates:

```python
uvc = cardiac_coordinates.uvc.compute(mesh, ffun, markers)
z, rho, phi = uvc.z, uvc.rho, uvc.phi
```

The command-line tool does the same:

```bash
mpirun -n 4 cardiac-coordinates heart.vtkhdf -o coordinates.vtkhdf --regions
mpirun -n 4 cardiac-coordinates heart.vtkhdf -o uvc.vtkhdf --method uvc
```

The input can also be a folder in the authors' layout (a `.vtu` volume plus one `.ply` file per
surface). The output opens in ParaView. See `cardiac-coordinates --help`.

## Documentation

The documentation is at <https://computationalphysiology.github.io/cardiac-coordinates>. It covers
the method, the differences from the authors' code and papers, the Universal Ventricular
Coordinates, the regions, hexahedral meshes, the comparison with the authors' results on their ten CobivecoX patients,
and five demos: a flat-base BiV ellipsoid, a CobivecoX patient, the UK Biobank mean shape, UVC on
the UK Biobank mean shape and LV-only UVC.

## Tests

The checks CI runs, to run locally before a commit (no Docker needed; the reference data come from
Zenodo, or from a folder given by `CARDIAC_COORDINATES_DATA`):

```bash
pre-commit run --all-files
python3 -m pytest -q
mpirun -n 2 python3 -m pytest -q -m mpi
# as on Windows: petsc4py blocked, every solve direct
CARDIAC_COORDINATES_SIMULATE_NO_PETSC=1 python3 -m pytest -q
# the reference comparison (slow, needs the CobivecoX data)
python3 -m pytest -q -m slow --runslow
mpirun -n 2 python3 -m pytest -q -m "slow and mpi" --runslow
# documentation and package
jupyter book build -W .
python3 -m build && python3 -m twine check dist/*
```

## Citing

If you use this package, please cite the papers of the method:

- S. Schuler, N. Pilia, D. Potyagaylo, A. Loewe. Cobiveco: Consistent biventricular coordinates
  for precise and intuitive description of position in the heart – with MATLAB implementation.
  Medical Image Analysis 74:102247, 2021.
  [doi:10.1016/j.media.2021.102247](https://doi.org/10.1016/j.media.2021.102247)
- L. Pankewitz et al. CobivecoX: Consistent biventricular coordinates for hearts with congenital
  heart disease. Medical Image Analysis 93:103091, 2024.
  [doi:10.1016/j.media.2024.103091](https://doi.org/10.1016/j.media.2024.103091)

and, for the Universal Ventricular Coordinates:

- J. Bayer, A. J. Prassl, A. Pashaei et al. Universal ventricular coordinates: A generic framework
  for describing position within the heart and transferring data. Medical Image Analysis 45:83-93,
  2018.
  [doi:10.1016/j.media.2018.01.005](https://doi.org/10.1016/j.media.2018.01.005)

## Licence

Apache-2.0. The package includes code translated from Cobiveco v1.1.1
(<https://github.com/KIT-IBT/Cobiveco>, Copyright 2021 Steffen Schuler, Karlsruhe Institute of
Technology, Apache-2.0); see `NOTICE`.
