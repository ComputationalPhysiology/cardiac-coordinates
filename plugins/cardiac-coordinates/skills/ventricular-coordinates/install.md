# Installing cardiac-coordinates

It needs DOLFINx 0.10 or newer and Python 3.12 or newer. pip cannot install DOLFINx, so start from a
conda environment or a DOLFINx image. cardiac-coordinates itself is on PyPI only, for now. Ask before
installing anything.

```bash
conda install -c conda-forge fenics-dolfinx
python3 -m pip install cardiac-coordinates
```

- `cardiac-coordinates[cobiveco-files]` adds pyvista, to read the original authors' `.vtu` and `.ply`
  folders.
- Hexahedral meshes need version 0.5 or newer.
- Where DOLFINx has no PETSc (Windows), direct solvers are used and PETSc options are ignored with a
  warning.

The examples of this skill make their mesh with cardiac-geometriesx, which is a separate package.
