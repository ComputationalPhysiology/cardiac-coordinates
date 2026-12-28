---
name: ventricular-coordinates
description: Compute ventricular coordinates and anatomical regions on dolfinx heart meshes with cardiac-coordinates - Cobiveco, CobivecoX (four valves) and Universal Ventricular Coordinates (UVC), the 17 AHA segments and the RV regions - from Python or the cardiac-coordinates command line, in serial or MPI. Use when the user wants apicobasal, transmural or rotational coordinates, AHA segments on a biventricular mesh, to place stimuli or scars by anatomical position, or gets marker or mesh-size errors from Cobiveco or UVC.
---

# Ventricular coordinates with cardiac-coordinates

cardiac-coordinates gives every vertex of a dolfinx heart mesh a position in the heart (how far from
apex to base, through the wall, around the axis, and in which ventricle), and derives anatomical
regions from it. It works on the mesh as it is, tetrahedral or hexahedral, and needs its surfaces
tagged.

If the user has no mesh yet, or wants the coordinates saved with the geometry, start with the skill
**cardiac-geometries**: its generators take `coordinates` and call this package.

Work through the five steps in order. Ask one question at a time.

Reference files (read when a step needs them):
- [install.md](install.md): pip, DOLFINx, and running without PETSc
- [coordinates.md](coordinates.md): the fields and their conventions, markers, regions, UVC options,
  files and the command line
- [gotchas.md](gotchas.md): errors, their causes, and conventions that are easy to mix up

## Step 1: Check the environment

```bash
python3 -c "import dolfinx, cardiac_coordinates as c; print(dolfinx.__version__, c.__version__)"
```

This skill describes cardiac-coordinates 0.5 and 0.6. If the import fails, go to
[install.md](install.md). Ask before you install anything.

## Step 2: Interview the user

Skip a topic when the answer is clear or would not change what you compute.

1. **What the coordinates are for**: AHA segments, a stimulus or scar position, a transmural
   gradient, moving data between hearts, or a model that already expects UVC.
2. **The mesh**: BiV or LV only, a flat base or four valves, and the names of its facet markers.
3. **The mesh size**, for UVC ([gotchas.md](gotchas.md)).

## Step 3: Propose alternatives

Recommend one and wait for a yes:

| Situation | Use |
|---|---|
| BiV, flat base (`BASE`) | Cobiveco: `cardiac_coordinates.compute` |
| BiV with `MV`, `AV`, `TV`, `PV` | CobivecoX: the same call, chosen automatically |
| LV only | UVC: `cardiac_coordinates.uvc.compute` |
| a pipeline or data set written in z, rho, phi | UVC |
| AHA segments on a BiV | Cobiveco or CobivecoX, then `cardiac_coordinates.regions` |
| AHA segments on an ellipsoidal LV | `aha=True` in cardiac-geometriesx, without coordinates |

Prefer Cobiveco unless something requires UVC: it is consistent between the ventricles and runs on
coarser meshes.

## Step 4: Compute

```python
from mpi4py import MPI

import cardiac_coordinates
import cardiac_geometries

geo = cardiac_geometries.mesh.biv_ellipsoid("biv", char_length=0.5)
coords = cardiac_coordinates.compute(
    geo.mesh,
    geo.ffun,
    geo.markers,
    names={"lv_endo": "LV", "rv_endo": "RV"},  # this mesh's own marker names
)
print(coords.variant)  # cobiveco
cell_tags, region_markers, empty = cardiac_coordinates.regions(coords)

cardiac_coordinates.save(coords, "coordinates.vtkhdf", regions=(cell_tags, region_markers))
again = cardiac_coordinates.load("coordinates.vtkhdf", MPI.COMM_WORLD)
```

`names` is not needed when the markers are called `LV_ENDO`, `RV_ENDO`, `EPI` and `BASE` (or the
valves), as on atlas meshes.

## Step 5: Check, then hand over

1. The variant (`coords.variant`) is the one you proposed.
2. Each field covers its range: `ab` and `tm` from 0 to 1, and `tv` both 0 and 1.
3. No region that should have cells is in `empty`. On a flat base, `RV-OUTLET`, `RV-INLET` and
   `LVOT` are always empty.
4. Look at the `.vtkhdf` file in ParaView: the apex, the septum and the anterior side are where the
   user expects them.

Hand over the file with the method, the variant and the convention of each field
([coordinates.md](coordinates.md)), since the methods differ in direction.

## Related skills

These packages are made to work together, and each has a skill of its own. Hand over to it when the
task moves there.

| Skill | Repository | Use it when |
|---|---|---|
| **cardiac-geometries-core-meshing** | `ComputationalPhysiology/cardiac-geometries-core` | an idealised shape is wanted as a gmsh `.msh` file, for a solver other than dolfinx; or what an ellipsoid or cylinder parameter means |
| **cardiac-geometries** | `ComputationalPhysiology/cardiac-geometriesx` | the task needs a dolfinx mesh with markers, fibers, regions or coordinates in one file; the place to start when several packages are involved |
| **ldrb-fibers** | `finsberg/fenicsx-ldrb` | fibers are needed on a dolfinx mesh that already exists, or with control over the method and all angles |
| **ukb-atlas-meshing** | `ComputationalPhysiology/ukb-atlas` | an anatomical heart from the UK Biobank atlas is wanted as surfaces, a `.msh` file or corresponding points, without dolfinx |
| **mesh-warping** | `ComputationalPhysiology/fenicsx-warp` | many shapes with the same mesh topology are wanted, or an extreme shape cannot be meshed directly |

If a skill is not installed, offer the user its install command,
`npx skills add REPOSITORY --skill SKILL`, or read it at
`https://raw.githubusercontent.com/REPOSITORY/main/plugins/PACKAGE/skills/SKILL/SKILL.md`, where
`PACKAGE` is the last part of `REPOSITORY`.

## Ground rules

- Name the method with every coordinate: "transmural 0" is the epicardium in Cobiveco and the
  endocardium in UVC.
- Compute the coordinates again when the mesh is refined, warped or replaced.
- Ask the user to cite the papers of the method (listed in the README).
