# Hexahedral meshes

Cobiveco, CobivecoX (`cardiac_coordinates.compute`) and the Universal Ventricular Coordinates
(`cardiac_coordinates.uvc.compute`, BiV and LV-only) run on hexahedral meshes as they do on
tetrahedral ones: the same markers, options and result types, from Python, the command line
(XDMF and io4dolfinx files) and in parallel. cardiac-geometriesx makes hexahedral meshes with
`cell_type="hexahedron"` (version 0.27 or later):

```python
import cardiac_geometries
import cardiac_coordinates

geo = cardiac_geometries.mesh.biv_ellipsoid("biv", cell_type="hexahedron")
coords = cardiac_coordinates.compute(
    geo.mesh, geo.ffun, geo.markers, names={"lv_endo": "LV", "rv_endo": "RV"}
)
```

Geometry degree 1 and 2 both work. Other cell types (prisms, pyramids) and meshes of several cell
types raise a `ValueError` that names them. Reading a hexahedral volume with separate surface
files (`inputs.from_files`, the authors' folder layout) is not supported: those inputs are
tetrahedral.

## How

The Laplace and trajectory problems are solved on the hexahedra with Q1 elements; nothing is
solved on a tetrahedral mesh and copied back. The coordinates are Q1 functions on the vertices,
as they are P1 on tetrahedra. Three kinds of steps work on the cells and facets, and each kind
treats hexahedra in one way:

- **Topology** uses the real cells and their quadrilateral facets: the boundary faces of a set of
  cells, the boundary edges of a set of facets, the class of a facet (the lowest class of its
  vertices, as in `@uvc`), connected parts, the cells where a field changes sign and the region
  growing of the RV septum (`septum_method="normals"`).
- **Surface geometry** (areas, normals, centres, contour lines on surfaces, the geodesics and
  shortest paths of UVC and the bridges) splits each quadrilateral into two triangles along the
  diagonal through its vertex with the smallest coordinates (x, then y, then z), so every rank and
  partition splits it alike.
- **Volume geometry** (the transmural isosurfaces of the apicobasal step, point location and
  barycentric interpolation) sees each hexahedron as 24 tetrahedra, one per face and face edge,
  with corners at the edge's two vertices, the face centre and the cell centre. Neighbouring
  hexahedra share the face centre, so the split is conforming, and a Q1 field at a face or cell
  centre is the mean of the corner values. The centres are the means of the corner coordinates,
  also on curved cells. These tetrahedra exist only inside these algorithms
  (`cardiac_coordinates.virtual`).

Results are the same on any number of ranks, as on tetrahedra: the face and cell centres are
keyed and summed by the canonical ids of their corners.

One difference on coarse meshes: UVC's `septum_method="normals"` grows the septum over facets whose
normals differ by less than `t_sept` (default 0.005). Hexahedral meshes have fewer, larger facets
than tetrahedral meshes of the same `char_length`, so the region can stop early and the method
falls back to `"laplace"` (with a warning, as on tetrahedra). On the hexahedral BiV ellipsoid at
`char_length` 0.25 the default grows 0.7% of the RV endocardium; `t_sept=0.01` grows 37.6%, as
does the default at `char_length` 0.15 (tetrahedra at 0.25 and the default: 37.1%).

## Agreement with tetrahedra

Each hexahedral mesh is also split into its 24 tetrahedra per hexahedron, which covers the same
domain and keeps every hexahedral node. The coordinates computed on the hexahedra (Q1) are
compared with those computed on the split mesh (P1), node by node at the hexahedral nodes
(`rt` and `phi` on the circle):

| Mesh | Method | Hexahedra | Coordinate | Median | 95th percentile |
|---|---|---|---|---|---|
| BiV ellipsoid | Cobiveco | 4041 | `tv` | 0 | 0 |
| BiV ellipsoid | Cobiveco | 4041 | `tm` | 0 | 0.023 |
| BiV ellipsoid | Cobiveco | 4041 | `ab` | 0.0073 | 0.037 |
| BiV ellipsoid | Cobiveco | 4041 | `rt` | 0.0021 | 0.025 |
| UKB mean shape | CobivecoX | 12608 | `tv` | 0 | 0 |
| UKB mean shape | CobivecoX | 12608 | `tm` | 0.00021 | 0.056 |
| UKB mean shape | CobivecoX | 12608 | `ab` | 0.025 | 0.11 |
| UKB mean shape | CobivecoX | 12608 | `rt` | 0.0037 | 0.070 |
| BiV ellipsoid | UVC | 4041 | `z` | 0.046 | 0.081 |
| BiV ellipsoid | UVC | 4041 | `rho` | 0 | 0.16 |
| BiV ellipsoid | UVC | 4041 | `phi` | 0.054 | 0.22 |
| BiV ellipsoid, finer | UVC | 13330 | `z` | 0.0053 | 0.030 |
| BiV ellipsoid, finer | UVC | 13330 | `rho` | 0.00071 | 0.062 |
| BiV ellipsoid, finer | UVC | 13330 | `phi` | 0.041 | 0.15 |
| LV ellipsoid | UVC (LV-only) | 552 | `z` | 0.00011 | 0.0050 |
| LV ellipsoid | UVC (LV-only) | 552 | `rho` | 0 | 0.23 |
| LV ellipsoid | UVC (LV-only) | 552 | `phi` | 0.00091 | 0.0042 |
| LV ellipsoid, finer | UVC (LV-only) | 3024 | `z` | 2.9e-05 | 0.00053 |
| LV ellipsoid, finer | UVC (LV-only) | 3024 | `rho` | 0.0016 | 0.020 |
| LV ellipsoid, finer | UVC (LV-only) | 3024 | `phi` | 5.9e-10 | 5.9e-10 |

The meshes are cardiac-geometriesx's: the BiV ellipsoid at `char_length` 0.25 (finer: 0.18), the
LV ellipsoid at `psize_ref` 3 (finer: 1.5) and the UK Biobank mean shape with valves (ukb-atlas,
default size). `tv` is 0 or 1 at every node on both meshes.

Cobiveco and CobivecoX agree closely. The larger UVC
differences on the coarse meshes come from discrete choices that the two meshes make differently
and that agree as the mesh is refined:

- **The apex.** On the coarse BiV the hexahedral and the split mesh pick apex points 0.26 apart
  (`z` median 0.046); on the finer BiV they pick the same point (`z` median 0.005).
- **The base rim of ρ.** UVC leaves the base free, also at its rim with the endocardium and the
  epicardium. The split mesh has a Dirichlet node at the centre of every endocardial and
  epicardial facet, half a cell closer to the base than the hexahedral mesh's nearest ones, so on
  a wall a few cells thick the free base nodes differ by up to about 0.2 (the 95th percentile of
  0.23 on the coarse LV, 0.020 on the finer one; away from the base at most 0.04).
- **Single nodes on the other side.** On the coarse BiV a few nodes near the septum fall on the LV
  side on one mesh and on the RV side on the other, where ρ and φ jump.

**Partitions and the UK Biobank mesh.** Every coordinate on every hexahedral mesh is independent
of the partition up to the solvers' tolerance. With direct solves (`petsc_options={"ksp_type":
"preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}`) CobivecoX on the hexahedral UKB
mesh agrees to 2e-10 between one and two ranks. With the default iterative solves (relative
tolerance 1e-10) the Laplace solutions agree to about 3e-9, but near the base, where the cut faces
step around hexahedra, the tangent field used for `rt` turns with that noise: `rt` then differs by
up to about 6e-6 and `ab` by up to a few 1e-3 between partitions. Use direct solves where `ab` must
be reproducible across partitions to round-off.

At the apex itself φ is not defined (it is the angle around the centreline through the apex);
there the two meshes can differ by up to π/4.

The numbers come from `docs/hexahedral_agreement.py` (run serially from the repository root), with
cardiac-coordinates 0.5.0.dev0, cardiac-geometriesx 0.27.0, ukb-atlas 2.4.0 and DOLFINx 0.12.0.
The tests check these values (`tests/test_hexahedral.py`, `AGREEMENT_BOUNDS`) with a margin of 1.5.
