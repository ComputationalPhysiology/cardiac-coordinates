# cardiac-coordinates on hexahedral meshes (piece 3)

Piece 3 of hexahedral support across the cardiac toolchain. The pieces are:

- 0: cardiac-geometries-core 2.3 (released);
- 4: ukb-atlas 2.4 (released);
- 1: cardiac-geometriesx 0.27 (released);
- 2: fenicsx-ldrb (merged);
- 3: cardiac-coordinates (this piece): UVC, Cobiveco and CobivecoX on hexahedra.

## Intent

Ventricular coordinates should work on hexahedral meshes as they do on tetrahedra, so that the toolchain (cardiac-geometriesx `coordinates=`, fenicsx-ldrb `coordinates=`) offers hexahedra without exceptions, and the paper can say so with evidence. Henrik wants native support: the coordinates are computed on the hex mesh with its own Q1 fields, never computed on a tet mesh and transferred back.

## Goals

- `cardiac_coordinates.compute` (`variant` Cobiveco and CobivecoX) and `cardiac_coordinates.uvc.compute` (BiV and LV-only) accept a hexahedral `mesh` with its facet tags and return the same result types as on tetrahedra. The CLI does the same for a hex mesh read from XDMF or io4dolfinx files.
- The Laplace and trajectory solves run in the mesh's own space (Q1 on hexahedra).
- Geometry degree 1 and 2 work, as on tetrahedra; curved cells get straight-sided virtual tets (see Rule 3). One order-2 hex case is tested. My call, as in piece 2: the UKB hex mesh at order 2 with CobivecoX, or the cheapest order-2 hex case that runs a full method.
- Results are the same on every rank and do not depend on the partition. This is the package's existing rule (`parallel.canonical_ids`), and it holds on hexahedra too.
- Tests on hexahedra run in CI, serial and on 2 ranks. They cover the BiV ellipsoid, the LV ellipsoid and a UKB hex mesh from cardiac-geometriesx.
- A docs page says what works on hexahedra and gives the measured agreement with tetrahedra.

## Non-goals

- Reading hex volumes from VTK files with separate surface files (`inputs.from_files` and its `the volume must be tetrahedral` check). Hex meshes come in through `mesh` plus facet tags, or through the CLI's dolfinx readers.
- Mixed meshes (tetrahedra and hexahedra in one mesh), prisms and pyramids.
- MATLAB reference comparisons on hexahedra. Cobiveco and `@uvc` are tet codes, so the existing MATLAB references stay tet-only.
- Lifting cardiac-geometriesx's `coordinates=` refusal on hexahedra (`mesh._check_hex_options`). That is a small follow-up PR in cgx after this is released.
- Paper changes. Those need Henrik's separate approval.

## Anti-goals

- Changing any result on tetrahedra. Tet results must stay bit-for-bit identical, including the MATLAB-reference and pinned-mesh tests.
- Solving on a tet split of the hex mesh and copying the results back.
- Results on hexahedra that change with the number of ranks or the partition.

## What we know (checked 2026-12-23)

The spike used cardiac-coordinates main at 6b019cb, cgx 0.27.0 hex meshes, and the BiV ellipsoid at char_length 0.25 plus the UKB mesh. Its patches were throwaway.

### Already generic

These parts work on hexahedra without changes:

- the Laplace solves (`solvers.laplace`, `fiber_laplace`);
- the transmural and transventricular steps;
- the UVC mesh split (`uvc/split.py`) and the submeshes;
- the P1 dof helpers (`surfaces.vertex_to_dof`, `parallel.canonical_ids`, `regions._cell_mean`);
- the smoothness matrix (`apicobasal._smoothness_matrix`, which assembles the stiffness matrix and the lumped mass);
- the output writers.

### Breaks on hexahedra

**Easy fixes:**

- `solvers._trajectory_forms` uses `ufl.CellVolume` when the geometry has degree 1, and UFL can't do that on hexahedra. Its other branch, which integrates the cell volume, works on hexahedra.
- **Facets as triangles.** These places take every facet as 3 vertices (`reshape(-1, 3)`):
  - `surfaces.facets_surface` and therefore `boundary_surface` and `axes.septal_surface`;
  - `uvc/apicobasal._surface`;
  - `uvc/lv_rotational._facet_geometry`;
  - `uvc/rotational._lv_surface`.

  On hexahedra the facets are quads.

**The design question:**

- **Volume isosurfaces.** `contours.isosurface` is marching tetrahedra and is used for the tm isosurfaces (`apicobasal._contour_surfaces`).
- **Point location and barycentric interpolation in cells:**
  - `apicobasal._locate`, `_sorted_cells` and `_barycentric`;
  - `_point_matrix` and `_extrapolate_scipy`, whose rows are 4 wide;
  - `cobivecox._bary_values`, which is `baryInterpMat`.

**Topology on cells and faces in UVC rotational:**

- `uvc/rotational._sign_change_cells` keys cells as rows of 4 vertices;
- `_single_faces` takes the faces of a tet as its 3-vertex subsets and the edges of a triangle as its 2-vertex subsets.

With the spike's patches (integrated volume, quads split into two triangles), Cobiveco and CobivecoX on hex got as far as `contours.isosurface`, and UVC got as far as `uvc/apicobasal._surface`.

## Approaches

The volume operations need a decision. The other fixes are mechanical.

- **A. Split each hex into 24 virtual tets inside the geometric volume algorithms only.** This was picked. The fields stay native Q1 on the hex mesh. Only the isosurface, point location and barycentric interpolation code sees each hex as 24 tetrahedra: one per face and face edge, with corners at the 2 edge vertices, the face centre and the cell centre. This is the split piece 2's tests use (`fenicsx-ldrb/tests/hexsplit.py`), and it is conforming: neighbouring hexes share the face centre, so they share the triangles of their common face.
  - A Q1 field at a face or cell centre is exactly the mean of the corner values, so the existing marching-tets and barycentric code runs unchanged on the virtual tets.
  - Cost: inside a hex, the contour is piecewise linear on 24 tets instead of trilinear, which is the same order of accuracy. The isosurfaces also have more triangles.
- **B. 5–6 tets per hex from its own corners.** Rejected. No choice of face diagonals is conforming on every hex mesh, so isosurfaces can crack, and A would still be needed as the fallback.
- **C. Fully trilinear.** Rejected. Marching cubes would need 256 cases and a rule for ambiguous faces, and point location would need Newton inversion of the trilinear map. That is much more new code that has to be watertight and partition-independent, and the isosurface is still piecewise linear.
- **Solve on a tet split and transfer back.** Ruled out by Henrik's native requirement.

## Design

Each algorithm that assumes simplices follows one of three rules, depending on what it does with the cells.

### Rule 1: topology uses the real cells and facets

Set operations keep the real cells (8 vertices) and facets (quads, 4 vertices). That covers:

- the boundary faces of a set of cells;
- the boundary edges of a set of faces;
- the class of a face as the lowest class of its vertices;
- point-connected components;
- the cells where a field changes sign.

`uvc/rotational`:

- `_sign_change_cells` keys hex cells as sorted rows of 8 canonical ids.
- `_single_faces` takes the faces and edges of hexahedra and quads from the reference cell's faces and edges. For tets and triangles it keeps the k-subsets.
- `_lv_surface` returns quads.

This keeps `@uvc`'s definitions meaningful. A face's class is the lowest class of its vertices, and splitting a quad into triangles first would change which faces get which class.

### Rule 2: surface geometry splits each quad into two triangles

Areas, normals, centres of area, isolines on surfaces and the fast-marching geodesics need triangles. Each quad is split along the diagonal through its vertex with the smallest canonical id. dolfinx lists a quad's vertices as (0, 1, 3, 2) in cyclic order. The choice depends only on the vertices, so every rank and every partition splits a quad the same way. The same `Surface` type is returned, with `triangles` (m, 3). This applies to:

- `facets_surface`;
- `uvc/apicobasal._surface`;
- `uvc/lv_rotational._facet_geometry`, where a quad's area and centre are the sums over its two triangles.

The graph steps on surfaces use the edges of the split surface, diagonals included. These are the shortest paths along surface edges in `bridges` and the edges of `axes.epicardial_septal_curve`. My call: they are geometric uses of the surface, and a diagonal is as valid a path as the sides of a quad.

### Rule 3: volume geometry uses the 24 virtual tets

A new module (my proposal: `cardiac_coordinates/virtual.py`) builds the virtual tet mesh of the local owned cells:

- **Points:** the vertex coordinates, plus one face centre per hex face and one cell centre per hex. Each centre is the mean of its corners' coordinates.
  - This gives straight-sided virtual tets on curved (order 2) meshes too, as the tet code already uses straight tets there.
  - Sums are taken in a fixed order (corners sorted by canonical id), so a centre shared by two ranks is the same to the bit.
- **Tets:** (k, 4) indices into the points.
- **Keys:** a partition-independent integer key per point, so pieces from different ranks merge with `contours.merge`. Vertices keep their canonical id. Face centres are keyed by the sorted canonical ids of their 4 corners, and cell centres by those of their 8 corners. Each is mapped to an integer in one global, partition-independent numbering above the vertex ids.
- **Averaging:** a sparse map from the vertex values to the point values: identity on vertices, the corner mean at centres. Point values are taken in the same fixed order as the coordinates.

On a tet mesh the module returns the dofmap, the canonical ids and an identity map, with no extra points. Every tet code path then gets the same arrays as today, which keeps tet results bit-identical.

Users of the virtual mesh:

- **`apicobasal._contour_surfaces`:** runs `contours.isosurface` on the virtual mesh. The fields interpolated at the cut points (`values_global`) are extended to the virtual keys with the same averaging. `contours.isosurface` itself is unchanged.
- **`apicobasal._locate`:**
  - Candidate cells still come from the real cells' bounding-box tree.
  - A point is inside a hex if it is inside one of its virtual tets (barycentric ≥ -`BARY_TOL`).
  - Ties between cells, the nearest-cell fallback and the cross-rank choice are decided on the real hex, by its centroid (corners sorted by coordinates, as `_sorted_cells` does now).
  - Its 4 barycentric weights on the virtual tet are expanded through the averaging to weights on the hex's 8 corners. Weights on the same corner are summed, and the sum stays 1.
  - The nearest-cell fallback extrapolates with the virtual tet of that hex whose centroid is nearest the point.
- **`_point_matrix` and `_extrapolate_scipy`:** take rows as wide as the cell (4 or 8).
- **`cobivecox._bary_values`:** the same location and expansion on the submesh, with the same tie rule.

### Trajectory solve

`solvers._trajectory_forms` uses `ufl.CellVolume` only on affine simplices (degree 1 and a simplex cell). Every other mesh takes the integrated volume branch.

### Inputs and the CLI

- `inputs` and the CLI accept hexahedral meshes from the dolfinx readers. The facet tags and marker names work as for tets.
- `inputs.from_files` stays tet-only.
- Errors on unsupported cells must name the cell type: prisms, pyramids and mixed meshes.

## Validation

### Exact tests of the virtual split

These are unit tests on small hex meshes:

- The virtual tets fill each hex exactly: their volumes sum to the hex volume, with planar faces.
- They are conforming: every interior virtual triangle is shared by exactly 2 virtual tets.
- An isosurface of a Q1 field on the virtual mesh is the same set of triangles as the isosurface on the tet mesh made from the virtual split. Points are compared after canonical ordering, with the P1 field taking the same nodal values.
- Point location and the expanded weights reproduce a Q1 field that is linear in x exactly.
- Keys and results are the same on 1 and 2 ranks.

### Same-domain agreement

This is the method from piece 2, which compares on the same domain node by node:

1. Each test hex mesh is also split into its 24-tet mesh, built from the same virtual split. That mesh shares every hex node.
2. The coordinates computed on the hex mesh (Q1) are compared with those computed on the split tet mesh (P1) at the hex nodes. The rotational coordinates are compared as angles on the circle.
3. The bounds are set from a measurement run in the plan, with margin, as `AGREEMENT_BOUNDS` was in piece 2.

The cases are:

| Mesh | Methods |
|---|---|
| cgx BiV ellipsoid, hex | Cobiveco and UVC BiV |
| cgx LV ellipsoid, hex | UVC LV-only |
| cgx UKB mesh with valves, hex | CobivecoX |

### Unchanged on tets

The whole existing suite passes unchanged on tetrahedra, serial and on 2 ranks. That includes the MATLAB references and pinned meshes.

### Partition independence on hexahedra

The hex results agree on 1 and 2 ranks, with the same tolerances as the existing tet partition tests.

## Constraints

- Test extras floor cardiac-geometriesx >= 0.27.0 (hex meshes) and ukb-atlas >= 2.4.0.
- DOLFINx 0.12. CI runs serial and `mpirun -n 2`. Slow hex cases are marked `slow` as the existing big cases are.
- Tetrahedra stay the default everywhere. Hexahedra enter only through the mesh the user passes.
- Never apt-install packages that pull in OpenMPI in the dev container.

## Left to the builder

- The module and function names of the virtual split. `virtual.py` is my proposal.
- How the global numbering of centre keys is built: one allgather of the sorted corner tuples, or another partition-independent scheme.
- Which mesh sizes the hex tests use, kept fast enough for CI, and the measured bounds.
- The docs page (`docs/hexahedral.md` plus a table of agreement numbers, as in fenicsx-ldrb), and a README line.
- Whether the hex BiV for UVC needs a finer mesh: UVC needs more than one cell across the septum, as `biv_flat` shows for tets.
