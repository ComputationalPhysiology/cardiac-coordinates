# Differences from Cobiveco and CobivecoX

This package ports the Cobiveco MATLAB code at tag v1.1.1 (<https://github.com/KIT-IBT/Cobiveco>),
which produced the CobivecoX reference data. Where the code and the papers (Schuler et al. 2021,
Pankewitz et al. 2024) disagree, **the code wins**. This page records each such disagreement
(first part) and each deliberate deviation of this port from the code (second part), so that none
of our choices is presented as the authors'.

## Summary

- **No remeshing.** Every internal boundary (septum, ridge, the CobivecoX ventricles' septum and
  ridge) is a staircase of mesh facets instead of a remeshed isosurface. Several rules below exist
  only because of this (the split of the septal curve at the apex, ridge pockets, the apex cluster,
  the trajectory regularisation).
- **`BASE` optional for CobivecoX.** Meshes without `BASE` (UK Biobank) run; `EPI` then covers the
  whole epicardium ([CobivecoX without BASE](#cobivecox-without-base-ukb-meshes)).
- **Solvers.** PETSc instead of MATLAB's `pcg`/`minres`: CG + GAMG for the Laplace problems (one
  direct retry on failure), MUMPS LU for the trajectory distances ([Solvers](#solvers)).
- **Partition independence.** Ties are broken by exact coordinates or global indices, so results do
  not depend on the number of MPI ranks; serial results change only at exact ties
  ([Ties](#ties-and-partition-independence)).
- **Bridge ratios clipped.** CobivecoX bridge `rt` and `ab` stay in [1, 1.5]; the largest change is
  recorded in `options["bridge_clipped"]`
  ([CobivecoX coordinates](#cobivecox-coordinates-computerotationalbridgesm-computeapicobasalbridgesm-computerotationalventriclesm-computeapicobasalventriclesm)).
- **Regions.** Zhong's RV regions with the cardiac-geometriesx tags, not the authors' AHA-like RV
  regions; per cell, with the level ends of the authors' script ([Regions](#regions)).
- **Files.** One VTKHDF file per result, with the metadata in an HDF5 group next to the VTKHDF data
  ([Files](#files)).
- **UVC.** The paper (Bayer 2018) over Cobiveco's `@uvc` for z (one front), the junction split (two
  large pieces) and ρ at the apex vertex; `@uvc` kept for the rest ([UVC](#uvc)). A mesh of the left
  ventricle alone has an LV-only UVC that is this package's own definition, with no paper or code
  ([LV-only UVC](#lv-only-uvc)).

## The code vs the papers and comments

- `tv` is 0 on the LV and 1 on the RV in the code and the reference data; the 2021 paper's Eq. 10
  says the opposite. The port follows the code.
- `rt` on the ventricles: `computeRotationalVentricles.m` scales the free walls to [0, 2/3] and the
  septum to [2/3, 1] for both variants, and the reference data agrees. The CobivecoX paper's
  [0, 4/7] / [4/7, 6/7] is not what the code does.
- On the intervalvular bridges the code puts the inflow-outflow coordinate into `rt`, scaled to
  [1, 1.5] (`computeRotationalBridges.m`); there is no separate field, and `ab` reaches about 1.5
  there. The port adds the field `bridge` (0 ventricles, 1 LV bridge, 2 RV bridge), because
  `rtSin`/`rtCos` alone cannot tell a bridge from the free wall.
- `computeTransmural.m` (CobivecoX): the comment says the basal part of the epicardium is excluded from
  the ridge Laplace, but `idsEpiNoBase = setdiff(idsEpi, idsSept)` and `idsEpi` already holds classes 1|2
  (EPI and BASE). The ridge Laplace therefore has the same zero set as the transmural Laplace (EPI and
  BASE for CobivecoX, EPI for Cobiveco, minus the septal vertices); this port follows the code.
- Cobiveco gives each surface vertex one class (base 1, epi 2, LV 3, RV 4), so a rim vertex shared by
  BASE or EPI and an endocardium is epicardial; this port removes such vertices from the endocardial set.

## This port vs the code

### No remeshing

The code remeshes with mmg along the 0.5 isosurface of the transventricular Laplace solution
(`prepareMesh1.m`, `m1`) and of the ridge Laplace solution (`prepareMesh2.m`, `m2`); CobivecoX
remeshes its ventricular part twice more (`m1Ventricles`, `m2Ventricles`). Every later step runs on
the remeshed meshes, and the results are interpolated back to the input mesh (`baryInterpMat`).

This port solves everything on the input mesh (author's decision). A cell is on one side of an
internal boundary when the mean of the solution over its vertices is at least 0.5, and the boundary
is the set of vertices shared by a cell on each side: a staircase, the rule the code applies to its
remeshed mesh. The boundary therefore sits up to half a cell from the exact isosurface. In return
there is no external remesher, every step runs in parallel, and every solution lives on the user's
mesh. On the ten reference cases the errors do not concentrate at the internal boundaries
([Reference comparison](reference.md)). The bridge cut is a staircase in the code too.

### Solvers

- Laplace problems and the apicobasal extrapolation: CG + GAMG, `ksp_rtol` 1e-10,
  `ksp_error_if_not_converged` (fenicsx-ldrb 0.5.0's defaults, copied), instead of MATLAB's `pcg`
  with `ichol`. The Dirichlet values are set exactly after every solve.
- Retry (author's decision, 2026-11-30): when the caller passed no `petsc_options` and a default
  CG + GAMG solve fails on any rank (a PETSc error or a negative convergence reason), the same system
  is solved once more with MUMPS LU, and a warning is logged on rank 0. Serially on CHD0033401, CG +
  GAMG stops on the ventricles' ridge Laplace problem ("indefinite preconditioner"). Options passed by
  the caller are never retried.
- Trajectory distances (author's decision, 2026-11-30): MUMPS LU by default
  (`solvers.default_trajectory_petsc_options`, overridable with `trajectory_petsc_options`), instead
  of MATLAB's `minres` with incomplete Cholesky. On the CobivecoX ventricles CG + GAMG broke down on
  CHD0033401, and on CHD0017001 it left `rt` differences of about 1e-2 between 1 and 2 ranks at
  about 30 cut-face vertices; with MUMPS the results agree on 1, 2 and 4 ranks to round-off. See
  also the regularisation under the rotational coordinate below.
- A solve whose KSP convergence reason is negative raises `RuntimeError`, also when the caller's
  options do not set `ksp_error_if_not_converged` (PETSc raises for that option only once per
  process).
- The apicobasal extrapolation is warm-started from the previous solution (as MATLAB's `pcg`),
  except with `ksp_type: preonly` (a direct solve), which refuses an initial guess and is then
  started from zero.

### Ties and partition independence

MATLAB runs serially and breaks ties by its point order. Here an owner and a ghost of the same
vertex must reach the same decision, and the result must not depend on the partition, so:

- Nearest-point queries (`parallel.nearest`) treat distances within a relative `TIE_RTOL` = 1e-9 of
  the nearest one as ties and give them to the first point in a canonical (coordinate) order. They
  are made for the owned vertices and the answers sent to the ghosts: ghost coordinates can differ
  from the owner's in the last bits, so points are identified by global index, not by coordinates.
- Per-vertex flags (septal vertex, ridge vertex, side of a cut) are or-reduced over all ranks that
  hold the vertex.
- Surface and curve data (septal surface, curves, contour lines) are gathered and put in a canonical
  order before any geometric step; the apex cluster, the ridge pockets and the bridge paths work on
  global indices.
- Minima with ties (the apex point of each `tm` contour part: `abLaplace` within 1e-6) go to the
  point nearest `HeartAxes.apex`; sorting by `abLaplace` orders values within 1e-6 of each other by
  their coordinates; a point in no cell goes to the cell with the nearest centroid, ties to the
  lexicographically smallest centroid.
- The midpoint values of `regions` are means of the vertex values summed in sorted order, so a cell
  gets the same value on every rank.
- The apicobasal step keys and orients its contour edges by canonical vertex ids (the order of the
  exact coordinates), not by global dof numbers, and sums exactly (`parallel.exact_sum`, also for the
  mean edge length), so given the same inputs it does not depend on the partition. The cut points are
  interpolated from the end with the smaller id, which moves serial `ab` in the last bits only.

Serial results change only at exact ties. Each rule is described with its step below.

### Files

`save` writes one file (VTKHDF by default, which ParaView opens) with the mesh, the facet tags,
optionally the regions, every coordinate and Laplace solution, and the metadata (variant, version,
markers, options, axes, valve centres). io4dolfinx 2.2.0's VTKHDF backend cannot write attributes, so
the metadata goes into an HDF5 group `/cardiac_coordinates` in the same file, written with
io4dolfinx's h5py backend outside the `/VTKHDF` group; ParaView and VTK still read the file. The
metadata is stored as JSON, so options given as tuples come back as lists, and non-string keys as
strings. Regions read back by `load` cover the ghost cells as well; `regions()` returns the owned
cells only.

### Input surfaces (`prepareMesh0.m`)

- MATLAB maps vertex classes from the surface files (or the `.vtp` point array `class`) to the volume
  surface by nearest point. This port labels facets: a boundary facet takes the surface file with a triangle
  on its three vertices. Cobiveco's own examples (e.g. `geo2`) split the boundary vertices into classes, one
  file per class, so rim facets with vertices of two classes are in no file; such a facet takes the class of
  most of its vertices (three different classes: the first in LV_ENDO, RV_ENDO, EPI, BASE order), used only
  when each of its vertices lies on exactly one surface file. `geo1` (classes in `heart.vtp`) is read in the
  tests by writing one surface file per class first.

### Heart axes and apex (`computeHeartAxesAndApex.m`)

- Septal surface: MATLAB takes the faces of `m1` tetrahedra with exactly three septal vertices
  (an exact isosurface after remeshing, each face once per adjacent tetrahedron). This port takes
  each facet between an LV and an RV cell once (the staircase of `Septum.rv_cells`).
- Epicardial septal curve: MATLAB keeps the edges of surface triangles with exactly two curve
  vertices (on an exact isosurface no triangle has three). On the staircase, epicardial triangles
  with three curve vertices occur; dropping them can disconnect the curve, so this port keeps every
  EPI triangle edge whose two vertices are on the curve. As in MATLAB (`idsEpi`: class 2 only),
  BASE triangles are not used: they would close the curve across the base into a loop (for meshes
  without BASE see "CobivecoX without BASE" below).
- Split of the septal curve at the apex (consequence of no remeshing): the staircase curve is a band
  two or more vertices wide, so removing the apex's cells (MATLAB) leaves it connected (6 of the 10
  reference cases). This port removes the curve vertices within k·h of the apex (h the mean edge
  length), k = 1, 1.25, ..., 6, stopping at the first k that leaves at least two connected
  components; the two largest (by edge count) are the parts, with MATLAB's swap rule. Every other
  vertex (in the ball, the apex included, or in a smaller component) joins the part of its nearest
  part vertex, so `septal_curve_ant` and `septal_curve_post` together hold every curve point (MATLAB
  leaves the apex out). k = 1 suffices on all 10 reference cases.
- `leftRightAx` is not renormalised after orthogonalisation in MATLAB. The centre and `R` are
  computed with the unnormalised vector as MATLAB does; `HeartAxes.left_right` and `ant_post` are
  returned as unit vectors.
- Guards MATLAB lacks: `sign(0)` keeps the orientation (MATLAB would zero the vector), `acos`
  arguments are clipped to [-1, 1], and `makehgtform('axisrotate')` with a zero axis (long axis
  exactly along z) gives the identity or a half-turn instead of NaN. MATLAB's unsigned `acos` in the
  final z-rotation of `R` is kept, so `R` maps `-left_right` to +x only when its rotated y-component
  is non-negative.
- `fminsearch` is `scipy.optimize.minimize(method="Nelder-Mead")` with the same initial simplex
  (5 % / 0.00025), coefficients and tolerances (1e-4); results agree to the tolerance.

### Rotational coordinate (`computeRotational.m`, ridge part of `prepareMesh2.m`)

- Septal volume and ridge (consequence of no remeshing): Cobiveco remeshes along the 0.5 isosurface of
  the ridge Laplace solution (`m2`, mmg class 2 = ridge > 0.5 = septal volume, `ucl(1)`). This port puts a
  cell in the septal volume when the mean of the ridge Laplace solution over its vertices is at least 0.5;
  the ridge vertices are those shared by a septal-volume and a free-wall cell (a staircase, or-reduced over
  ranks). They are split into anterior and posterior by the nearest point of the split epicardial septal
  curve (`knnsearch` onto `[septCurveAnt; septCurvePost]`), as in MATLAB.
- Pockets (consequence of no remeshing): a connected part (through shared vertices) of the free wall
  without anterior or without posterior ridge vertices leaves one trajectory distance without any Dirichlet
  value, a singular system that no regularisation fixes. On CHD9100701 (run as Cobiveco) the staircase free
  wall has such a pocket: 969 LV vertices at the base, touching only anterior ridge vertices. MATLAB would
  solve the singular system with `minres` and return arbitrary values there. This port moves such free-wall
  pockets into the septal volume, then septal-volume pockets into the free wall, and recomputes the ridge.
  `Rotational.septal_volume_cells` is the set after this step. The search is a vertex flood fill with an
  or-reduction per step, so it does not depend on the partition.
- Apex of the apicobasal Laplace solution: MATLAB's `idsApex` (anterior ridge vertices of cells holding
  both an anterior and a posterior ridge vertex) is computed as in MATLAB, then BASE vertices are removed and
  only the cluster (candidates linked through cells holding two of them) nearest `HeartAxes.apex` is kept.
  Reason (consequence of no remeshing): on the staircase ridge, anterior and posterior ridge vertices also
  meet far from the apex. On all ten CobivecoX cases run as Cobiveco, the raw rule gave 20 to 26 zero
  vertices, some 78 to 105 mm from the apex at or on BASE, i.e. stray zeros of the Laplace problem at the
  base. The clustering is done on gathered global indices, so it does not depend on the partition. If no
  candidate remains, the ridge vertex (not on BASE) nearest to `HeartAxes.apex` is used (MATLAB would solve
  without a zero value).
- Flipped transmural field: MATLAB negates the nodal `tm` on the vertices of the RV cells of `m1` and
  interpolates it to `m2`. Here `grad tm` is negated per cell, in the cells of `Septum.rv_cells`
  (`solvers.normalized_gradient(..., cell_sign=...)`), before the nearest-cell fallback for degenerate cells,
  which then borrows an already flipped vector. A nodal flip gives the same field only where every vertex
  shared by an LV and an RV cell has `tm = 0`. That holds for Cobiveco, but not always for CobivecoX, whose
  septum is derived again on the ventricle submesh while `tm` is the whole mesh's: on the UKB mean mesh at
  3 mm, 7 of 535 shared vertices have `tm` between 0.54 and 1, and a nodal flip pointed the tangent the wrong
  way in 37 cells around them. The per-cell flip changes the CobivecoX `rt` near those vertices (23 of 9900
  vertices by more than 0.01, within about 11 mm) and, through the `rt` isolines it is built on, `ab` by up
  to 0.06; Cobiveco is unchanged bit for bit. No interpolation between meshes is needed.
- Trajectory distances (consequence of no remeshing): on the staircase, a group of ridge vertices where the
  trajectories leave a cell set can be touched by fewer cells than it has vertices, so the least-squares
  system `sum (T . grad d - 1)^2` is singular (exact null vectors supported on the outflow ridge). MATLAB's
  `minres` with incomplete Cholesky tolerates such a system; PETSc CG with GAMG stops (indefinite matrix).
  This port adds `1e-8 * sum_cells |grad d|^2` (the same 1/volume weights, so scale-free;
  `rotational.TRAJECTORY_REGULARIZATION`), which gives those vertices the smooth continuation of their
  neighbours (the limit eps -> 0 is the least-squares solution with the smallest Dirichlet energy; an
  unregularised direct solve returns arbitrary null components instead). On the BiV ellipsoids, rt with
  eps = 1e-8 differs from eps = 1e-12 (direct solver) by at most 7e-6 (coarse) and 6e-7 (fine), median
  7e-9 and 6e-9.
- Ratio clipping: MATLAB clips only the final `rt` to [0, 1], so a ratio `d_post / (d_ant + d_post)` slightly
  above 1 in the septal volume gives `rt` slightly below 2/3 (3 vertices on the coarse BiV ellipsoid, rt
  0.660-0.666). This port clips the ratio to [0, 1] in each cell set, so the free wall stays in [0, 2/3] and
  the septal volume in [2/3, 1]. As in MATLAB, 0/0 gives `rt = 0`.
- Nearest-point queries (the anterior/posterior split of the ridge, the labels copied to epicardial
  septal-volume vertices) are made for the owned vertices and sent to the ghosts, and exact ties go to the
  first point (MATLAB `knnsearch`: the first of equally near points; anterior before posterior). Ghost
  coordinates can differ from the owner's in the last bits, and the reference meshes are nearly regular, so
  without this an owner and a ghost could disagree on a ridge label, which makes the Dirichlet set
  inconsistent and the parallel trajectory solve fail (found in the CobivecoX step; serial results change
  only at exact ties).
- `rt` on the input mesh is returned directly (P1). MATLAB computes `rt` on `m2`, interpolates `rtSin` and
  `rtCos` to `m0` and recovers `rt = atan2(rtSin, rtCos) / 2 pi`; with no remeshing there is no
  interpolation step, so `rtSin = sin(2 pi rt)` and `rtCos = cos(2 pi rt)` exactly.

### Apicobasal coordinate (`computeApicobasal.m`, `secant.m`, `baryInterpMat.m`)

- One mesh: MATLAB contours `tm` on `m1` and interpolates `abLaplace`, `rtSin`, `rtCos` from `m2` to the
  contour points (`Mcs`). Here all fields live on the same P1 space and are interpolated along the cut edges
  of the isosurface like the coordinates.
- VTK filters: the contour, connectivity and threshold filters are replaced by `contours.isosurface` (each
  rank contours its owned cells, merged by edge keys made of canonical vertex ids, the order of the exact
  coordinates, so that the points and their order do not depend on the partition), `contours.connected_components` (per tm value)
  and `contours.isolines`. Cutting the lines within `3 * meanEdgLen` of the apex point keeps the runs of
  consecutive kept points with at least two points (`vtkThreshold` keeps a line cell only when both end
  points pass); a closed loop wraps around.
- Ties: `min(abLaplace)` picks the apex point of each contour surface part. abLaplace is exactly 0 on every
  apex vertex of the Laplace problem, and these can be spread out (on CHD0017001 two of them lie at the base,
  see the rotational section); MATLAB takes the first index. Here ties (within 1e-6) go to the point nearest
  `HeartAxes.apex`. Sorting the line points by abLaplace (`sortInd`) orders values within 1e-6 of each other
  (chained) by their coordinates, so that the order does not depend on the dof numbering (two distinct points
  can carry the same abLaplace up to solver noise, and swapping them changes the chord lengths).
- Smoothing spline: MATLAB's `spaps(d, P', tol, w)` (Curve Fitting Toolbox) is replaced by the same
  cubic smoothing spline (objective `sum w |P - s(d)|^2 + lam int |s''|^2`), computed with Reinsch's
  banded algorithm (Green & Silverman, ch. 2; `apicobasal._reinsch`), with `lam` found by root
  finding (Brent, in log10 lam to 1e-6) so that the error equals `tol = numel(d) * splineMisfit^2`,
  as `spaps` does. (scipy's `make_smoothing_spline` solves the same problem, but loses about 3e-3
  of the line length when the knots cluster, which made `ab` depend on the partition.) Lengths
  are normalised by the line length first, so the result is scale-free. If even the straight line
  meets the tolerance, that line (the weighted least-squares fit, the spline's limit at large
  `lam`) is used. Lines with fewer than five points after removing duplicates (none seen) are
  interpolated linearly instead.
- Point evaluation `M` (`baryInterpMat`): of the cells holding a curve point (bounding-box tree candidates,
  then barycentric coordinates of the P1 vertices >= -1e-10) over all ranks, the one with the
  lexicographically smallest centroid takes it. Points in no cell take the cell with the nearest centroid
  over all ranks (ties: the smallest centroid) and its extrapolating barycentric coordinates, as MATLAB.
  Centroids and barycentric coordinates are computed from the exact coordinates with each cell's vertices in
  sorted order, and the sums that feed the spline misfit and the lambda search are exact, so the step does
  not depend on the partition (see [Parallel runs](method.md#parallel-runs)).
- Smoothness operator: `L = massMat \ cotmatrix` with gptoolbox's Voronoi mass matrix. Here the mass is the
  row-sum lumped P1 mass (cell volume / 4 per vertex) and the stiffness is the P1 stiffness matrix (equal to
  `-cotmatrix`); `L'L = K diag(1/m^2) K` is formed with PETSc `matMult`.
- Initial lambda: MATLAB `1.58 * hwhm^3.57` (an empirical fit, in millimetres) times
  `numel(abSmoothCl)/numel(ab)`, with `hwhm = mean(abLength)/100`. `lambda L'L` must not change under
  scaling of the mesh (`L'L` scales as length^-4), so this port uses `1.58 * hwhm^4`, which is larger by the
  factor `hwhm^0.43` (in millimetres). When the secant search converges, only its start changes and the
  root (the lambda meeting the misfit target) is the same: this is the case on the flat-base examples
  `geo1`/`geo2` (hwhm 1.12 and 1.09 mm, factor 1.05 and 1.04). When it does not converge, the initial
  lambda is the result, and the exponent changes the final `ab`. This happens on the BiV ellipsoids and on
  all ten CobivecoX cases run as Cobiveco, where the measured hwhm is 1.98 to 4.17 mm (mean curve lengths
  198 to 417 mm, inflated by the zigzag curves near the base, see below), so lambda is 1.34 to 1.85 times
  MATLAB's there. The formula is kept pending the author's decision (Task 12 go/no-go).
- Solver: MATLAB `pcg` with `ichol` (tol 1e-8, maxit 3000) warm-started from the previous solution; here
  PETSc with the package defaults (CG + GAMG, rtol 1e-10) or `petsc_options`, also warm-started. A
  non-positive lambda from the secant raises, which (as an `ichol` failure in MATLAB would) falls back to the
  initial lambda with a warning (MATLAB `catch`).
- When the secant cannot reach the target: if the misfit at the curve points is above
  `ab_extrap_smooth / 100` even for small lambda (the curves disagree more than that), the secant steps to a
  negative lambda and the initial lambda is used (MATLAB does the same through its `catch`). This happens on
  the coarse BiV ellipsoids (misfit floor about 0.8 %: P1 cannot follow ten contour surfaces through a wall
  two cells thick). On the authors' own flat-base examples `geo1` and `geo2` the search converges in three
  secant steps to the target 0.25 % (slow test `test_ab_cobiveco_examples`).
- CobivecoX cases run as Cobiveco (information only, not a difference in the code): MATLAB's contour-line
  filter (`abLaplaceMinThresh = min + 2 * (median - min)` over all runs) assumes that most runs start near
  the apex. On these meshes, more than half of the rtSin/rtCos isoline runs are short pieces within a few
  edge lengths of BASE (e.g. 2909 of 4765 isolines on CHD0033401, in wall parts one cell thick), so the
  threshold exceeds 1 and the filter keeps every run that reaches 0.99. The misfit floor is then 7 to 18 %
  and lambda falls back to its initial value. The port keeps the MATLAB rule. The reference `ab` of these
  cases is CobivecoX (measured to the valves and bridges), so it is compared in the CobivecoX step only.

### CobivecoX bridges (`createGraphandSplitMesh.m`, `defineBridgesShortestPath.m`, `SplitMesh.m`)

- v1.1.1 vs master: the cut is a fixed `rangesearch` radius of 1.0 (mm) around the fitted surfaces.
  `bridgeCutDistancePercentile` (75) exists only on master (after the reference data was made) and is
  not used here. The plan's mention of it is superseded by the v1.1.1 code.
- No remeshing is needed: at v1.1.1, `SplitMesh.m` thresholds the original cells (`RegionIdVentricle`),
  so the staircase cut is the code's own. The only mmg call (`m1remesh`, the 0.5 level set of
  `ridgeLaplace`) defines `idsSept`: the classes of the remeshed cells are averaged to points, and the
  points with class 2 (ridge > 0.5) are kept. In the remeshed mesh every cell around an original vertex
  with ridge > 0.5 lies on the > 0.5 side, so the set is the point-wise `ridge_laplace > 0.5`, which this
  port uses. An earlier cell-mean rule (all cells of the vertex with mean ridge >= 0.5) was further from
  MATLAB: point Jaccard on CHD0017001 was 0.978 with it and 0.981 with the point-wise rule.
- Labels: MATLAB `RegionIdVentricle` is 1 for the RV bridge and 2 for the LV bridge. `Bridges.cell_label`
  uses 1 for the LV and 2 for the RV (as the `bridge` output field). As in MATLAB, the LV cut overwrites.
  MATLAB's point labels (where CobivecoX takes the bridge values, `ab > 1`) are
  `boundary_dofs["lv_bridge"/"rv_bridge"]`. The other vertices of bridge cells are interface vertices.
- Absolute lengths (scale-free): the code's millimetre constants (cut radius 1.0, `findPointInGraph`
  box 0.1 + 0.2 per try) are multiplied by h / 1.275. h is the mean edge length, and 1.275 mm is the h of
  the reference meshes (1.27 to 1.29 on all ten).
- `findPointInGraph`: MATLAB takes the first matching vertex in its surface order. Here the port takes
  the nearest match in the box. The growing tolerance is shared between the two points, as in MATLAB.
- `fit(..., 'cubicinterp')` (Curve Fitting Toolbox, a triangle-based cubic on scattered data) is
  replaced by a Clough-Tocher interpolant whose vertex gradients are the area-weighted mean triangle
  normals (local, after Watson 1994, as MATLAB's triangle-based cubic). scipy's default global gradient
  estimate (minimum curvature) overshoots on the thin triangles of a path ribbon. On CHD0017001 the
  surface then cuts RV tissue up to 12 mm from the path points: point Jaccard with the reference was
  0.88 on CHD0017001 and CHD9100701, against 0.94 to 0.99 with local gradients over all ten cases. The
  exact MATLAB gradient estimate is not documented. Duplicated (x, y) are averaged, as `fit` does.
- Connected parts: MATLAB takes `vtkConnectivityFilter` region 0 (the part holding the first cell) as
  the ventricle when it is larger than region 1, and otherwise only region 0 as the bridge. Here the
  largest part is the ventricle and all others are cut off. The two rules agree when the first cell is
  in the largest part. If the band cuts nothing, MATLAB fails on `GC(2)`; here a `ValueError` is raised.
- Like the code, the cut surface `z = f(x, y)` depends on the orientation of the mesh coordinates (not
  rotation invariant).
- `planes` (mean point and least principal direction of each set of fitted points) is information only.
  MATLAB computes plane normals (`pc1(1,:)`, a row of the coefficient matrix) but does not use them.
- Per ventricle: `split_bridge` makes one cut (LV: MV and AV only; RV: TV and PV only), with the
  ventricle indicator, septal volume and epicardial set as inputs, so it also runs on an LV-only mesh
  (UVC's LV bridge). `split_bridges` makes both cuts on the same gathered data in MATLAB's order and is
  unchanged by this (cell labels, point labels, valve geometry and planes bit for bit on the ten cases,
  2026-12-02). A single cut's `interface` is the bridge's cells against all other cells; `split_bridges`'
  `lv_interface`/`rv_interface` are against the ventricles' cells (they differ only where the two bridges
  touch).

### CobivecoX coordinates (`computeRotationalBridges.m`, `computeApicobasalBridges.m`, `computeRotationalVentricles.m`, `computeApicobasalVentricles.m`)

- No remeshing: MATLAB remeshes the ventricular cells twice (`m1Ventricles` along the 0.5 level set of a
  transventricular Laplace solution on the ventricles, `m2Ventricles` along the ridge Laplace solution) and
  interpolates between the meshes (`baryInterpMat`). This port solves the same problems on the ventricular
  cells of the input mesh (a dolfinx submesh) and splits by the cell mean >= 0.5 (staircases, as for the
  Cobiveco septum and ridge). The bridges are not remeshed in MATLAB either.
- The core of `rotational` and `apicobasal` is exposed as `rotational.rotational_on` and
  `apicobasal.apicobasal_on` (boundary dofs and fields on any P1 space); the Cobiveco functions call them
  with BASE/EPI, the CobivecoX ventricles with their own sets. No change of behaviour.
- Bridge classes: `mapSurfaceClassesOnToBridge(bridge, OT, IT, Fw, Septum)` gives class 1 to the outflow
  valve (AV/PV), 2 to the inflow valve (MV/TV), 3 to the cut face MATLAB names `Fw` and 4 to `Septum`.
  `computeRotationalBridges.m` then calls class 3 `idsBoundarySept` and class 1 `idsBoundaryTv` (the names
  are swapped; the code wins): `abLaplace` is 0 on class 3 and 1 on class 4, `rtLaplace` 0 on the outflow
  and 1 on the inflow valve, `rt = 1 + (1 - ratio)/2` is 1.5 at the outflow valve, and `ab = 1 + ratio/2`
  is 1 on class 3. Neither is clipped; the ratio 0/0 (no such vertex seen) gives 0 here, NaN in MATLAB.
- Interface components beyond the two largest: the vertices shared by a bridge's cells and ventricular
  cells can form more than two connected parts (small islands besides the two cut faces). Only the two
  largest are cut faces; the others are dropped from the ventricles' cut faces too (no `ab` = 1
  condition, no class 9 or 10; off the input surface they still take the class of the nearest
  input-surface vertex). This is consistent with MATLAB's rule of keeping the two largest parts
  (`createBoundarySurfacesAB.m`).
- Bridge boundaries: MATLAB finds the cut faces by nearest-point searches between the bridge and ventricle
  surfaces and keeps the two largest connected parts. Here the cut face of a bridge is the set of vertices
  shared by its cells and ventricular cells (exact, no search), split into parts connected through the
  bridge's cells; the two largest are kept, and the one further along `left_right` towards the septum
  (`+left_right` for the LV, `-left_right` for the RV) is class 4, as in `createBoundarySurfacesAB.m`. The
  removal of "extra triangles" near the middle of the bridge (an external Python breadth-first search,
  `extractExtraTriangles.py`) is not ported: the staircase cut face has no such triangles. The valve
  classes are as `createBoundarySurfacesRT.m`: the bridge-surface vertices that are the nearest one of some
  valve vertex. One class per vertex, the lowest (MATLAB's `vtkMapPointIds` keeps one of the coinciding
  points; we take the first appended surface).
- Surface classes elsewhere (ventricles): a Dirichlet set is every vertex on the surface (a rim vertex
  belongs to each surface it touches), as in the Cobiveco steps. MATLAB keeps one class per vertex, with
  the tie order of a VTK point locator.
- Cut-face vertices of the ventricles that are not on the input surface take the class of the nearest
  input-surface vertex (MATLAB `vtkArrayMapperNearestNeighbor`, no tolerance), so the cut faces near the
  epicardium join the zero set of the ventricular ridge Laplace problem and those near an endocardium the
  transventricular one. The reference meshes are nearly regular, so equally near points are common:
  distances within a relative 1e-9 are ties, won by the first point in coordinate order (MATLAB: the first
  in its point order), so the result does not depend on the partition (`cobivecox.nearest`).
- Ventricles: the transventricular Laplace solution is solved again on the ventricular cells (LV_ENDO 0,
  RV_ENDO 1) and gives the septum used for the flipped `tm` and the ridge; the ridge Laplace solution has 0
  on EPI only (class 2: MATLAB `computeRotationalVentricles.m` uses class 2 here, unlike
  `computeTransmural.m`, which uses classes 1 and 2) and 1 on that septum. The apicobasal Laplace solution
  and the extrapolation of `ab` take the value 1 on the valves and the cut faces (classes 5 to 10, not BASE);
  the spline misfit uses the mean of BASE (class 1), as the code.
- Result assembly: the bridge values on the bridge vertices (`Bridges.boundary_dofs`), the ventricle values
  elsewhere, also on the cut-face vertices shared with bridge cells. MATLAB interpolates every value from
  the remeshed or bridge mesh to the input vertices with `baryInterpMat`; here the values are at the
  vertices already. The exception: a ventricle vertex all of whose cells are bridge cells (92 on
  CHD0017001) takes `baryInterpMat`'s extrapolation from the ventricular cell with the nearest
  centroid (ties to the lexicographically smallest centroid over all ranks), `rt` from the clipped
  extrapolated sine and cosine, as MATLAB.
- Bridge ratios clipped to [0, 1] (decision of 2026-12-03). The code computes
  `rt = 1 + (1 - d1/(d1 + d2))/2` and `ab = 1 + d3/(d3 + d4)/2` from two trajectory distances and does
  not clip the ratio. Next to a class where one distance is 0, the discretisation error can give that
  distance the opposite sign of the other, and the ratio leaves [0, 1]. On 32 fresh UKB meshes (3 to
  10 mm, 8 each) this put 1 to 6 vertices per bridge outside [1, 1.5]: `ab` up to 1.67, `rt` down to
  0.95, and once 0.35 where the least-squares solve was near singular. The port clips the ratio, so
  bridge `rt` and `ab` stay in [1, 1.5], as UVC clips ρ. The largest change of `rt` and `ab` per
  bridge is recorded in `Coordinates.options["bridge_clipped"]` (`{"lv": {"rt": ..., "ab": ...},
  "rv": ...}`, 0 when nothing was clipped), which `save` and `load` carry. A change above
  `cobivecox.BRIDGE_CLIPPED_WARN` (0.05, a tenth of [1, 1.5]; the discretisation error reached 0.027
  on the reference cases) is also logged on rank 0 (logger `cardiac_coordinates`, WARNING): the
  distances failed near that bridge's valves, usually on a coarse mesh (the 10 mm meshes and the
  near-singular case above). The coordinates elsewhere are unaffected.
- Reference values outside [1, 1.5] on the bridges: on CHD0017001, 8 of the 3711 reference bridge vertices
  have `ab` outside [1, 1.5] (0.06 and 1.62 on the aortic ring, 1.50 to 1.52 elsewhere), all on the surface.
  The unclipped ratio could explain 1.50 to 1.52, but hardly 0.06 next to 1.62 on the same ring; the
  likely cause of those is `baryInterpMat`, which extrapolates from the cell with the nearest centroid
  when `pointLocation` finds no cell (its own comment: "this may also be points on the boundary"). The
  port takes the bridge value at the vertex itself. The comparison with the reference
  (`compare.region_stats`) clips the reference's bridge `rt` and `ab` to [1, 1.5] as ours, and records
  the largest change (`ref_bridge_clipped`). Eight vertices of 3711 hardly move the medians compared.
- Trajectory distances on the bridges use the same small regularisation as `rotational`
  (`TRAJECTORY_REGULARIZATION`, scale-free).
- Parallel: ghost coordinates from `tabulate_dof_coordinates` can differ from the owner's in the last bits,
  so every nearest-point query is done for the owned vertices and sent to the ghosts, and points are
  identified by global index, not by coordinates.

### CobivecoX without BASE (UKB meshes)

The MATLAB code always has a BASE surface (`<case>_epi_base.ply`, class 1). UKB meshes from
cardiac-geometriesx/ukb-atlas have LV_ENDO, RV_ENDO, EPI and the four valves, and EPI covers the whole
epicardium, the base between the valves included. The port accepts such meshes for CobivecoX: `BASE`
is optional (author's decision), and where the code has no answer, BASE is taken as the empty set:

- Transmural zero set (EPI + BASE), bridges' epicardial set (classes 1|2), surface classes and the
  nearest-class map of the cut faces: EPI alone. Since EPI then covers what BASE would, these are the same
  sets as with BASE. The ventricles' ridge zero set was EPI only (class 2) already.
- Heart axes: the epicardial septal curve (EPI triangles only, as MATLAB's `idsEpi`) closes over the base
  into a loop (on the UKB mean shape it touches the tricuspid annulus), so a ball around the apex leaves
  one arc and the split fails at any radius. Without BASE the curve is also cut at its base point: the curve point
farthest from the apex point along the curve (shortest paths over the curve's edges,
`axes.curve_base_point`). It is cut by a ball of the same radius k·h as at the apex, so the two
arcs between apex and base are the anterior and posterior halves, and each takes its share of the
crossing over the base. (A first rule, the curve point above the centre closest to the long axis,
the mirror of MATLAB's apex rule, put the whole crossing over the base into one half on the
hexahedral UKB mesh: that half's ridge then ran over the base, and `rt` there was 2/3 on 43 % of
the base nodes.) With BASE nothing changes.
- Spline misfit of the apicobasal coordinate (`5e-4 * norm(mean(class 1) - mean(apexPoints))`, a length
  scale): without BASE the mean of the ventricles' base (valves and cut faces, classes 5 to 10, the set
  where `ab` is 1) replaces the mean of BASE. On the 10 reference cases (which have BASE) the
  distance from the apex grows by 0.2 to 6.7 % with this replacement, and `ab` on the ventricles
  changes by at most 9.3e-4 (median at most 2e-5), so the reference cases keep BASE and meshes without
  it get nearly the same length scale. On the UKB mean shape (5 mm) `ab` is 0 at the apex, 1 on every valve, and
  its Spearman correlation with the height along the long axis is 0.97.
- Apicobasal contour lines that close into loops (not in the authors' code). Without BASE an
  rtSin or rtCos isoline can close into a loop below the base (on the UKB meshes, most often on
  hexahedra). MATLAB sorts each line by abLaplace, which interleaves the two branches of a loop. A
  closed line (or a closed line's run between cuts at the apex) is cut into branches at its lowest
  and highest abLaplace (the middle of a plateau within 1e-6, so ties do not depend on the order of
  the points); a loop whose abLaplace varies by at most 0.05 stays whole. Open lines are as in
  MATLAB. On the tetrahedral UKB mesh this adds 4 lines and changes `ab` by at most 5.7e-3; meshes
  with BASE have no such loops.
- Bridge start search, fallback (not in the authors' code; author's decision, 2026-11-30). The
  start search (`findPointInGraph`, tolerances in code millimetres, scaled by h / 1.275 here) looks
  for an endocardial path-graph vertex in a box around each start point; the box grows 6 times, to
  1.3 code millimetres (1.02 h). MATLAB uses the same search, with absolute tolerances, and stops
  with an error where it finds no vertex or the two vertices of a path are not connected. On fresh
  gmsh meshes of the UKB mean shape this happens on some meshes, because gmsh does not mesh the
  atlas identically on every run and the wall near the valves is one to two cells thick. In 24
  fresh meshes per size (2026-11-30) it failed on 2 at 3 mm, 3 at 5 mm (the default), 1 at 6 mm
  and 3 at 10 mm. Every failure was the same: the start point at the mitral valve had no path-graph
  vertex in the largest box; the nearest one was 1.04 to 1.47 h away (box 1.02 h). No case of a
  vertex without a path to the other valve occurred (an earlier sweep saw one at 10 mm).

  Where the authors' rule fails for a path, the cut does not raise: `split_bridges` (CobivecoX) and
  `split_bridge` (the UVC valve bridges; author's decision, 2026-12-03) take the path's ends
  from `bridges.connected_endpoints`, the smallest rule that keeps the code's intent (ends near the
  given points, joined through the allowed vertices):
  - The allowed path-graph vertices (one ventricle, endocardial, outside the septal volume) fall
    into connected parts.
  - Only the parts that hold a vertex of each of the path's two valves count.
  - In each such part, the ends are the vertices nearest to the two start points.
  - The part whose farther end is nearest wins.

  The vertices are in the canonical order (sorted by their exact coordinates), and ties go to the
  lowest index, so the result does not depend on the partition. The start search keeps its result
  per start point. The rule runs per path, and only where the authors' rule fails for that path.
  That happens either because one of the path's two start points has no vertex in the box, or
  because the two vertices found are not connected. If only one end failed, the end the search
  found is kept when its connected part reaches the other valve, and only the failed end is
  re-chosen (the nearest vertex of that part). Otherwise both ends come from the rule above. A
  path whose two ends were found and joined is the authors' rule bit for bit, also when the other
  path from the same valve falls back; the 10 reference cases do not change. (Where the first
  start point of a valve fails, MATLAB stops; here the second is still searched, from the
  largest box, as if the first had matched on its last try.)

  There is one warning per path that falls back, logged on rank 0 (logger `cardiac_coordinates`,
  WARNING). It names the path, which end failed, the box after the tries, the points and their
  distance to the chosen vertices in units of h. The path is also recorded in `Bridges.fallbacks`
  and `Coordinates.options["bridge_fallbacks"]` (with `fell_back`, the ends re-chosen), which
  `save` and `load` carry; for UVC in `Bridge.fallbacks` and `info["bridges"][<"lv" or "rv">]
  ["start_fallbacks"]`. Distances are rounded to 3 significant digits there. The meshes that failed came out like the others: bridge `rt` in [1, 1.5],
  LV-bridge `ab` in [1.01, 1.49], and bridge vertex fractions within the range of the meshes
  where the authors' rule worked.

  The fallback has limits. The cut still raises `bridges.BridgePathError` (a `ValueError`;
  CobivecoX stops there, UVC keeps that bridge's valve facets as the base) in two cases:
  - no connected part touches both valves;
  - a re-chosen end is more than `bridges.FALLBACK_MAX_H` = 3 h from its start point.

  The real failures needed 1.04 to 1.47 h. In a test with a start point moved off the valve, an end
  about 5 h away made the cut fail later with a plain `ValueError` (the band no longer split the
  mesh). The error names the bridge path, the distance in h and the mean edge length, and
  suggests refining or re-meshing.

### Regions

The code's parcellation is an example script (`examples/example_aha_parcellation.m`,
documented in `examples/README_AHA_parcellation.md`), not part of the package. The port's choices:

- Level ends: the README's prose gives half-open intervals (apex [0, 1/10), apical [1/10, 4/10), ...).
  Its table gives `ab < 1/10` for the LV apex (17) but `ab <= 1/10` for the RV apex (34), and `(a, b]`
  for the levels above. Only the script uses `ab <= 1/10` for both apices, with `(a, b]` above
  (apical `1/10 < ab <= 4/10`, mid `4/10 < ab <= 7/10`, basal `ab > 7/10`). The port follows the
  script: a cell with `ab` exactly 1/10 is apex. The sectors are `[a, b)` in the table and the
  script (`rt` = 1 inferior), as ported.
- The script labels vertices; the port labels cells, by the coordinates at the cell midpoint (the mean of
  the vertex values; `rt` unwrapped across the 0/1 seam first). A bridge cell (a vertex with `bridge` > 0,
  as `SplitMesh.m` labels cells) takes `rt` from its bridge vertices only.
- LV or RV: the script uses the binary `tv`; the port uses the transventricular Laplace solution with
  `rv_septum_fraction` for septal cells (0.5 reproduces `tv` up to the midpoint), as cardiac-geometriesx.
- The RV gets the 15 regions of Zhong et al. (2012) with cardiac-geometriesx's tags 18-32 (17 + Zhong's
  number), not the script's AHA-like RV regions 18-34: the same tag means a different region in the two
  schemes (both tables side by side in [Regions](regions.md)). Zhong's levels have no apex cap;
  `ab <= 1/10` joins the RV's apical level.
- CobivecoX: the levels span the whole ventricular part (`ab` up to 1), not the extended scheme of
  `example_extended_aha_parcellation.m`; the LV bridge is the LVOT (33); the RV bridge is cut at
  `rt` = 1.25, inlet (32, `rt` < 1.25: `rt` is 1 at the tricuspid valve) and outlet (31).
- Flat-base (Cobiveco) meshes have no valves, so the outlet, inlet and LVOT stay empty; `regions`
  returns the names of the empty regions instead of inventing a rule.
- `levels="short-axis"` (planes perpendicular to the long axis, the same fractions of the
  apex-to-base extent of the ventricles) is this package's option, for comparisons with image-based
  AHA segmentations; the sectors still come from `rt`.


## UVC

`cardiac_coordinates.uvc` implements the Universal Ventricular Coordinates of Bayer et al. (2018)
and is ported from Cobiveco's MATLAB class `@uvc` (folder `@uvc` of the Cobiveco repository, Schuler, KIT).
The order of authority is the paper, then `@uvc`. Where the two differ the author decided case by
case (2026-12-01), after a study that ran both versions on 12 meshes (geo1, biv_fine, the ten
CobivecoX patients) and the UKB mean shape at several sizes; the numbers below are from it
([Reference comparison](uvc.md#reference-comparison)). "Effect" is the difference between the two
versions on our code unless it says otherwise. None of these choices is presented as Bayer's. How
far our fields are from those of the original KCL/CARP pipeline on a published cohort is in
[UVC](uvc.md#published-uvc-fields-kclcarp-pipeline).

### Where we follow the paper rather than `@uvc`

- **z: one front, not one per base vertex** (paper §2.4, "the shortest geodesic distance from the apex
  to the base"). `@uvc` runs one fast-marching front per base vertex, a discretisation artefact with no
  robustness benefit found. Effect: z differs by a median of 4e-5 to 3e-3, at most 0.0086 (0.012 on one
  vertex of CHD4918401, against `@uvc`); φ and ρ are unchanged. `compute(z_fronts="per_source")` is
  `@uvc`'s version.
- **Junction split in two large pieces.** The paper does not say how the junction curve is cut into
  its anterior and posterior part. `@uvc` cuts a curve in one piece by a threshold loop and any curve
  in several pieces by a PCA plane through its point of lowest z Laplace. That point is one of 3 to 5
  ties (the z Laplace is 0 on the apex band) and `@uvc` takes the first in VTK's cell order, which no
  partition-independent rule reproduces. The apex vertex (class 5) cuts the curve in two, and the two
  pieces are the anterior and posterior half. So when exactly two pieces are large (each more than a
  quarter of the curve's points) and the gap between them is at the apex, we take them
  (`info["junction_split"]`: `pieces`), tie-free. The gap is at the apex when the two nearest points
  across it lie within 0.4 of the curve's z Laplace range above its lowest value (measured 0.0 on four
  meshes and 0.25 to 0.28 on biv_fine); otherwise the PCA plane is taken
  (`info["junction_split_reason"] = "pieces_gap_not_at_apex"`). Any other curve in several pieces takes
  the PCA plane (`pca`, one warning, `info["junction_fallback"]`), a curve in one piece the threshold
  loop (`threshold`). Effect: on the meshes where `@uvc` takes the plane for two pieces, φ differs from
  `@uvc` over the sector between the two cuts (biv_fine 44 % of vertices above 0.1, CHD5287101 0.6 %,
  UKB mean 3 mm 3 %, up to π; CHD0033401 and CHD4918401 agree to 1e-5). It removes the tie there. The
  PCA plane keeps it on CHD1055302 and CHD9100701 (5 000 vertices above 0.1).
- **ρ is clipped to [0, 1].** `@uvc` does not clip. Its Laplace solution, and ours, leaves [0, 1] at a few
  vertices: by up to 0.26 on eleven UKB meshes at 3 mm (at most 4 vertices below 0 on each) and up to 0.28
  on the ten CobivecoX patients, by the same amount in both codes (to 2e-7 and 1.3e-9).
  `info["rho_clipped"]` has the largest change.
- **ρ = 1 at the apex vertex of the RV.** When the apex is a mesh vertex `@uvc` makes it class 5 and
  leaves it free in the RV transmural solve (its RV epicardium is class 2 only), so ρ there is 0.84 on
  geo1 and 1.06 on biv_fine. The vertex is epicardial: ρ = 1 as in the paper. Effect: one vertex (0.16 on
  geo1, 0.061 on biv_fine); none on the patients, whose apex is not a vertex.

### Where we keep `@uvc` although the paper reads differently or is silent

- **The RV ±π/2 sets are split by the sign of the LV's second Laplace solution** (`@uvc`); the paper
  puts +π/2 at the anterior and −π/2 at the posterior surface of the junction without saying how they
  are found (our reading, anterior/posterior of the apex along the heart's anterior-posterior axis,
  moves 0 to 47 interface vertices and φ on 0 to 33 % of the vertices, up to π). `@uvc`'s version uses
  the LV's own convention on the same junction and ties the LV and RV together.
- **The epicardial part of the ±π/2.5 and ±π/2 sets is the RV-septum surface** (`@uvc`, class 6: the
  epicardial face of the junction); the paper's "epicardial nodes between the junction boundaries" also
  admits free-wall nodes. The sets differ by 72 to 1783 nodes (5 to 50 % of a set), φ above 0.1 on 1 to
  12 % of the vertices; z and ρ are unchanged.
- **A first zero surface that is already in two.** `@uvc` keeps the largest connected part of the
  surface and cuts it at the apical line. On some meshes the septal and the free-wall part do not touch
  at the apex, and the largest part is only one of them. When exactly two parts are large (each with more
  than a quarter of the points) and both, and the epicardial junction curve, reach the apex, we keep both.
  Otherwise the mesh is too coarse there and the step fails, as in `@uvc`.
- **The septal/free-wall cut of the first zero surface is a PCA-projected apical line** (`@uvc`). The
  paper cuts "at the LV-RV apical boundary shown in Fig. 2A", the same band without the projection; the
  cut sets are 24 to 63 points and φ differs above 0.1 on 0 to 2.2 % of the vertices. The paper's band is
  simpler but no more robust (both fail on UKB 4 to 5 mm).
- **ν takes the values ±1 (the paper's) and the LV threshold is 0.51** (Fig. 1 of the paper and
  `@uvc`, which labels ν 0/1); the paper's text says "≤ 0.5". The two thresholds differ only on vertices with
  0.5 < u ≤ 0.51 (3 to 438 vertices, 0.07 to 0.2 %), but those move ρ by up to 1 on 0.2 to 1.5 % of the
  vertices and φ by up to π. Our ν is ±1 everywhere, as in the paper; 0/1 is `@uvc`'s convention
  (labels only, no effect on the values).
- **The geodesic starts at the epicardial apex point of the RV, and a vertex at the given apex is
  skipped** (`@uvc`: that vertex is class 5, not RV epicardium, by an accident of the classing; the paper
  uses the apex point itself). It matters only when the apex is a mesh vertex (geo1, biv_fine): z then
  differs by up to 0.12 (geo1, 96 % of the vertices) and 0.14 (biv_fine, 20 %). The case is recorded
  (`info["apex_vertex_excluded"]`).
- **Ties are broken by the lowest canonical vertex id**, where `@uvc` takes the first in VTK's cell order
  (the order of the cells of the exported file, which does not depend on the order of the vertices but
  no partition-independent rule reproduces it). The input-index rule matches `@uvc` on 3 of 9 tie cases
  and the canonical id on 2 of 9: no better. Effect: the remaining PCA ties (CHD1055302, CHD9100701:
  about 5 000 vertices above 0.1) and the equal-distance ties of the nearest-vertex fill (single ρ
  vertices, up to 0.16; 7 of 7 traced).
- **z is not made monotone**: `@uvc`'s table is the distinct sampled Laplace values with the distance
  where each first occurs; it is monotone on all 17 tables measured, so no correction is needed.

### Where our code differs from `@uvc` for its own reasons

- **The RV septum.** Without an `RV_SEPTUM` marker the septum is the RV endocardial facets whose
  Cobiveco ridge Laplace value is above 0.5 (default, `septum_method="laplace"`). Bayer's region growing
  (§2.2, `septum_method="normals"`) is opt-in. The paper's threshold of 0.05 for "the dot product of
  neighbouring normals" is read as 1 − n·n′ and leaks over 99 % of geo1's RV endocardium (Jaccard 0.28
  with `@uvc`'s septum); with 0.005 from a seed inside the septum it gives Jaccard 0.957, and the Laplace
  default 0.952 with no seed. The opt-in's default seed (the RV endocardial vertex nearest the LV
  endocardium) can sit on the basal rim, where the region grows over the base: give a point inside the
  septum (`septum_seed`) then. A region of less than 10 % or more than 70 % of the RV endocardium warns and
  falls back to the Laplace septum. The opt-in's default `T_SEPT` is 0.005, measured on geo1, not the
  paper's 0.05.
- **Valve meshes: the valve bridges by default.** `compute` cuts off the LV and the RV valve bridge of
  Bayer 2018 §2.9.2 on a mesh with MV and AV, TV and PV (below); `@uvc` has no bridges and takes all
  valve facets as the base, which `bridges=()` reproduces (recorded in `info["base_from_valves"]`; the
  reference comparison runs so).
- **No remeshing.** `@uvc` takes the LV and the RV from the isoline of the first Laplace solution with
  its mesh splitting; here the split cuts the input mesh: a cell is LV (RV) only if all its vertices have the
  first Laplace solution below (at least) 0.51 (`vtkThreshold` on points), each side keeps its largest
  face-connected component of cells, and a vertex without a cell of its side takes the value of the
  nearest vertex of that side (`split.fill`). The two submeshes meet one cell layer from the isoline
  (the class-0 interface triangles). The ±π/2 values on the RV side are taken from the nearest LV vertex of that layer, as `@uvc`
  does with `vtkMapPointIds`. ν, the split, agrees with `@uvc` on every vertex of the 13 meshes.
- **Fallbacks.** Where `@uvc` raises we warn once, use a fallback and record it: the PCA plane when the
  threshold loop never splits a curve; a geodesic that stops above the base is continued along vertices
  (`info["geodesic_incomplete"]`). z outside `@uvc`'s padded table is clamped to [0, 1] where `interp1`
  gives NaN (2 to 6 vertices on four patients). The geodesic points lie on surface edges and are not
  re-located on the surface (`@uvc`'s re-location drops 3 points on geo1): z differs by at most 5e-4 from
  that.
- **Single-vertex ρ and φ outliers** of the reference comparison are equal-distance ties (above) and the
  apex vertex (ρ); 19 RV vertices of φ per mesh at most are not traced (their ±π/2 set differs; the
  likely cause is a lap2 value within the solver noise of 0).

### Valve bridges (Bayer 2018 §2.9.2): rings from the CobivecoX cut

The paper places a ring by hand around the base of each bridge; z in the bridge is 1.0 on the ring
touching the free wall and 1.25 on the ring touching the septum, φ is −π on the mitral and +π on the
aortic side, and the bridge values replace the ventricle's (z > 1 only in the bridges). There is no
code to compare with (`@uvc` has no bridges), so these rules are ours (`uvc.bridges`). They are the same
for the LV bridge (MV-AV) and the RV bridge (TV-PV); below, the LV is described and the RV differences
are listed at the end. On a mesh with valves the bridges whose valves are present are on by default
(author's decision); `bridges=()` gives `@uvc`'s base (all valve facets), and the reference comparison
with `@uvc` runs so.

- **The bridge** is the CobivecoX LV cut (`bridges.split_bridge`, the same cut `split_bridges` makes),
  with Cobiveco's transventricular field, heart axes and septal volume as inputs (the cells with a
  cut-off vertex; on the ten CobivecoX cases these are `split_bridges`' LV bridge cells), **grown by the
  AV collar**: every cell with a vertex on the AV facets joins the bridge. This departs from the
  CobivecoX cut, which keeps only the part of the AV rim between its two paths (24 to 30 of the 44 to 45
  AV vertices of the UKB mean shape at 3 mm, 128 to 171 of 276 to 400 on the patients). The author
  decided that the outflow valve belongs to the bridge, as the paper's Fig. 9 shows. The collar is one
  cell layer around the AV rim: it holds every AV vertex, and it cannot reach into the ventricle (a
  region grown further, up to the cut band, has no bound where the band does not reach). The sizes
  before and after are in [UVC](uvc.md#valve-bridges).
- **The ring** is the bridge's boundary inside the mesh: the vertices of bridge cells that are also on
  a cell outside the bridge, not a hand-placed ring. It is one cell layer thick, a staircase like the
  cut. Its vertices are of three kinds: on the two cut faces and on the ring of the collar.
- **Septal and free-wall ring.** The cut surface (the ring before the collar) falls into two connected
  parts, one where each path of the cut ran (the bridge is a strip from the MV to the AV between them),
  as the two rings of the paper's Fig. 9B. The part with the smaller mean distance to the septal surface
  (BiV: the RV septum and the LV side of the LV/RV interface; LV-only: the facets facing the RV) is the
  septal ring; islands beyond the two largest parts join the part of their nearest vertex. A rule per
  vertex (septal when nearer the septal surface than the LV epicardium) was tried first and labels no
  ring vertex septal on the UKB mean shape (0 of 74): both cut faces run from the endocardium to the
  epicardium. The rule per part agrees with CobivecoX's choice of its septal cut face (further along
  `left_right`) on all ten CobivecoX cases.
- **z and φ in the bridge** are Laplace solutions on the bridge cells. z has 1.0 on the free-wall face
  and 1.25 on the septal face; the valve rims and the collar's ring are free. The collar's ring borders
  the aortic root all round, so it touches neither the septum nor the free wall alone. A label of 1 or
  1.25 there would switch inside the one-cell collar: with the nearest face's label, edges in the bridge
  jumped by up to 0.25 and z overshot by 0.037. φ has −π on the bridge's MV vertices and +π on every AV
  vertex; the ring is free, and a vertex on both valves would be in neither set (none on the meshes
  measured). Both are clipped to their boundary values' range, because on obtuse tetrahedra the
  discrete maximum principle fails (as for ρ, which is clipped on the whole mesh). The clipping is
  recorded in `info["bridges"]["lv"]` (`z_clipped`, `phi_clipped`); measured values are in
  [UVC](uvc.md#valve-bridges).
- **A thin strip along the mitral annulus** can belong to the LV bridge on the free-wall side (163
  vertices on CHD3667101, 161 on CHD0017001, z within 0.01 of 1). It is CobivecoX's: the first cutting
  surface runs almost along the annulus there, inside its 1 mm band, and 157 and 159 of these vertices
  are bridge (ab > 1) in the authors' result too. We keep it.
- **The ventricle** keeps its UVC with the base = the whole ring and the valve rims outside the bridge.
  ρ and φ are computed as without the bridge, on the LV submesh that still holds the bridge cells, and
  are then replaced on the bridge:
  - **ρ in the bridge** is its own Laplace solution on the bridge cells: 0 on the LV endocardium; 1 on
    the bridge's outer surface, EPI and also BASE (the CobivecoX patients tag the
    bridge's outer wall BASE, where `@uvc`'s rule leaves ρ free, and ρ stayed below 0.14 to 0.62 in the
    bridge on eight patients); and the ventricle's ρ on the ring, so ρ is continuous there. It is
    clipped to [0, 1]. A first version set ρ = 1 on the bridge's BASE vertices inside the ventricle's
    own ρ solve instead. That moved the ventricle's ρ next to the bridge by up to 0.85 (548 vertices
    above 0.1 on CHD3667101, where the ventricle's BASE is free) and gave ρ up to 1.13 on 15 bridge
    vertices. With the separate bridge solve the ventricle's ρ is that of `bridges=()` exactly (0.0
    difference measured on CHD3667101), and ρ in the bridge reaches 1 on all ten patients.
  - Ventricular φ is replaced on the bridge.
  - ν = −1 on the bridge.
  - The z Laplace solution the φ construction uses is the one with the new base (1 in the bridge).
- **Continuity.** The free-wall face is z = 1 on both sides (the ventricle's base, the bridge's ring).
  The septal face is a step by design (1.25 against 1). The collar's ring is a step of its bridge value
  minus 1 (0 to 0.25). φ is not continuous with the ventricle's φ: the bridge's φ (−π to +π along the
  strip) replaces the ventricle's on the ring vertices, and the P1 field joins the two values across
  the one cell layer next to the ring.
- **Fallback.** When the cut fails, `compute` warns once, records the reason in
  `info["bridge_fallback"]["lv"]` and keeps the valve facets as the base for that bridge. A failed cut
  (`BridgePathError`) is any of:
  - no start vertex or no path, even with the fallback start search of the cut (above);
  - a band that does not cut the mesh (`cut_off`'s ValueError, re-raised as `BridgePathError` by
    `split_bridge`; `split_bridges` and CobivecoX still raise the ValueError);
  - a bridge without MV or AV vertices;
  - a connected part of the bridge without a ring vertex or a valve vertex;
  - a cut surface in fewer than two parts.

  On fresh gmsh meshes of the UKB mean shape at 3 mm the authors' start search failed on 3 of 20 BiV
  meshes and on 4 of 20 LV-only meshes (2026-12-02), where `compute` fell back to the valve facets.
  With the fallback start search the cut succeeded on all 39 BiV and 20 LV-only fresh meshes tried
  (2026-12-03; the authors' search failed on one of each).
- **The RV bridge** follows the same rules with the TV as inflow (φ = −π) and the PV as outflow valve
  (φ = +π); the author's "the outflow valve belongs to the bridge" holds for the PV as for the AV, so
  the bridge is grown by the PV collar. Where the RV differs:
  - ν = +1 and `UVC.bridge` = 2 on it; ρ in the bridge is 0 on the RV endocardium (RV_ENDO and
    RV_SEPTUM), 1 on EPI and BASE, the ventricle's RV ρ on the ring.
  - The septal surface is the RV septum and the RV side of the LV/RV interface (the boundary of the
    RV submesh inside the mesh). Each alone picks the same septal face on all 21 meshes measured; the
    margins are wide (1.2 to 3.6 mm against 11 to 29 mm, [UVC](uvc.md#rv-bridge)).
  - The ventricles' base with both bridges is the two rings and the MV and TV vertices outside the
    bridges. A failed cut falls back for its own bridge only: its valve facets join the base, the other
    bridge is unaffected.
  - **The bridges may touch** (not in the paper, whose hand-placed rings keep them apart). They never
    share a cell on the meshes measured, but the LV bridge's AV collar can reach the RV cut on the
    epicardium between the aortic and the pulmonary root (0 to 4 vertices on UKB meshes, 1 on one of ten
    patients). Such a vertex is on both rings and takes the RV bridge's values (z, φ, ρ, ν,
    `UVC.bridge` = 2), counted in `info["bridges_shared_vertices"]`, except on a valve rim: there it
    keeps its own bridge's φ, so φ = +π stays on every AV and PV vertex and −π on every MV and TV vertex
    of a bridge (author's ruling, 2026-12-02; the shared vertices measured are on no rim, a test forces
    one). The LV bridge's ρ can differ slightly from that of `bridges=("lv",)` at and next to a shared
    vertex, as its ring value there comes from the RV ventricle's ρ. If the bridges ever shared a cell,
    the RV bridge would fall back.

### LV-only UVC

There is no paper or code for UVC on a mesh with the left ventricle alone (Bayer et al. 2018 and `@uvc`
need both ventricles), so this is the package's own definition, designed 2026-12-03 and approved by the
author (`uvc.lv_rotational`, `uvc.convert`). Where it uses the BiV UVC it is the same code: z, ρ, the
LV bridge. What is new, and why:

- **φ is a plain angle** around a curved centreline of the LV cavity, not a Laplace solution: without the
  RV there is no interface to pin ±π/2 to. φ = 0 is the direction of an anchor (the user's
  `septum_point`, else the RV septum or septal bridge, else the aortic valve, else a fixed axis), taken
  from the straight long axis through the endocardial centre of area. It is not comparable with the BiV φ
  near the septum ([UVC](uvc.md#lv-only-meshes)).
- **The sign is chirality, measured:** anterior is the side of cross(anchor direction, base-to-apex),
  which agrees with the BiV φ on 0.95 of the LV vertices on two meshes (not exact: the plain angle is
  not the Laplace angle). `anterior_point` overrides it.
- **The centreline has an adaptive number of bins,** N = max(3, min(20, floor(L / 2h))). The design
  fixed N = 20; on an LV ellipsoid at 3 mm bins narrower than the mesh gave φ errors up to 0.40 rad, so the
  count follows the mesh size (0.11 rad next to the apex with 4 bins).
- **A facet with any vertex at z > 1** (on the bridge) is dropped from the centreline, not by its
  mean z: a facet that only touches the bridge would put a sliver of the missing sector into a top bin.
- **ρ at a rim** as in the BiV UVC: a vertex on `LV_ENDO` and `EPI` is 1, on `LV_ENDO` and an RV-facing
  surface 0, which keeps the endocardium at 0.
- **The conversion to Cobiveco's `rt`** is `(5/6 − φ/2π) mod 1`: the direction was measured on a
  CobivecoX case (98.5 % of 338 604 edges rise in `rt` where φ falls), not assumed. On the bridge
  `rt = 1.25 + φ/4π`, `ab = 1 + 2(z − 1)`, `tm = 1 − ρ`, `tv = 0`, and `rtSin`, `rtCos` are the sine and
  cosine of 2π `rt` everywhere, the bridge included, as CobivecoX stores them.

### UKB meshes

UKB mean shapes need `char_length` at most 3.5 mm (3 mm is safest): at 4 mm and coarser the septum has no
interior vertex in the apical half, so the junction curve stops at z = 0.23 to 0.55 and the rotational
step raises. Both `@uvc` and our code fail the same way; the rules were not changed to rescue 4 to 5 mm
([UVC](uvc.md#ukb-mean-shape-char_length-at-most-35-mm)).
