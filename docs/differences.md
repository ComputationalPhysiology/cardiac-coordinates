# Differences from Cobiveco and CobivecoX

Where the Cobiveco v1.1.1 code and the papers disagree, the code wins. Each disagreement, and each
deliberate deviation of this port, is recorded here.

## Code vs paper/comments

- `computeTransmural.m` (CobivecoX): the comment says the basal part of the epicardium is excluded from
  the ridge Laplace, but `idsEpiNoBase = setdiff(idsEpi, idsSept)` and `idsEpi` already holds classes 1|2
  (EPI and BASE). The ridge Laplace therefore has the same zero set as the transmural Laplace (EPI and
  BASE for CobivecoX, EPI for Cobiveco, minus the septal vertices); this port follows the code.
- Cobiveco gives each surface vertex one class (base 1, epi 2, LV 3, RV 4), so a rim vertex shared by
  BASE or EPI and an endocardium is epicardial; this port removes such vertices from the endocardial set.

## Heart axes and apex (`computeHeartAxesAndApex.m`)

- Septal surface: MATLAB takes the faces of `m1` tetrahedra with exactly three septal vertices
  (an exact isosurface after remeshing, each face once per adjacent tetrahedron). This port takes
  each facet between an LV and an RV cell once (the staircase of `Septum.rv_cells`).
- Epicardial septal curve: MATLAB keeps the edges of surface triangles with exactly two curve
  vertices (on an exact isosurface no triangle has three). On the staircase, epicardial triangles
  with three curve vertices occur; dropping them can disconnect the curve, so this port keeps every
  EPI triangle edge whose two vertices are on the curve. As in MATLAB (`idsEpi`: class 2 only),
  BASE triangles are not used: they would close the curve across the base into a loop.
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

## Rotational coordinate (`computeRotational.m`, ridge part of `prepareMesh2.m`)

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
  both an anterior and a posterior ridge vertex) is ported as is. If it is empty (possible on the staircase),
  the ridge vertex nearest to `HeartAxes.apex` is used instead (MATLAB would solve without a zero value).
  BASE vertices that are also apex vertices keep the apex value.
- Flipped transmural field: MATLAB negates the nodal `tm` on the vertices of the RV cells of `m1` and
  interpolates it to `m2`. Here the nodal `tm` is negated on the vertices of `Septum.rv_cells`. The vertices
  shared by an LV and an RV cell are septal and carry `tm = 0`, so per cell this is exactly `-grad tm` in RV
  cells and `grad tm` in LV cells; the normalised gradient's nearest-cell fallback for degenerate cells then
  borrows an already flipped vector. No interpolation between meshes is needed.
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
- `rt` on the input mesh is returned directly (P1). MATLAB computes `rt` on `m2`, interpolates `rtSin` and
  `rtCos` to `m0` and recovers `rt = atan2(rtSin, rtCos) / 2 pi`; with no remeshing there is no
  interpolation step, so `rtSin = sin(2 pi rt)` and `rtCos = cos(2 pi rt)` exactly.
