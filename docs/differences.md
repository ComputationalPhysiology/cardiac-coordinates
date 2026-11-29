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
