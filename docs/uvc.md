# Universal Ventricular Coordinates (UVC)

(The method, its options and the differences from the paper are written with Task 13; this page
has the reference comparison.)

## Reference comparison

`cardiac_coordinates.uvc.compute` follows the UVC of Bayer et al. (2018) as Cobiveco's MATLAB class
`@uvc` implements it. We compare with `@uvc` itself, run in Octave 8.4
(`scripts/uvc_reference/`, README there), on the same mesh with the same inputs: our markers, our
detected septum (geo1: `@uvc`'s own class 6 septum) and our apex, written as `@uvc`'s point
classes (1 base, 2 epicardium, 3 LV endocardium, 4 RV free wall, 5 the apex vertex, 6 septum; on
valve meshes every valve facet is class 1, as `@uvc` does). Meshes: Cobiveco's example `geo1`, the
pinned `biv_fine` ellipsoid, and the ten CobivecoX patients (valve meshes, the valves taken as the
base): 12 meshes. The UKB mean shape (5 mm, 3 645 vertices), a 13th, has no UVC from either code; see below.

**ν is identical on every vertex of the 12 meshes both codes run, and z and ρ agree to a median of
1e-6 and 1e-9 with a handful of single-vertex outliers; φ agrees to 1e-5 in the LV (one vertex of
CHD9100701 excepted) and, in the RV, but for at most 19 vertices per mesh, once the arbitrary choice
that `@uvc` makes on four meshes is given to us.** The numbers are |ours − theirs| per vertex
(φ as the angle difference, wrapped to [−π, π]; ν mapped to −1/+1); `junction fallback` is the
curve that takes `@uvc`'s PCA-plane split (ours and `@uvc` report the same curves on all 12 meshes);
"max at" is the distance of the vertex with the largest error from the apex or the septum, h the
mean edge length. Serial run, 2026-12-01, `docs/results/uvc_reference.json` has the rest (bands of
the distance to the septum and to the apex, counts above 1e-4 to 1e-1, per side).

| mesh | vertices | h | junction fallback | ν ≠ | z: median / p95 / max | max at | ρ: median / p95 / max | max at | φ: median / p95 / max | max at |
|---|---|---|---|---|---|---|---|---|---|---|
| geo1 | 61 885 | 1.69 | none | 0 | 4.9e-7 / 1.9e-5 / 8.7e-3 | 2.6h from the apex | 3.3e-9 / 3.5e-8 / 1.6e-1 | apex vertex | 4.6e-7 / 2.9e-6 / 3.4e-6 | interior |
| biv_fine | 4 553 | 0.30 | epi, endo | 0 | 1.6e-7 / 4.8e-7 / 5.9e-7 | interior | 0 / 2.3e-8 / 6.1e-2 | apex vertex | 2.3e-2 / 4.8e-1 / 3.1 | 1.8h from the apex |
| CHD0017001 | 158 497 | 1.28 | none | 0 | 1.3e-6 / 1.2e-5 / 1.2e-4 | interior | 7.4e-10 / 2.8e-8 / 8.9e-2 | 0.8h from the septum | 5.5e-7 / 5.0e-6 / 1.4 | 0.8h from the septum |
| CHD0033401 | 180 965 | 1.28 | epi, endo | 0 | 3.7e-7 / 1.4e-5 / 7.4e-5 | interior | 4.5e-10 / 2.7e-8 / 1.5e-6 | 1.1h from the septum | 1.5e-3 / 3.1e-2 / 3.1 | 2.0h from the apex |
| CHD1055302 | 138 815 | 1.27 | endo | 0 | 1.9e-6 / 7.3e-6 / 1.9e-4 | 2.9h from the apex | 0 / 2.8e-8 / 2.7e-7 | 1.0h from the septum | 9.7e-3 / 5.9e-2 / 3.1 | interior |
| CHD3568301 | 230 301 | 1.29 | endo | 0 | 2.1e-6 / 1.1e-5 / 3.4e-5 | interior | 2.4e-9 / 4.5e-8 / 2.9e-2 | 1.2h from the septum | 2.6e-6 / 3.3e-3 / 1.5 | 1.1h from the septum |
| CHD3667101 | 170 204 | 1.28 | endo | 0 | 1.5e-6 / 4.7e-6 / 6.4e-3 | apex vertex | 1.5e-9 / 2.7e-8 / 2.4e-5 | 1.0h from the septum | 6.6e-7 / 4.3e-6 / 6.1e-1 | 0.9h from the septum |
| CHD4918401 | 123 301 | 1.27 | epi, endo | 0 | 7.9e-7 / 2.8e-6 / 9.3e-3 | 2.6h from the apex | 4.8e-12 / 2.8e-8 / 1.4e-2 | 1.0h from the septum | 8.3e-7 / 8.4e-6 / 9.2e-6 | interior |
| CHD5287101 | 182 922 | 1.28 | epi | 0 | 1.9e-6 / 6.8e-6 / 3.0e-4 | 1.9h from the septum | 0 / 2.8e-8 / 2.5e-2 | 1.0h from the septum | 4.1e-6 / 1.7e-4 / 3.1 | 3.5h from the septum |
| CHD5762701 | 146 658 | 1.27 | endo | 0 | 1.3e-6 / 8.4e-6 / 4.6e-4 | interior | 1.8e-10 / 3.4e-8 / 1.2e-6 | at the septum | 1.1e-6 / 9.5e-6 / 1.0e-5 | interior |
| CHD7552902 | 176 694 | 1.28 | endo | 0 | 2.5e-6 / 9.1e-6 / 1.2e-4 | interior | 1.1e-9 / 5.1e-8 / 1.1e-1 | 0.9h from the septum | 7.9e-7 / 1.0e-5 / 1.1e-5 | interior |
| CHD9100701 | 166 059 | 1.27 | endo | 0 | 1.5e-6 / 1.0e-5 / 4.7e-5 | 0.9h from the septum | 0 / 2.8e-8 / 2.5e-5 | 1.1h from the septum | 1.7e-2 / 8.1e-2 / 3.1 | 2.9h from the apex |

### z and ρ: the bulk agrees to the solver tolerance, the outliers are single vertices

Away from the septum and the apex vertex, ρ agrees to 1.2e-6 at most (beyond 4h of the septum, all
12 meshes). z differs by a median of at most 2.9e-6 and a 95th percentile of at most 2.3e-5 in
every band of the distance to the septum. The outliers are few and have a cause:

- **ρ at the apex vertex** (geo1 0.16: 1.0 against 0.84; biv_fine 0.061: 1.0 against 1.06).
  `@uvc` gives the class 5 apex vertex no value in the RV transmural solve (its RV epicardium is
  class 2 only, `computeTransmural.m`), so the vertex is free there and solved, even beyond 1.
  We give it the epicardial value 1, as the paper's apex is an epicardial point.
- **ρ at one vertex next to the septum** on five patients (CHD0017001 0.089, CHD7552902 0.11,
  CHD3568301 0.029, CHD5287101 0.025, CHD4918401 0.014; 0.8 to 1.2h from the septal surface, not on
  the surface). Not traced further; at most 2 vertices per mesh are above 1e-2.
- **z near the apex** (geo1 8.7e-3, CHD4918401 9.3e-3, CHD3667101 6.4e-3 at the apex vertex):
  `@uvc` samples 8.5e-17 where the Laplace solution is 0 at the apex band and that adds an entry to
  its interpolation table (Task 6 on geo1). Every vertex above 1e-3 on any mesh is within 4.1h of
  the apex (the farthest are two on CHD3667101: 4.3e-3 at 4.0h and 2.5e-3 at 4.1h). Elsewhere z is
  within 4.6e-4: `@uvc`'s barycentric re-location of the geodesic drops a point. At most 6 vertices
  per mesh are above 1e-3.
- **`@uvc`'s z is NaN** at 2 to 6 vertices on four patients (outside its interpolation table, where
  `interp1` gives NaN); ours is clamped to the table and finite. They are left out of the
  statistics and counted (`n_nan`).

### φ: where the junction curve falls apart, `@uvc` depends on the order of its points

When the epicardial or endocardial junction curve is not one connected curve, `@uvc` splits it by
the plane through its point of lowest z Laplace. On the apex band the z Laplace is exactly 0, so
the curve has 3 to 5 such points; `@uvc` takes the first in its own point order, we take the lowest
canonical id (the result must not depend on the number of ranks). The plane, and with it the
anterior/posterior parts, the sets of lap1 and φ, differ. Forcing `@uvc`'s choice on our side
(`tests/reference/test_uvc_reference.py`, `APEX_TIE`) makes φ agree:

| mesh | φ median / p95 / max, ours' own choice | with `@uvc`'s choice |
|---|---|---|
| biv_fine | 2.3e-2 / 4.8e-1 / 3.1 | 3.5e-7 / 1.2e-6 / 1.6e-6 |
| CHD0033401 | 1.5e-3 / 3.1e-2 / 3.1 | 1.7e-6 / 1.4e-5 / 1.4e-5 |
| CHD1055302 | 9.7e-3 / 5.9e-2 / 3.1 | 2.1e-7 / 3.3e-6 / 0.47 (one RV vertex) |
| CHD9100701 | 1.7e-2 / 8.1e-2 / 3.1 | 1.0e-6 / 8.3e-4 / 3.1 (6 RV vertices above 0.1) |

On the other eight meshes either no curve takes the fallback (geo1, CHD0017001), or the tie does
not change the split (CHD3568301, CHD3667101, CHD4918401, CHD5287101, CHD5762701, CHD7552902),
and φ in the LV agrees to 1e-5. In the RV a few vertices (up to 19 per mesh, CHD3568301) are in
the other ±π/2 set, which moves φ by about 1e-3 elsewhere in the RV (CHD3568301 p95 3.3e-3,
CHD9100701 p95 8.3e-4 with the tie forced). We did not trace these further; a vertex whose lap2 is
within the solver noise (1e-6) of 0 is the likely cause. The bound in the test is the count of
vertices above 0.1 (`PHI` in the test).

The phi differences on biv_fine and three patients are therefore a property of `@uvc`'s tie
break, not an error of one of the two codes: the split is arbitrary among equivalent points.

### Meshes that fail

- **UKB mean shape (5 mm, 3 645 vertices):** `uvc.compute` raises `ValueError: UVC rotational:
  fewer than 3 points for a PCA plane`, and `@uvc` fails on the same inputs (`error: normalVec(_,0):
  subscripts must be either integers 1 to (2^63)-1 or logicals`, in its junction fallback). The
  mesh has 138 vertices that are not on the surface, so the junction curves have too few points.
  Both fail in the same step; nothing was changed to make it run. The mesh differs between
  generations (gmsh): a second one gave `UVC rotational: the apical line does not cut the first zero
  surface in two` from `compute`, the same limit. The test accepts either error.

### Reproduce

`scripts/uvc_reference/README.md` has the commands. Octave takes 15 s (geo1) to 3 minutes per mesh
and `compute` 1 to 26 s. The slow test `tests/reference/test_uvc_reference.py` compares with the
`@uvc` results stored in the release asset `test-data-v2` (16.1 MB, `uvc_reference.tar.gz`: per mesh the values `tv`, `tm`, `ab`, `rt` of `@uvc` in the mesh's vertex order, with a checksum of the vertices; the UKB mean shape is not in it) and
sets z, ρ and φ bounds per mesh from the table above (about twice the measured value; outlier counts as measured) and checks the location of each outlier vertex, with the measured values in its comments.
