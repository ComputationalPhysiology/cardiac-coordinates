# Universal Ventricular Coordinates (UVC)

`cardiac_coordinates.uvc.compute` computes the Universal Ventricular Coordinates of Bayer et al.
(2018) on a biventricular dolfinx mesh, as Cobiveco's MATLAB class `@uvc` implements them, in
parallel and independent of the number of MPI ranks. The result is a `UVC`; `save`, `load` and the
command line (`cardiac-coordinates INPUT -o OUTPUT --method uvc`) handle it as they handle Cobiveco's
`Coordinates`. The demo [UVC on the UK Biobank mean shape](/demos/uvc_ukb.py) runs it. A mesh of the
left ventricle alone gets an LV-only UVC ([LV-only meshes](#lv-only-meshes); demo
[LV-only UVC](/demos/uvc_lv_only.py)), which is this package's definition, not Bayer's.

| coordinate | range | meaning |
|---|---|---|
| `z` | 0 to 1 (1.25 in a valve bridge) | apicobasal: 0 at the apex, 1 at the base |
| `rho` | 0 to 1 | transmural: 0 on the endocardium, 1 on the epicardium, per ventricle |
| `phi` | −π to π (LV), −π/2 to π/2 (RV; ±π on an RV valve bridge) | rotational: 0 in the middle of the septum, ±π/2 at the RV insertions (the junctions), ±π at the LV free wall; anterior > 0; in a valve bridge −π at the inflow valve and +π at the outflow valve, also in the RV bridge |
| `nu` | −1, +1 | ventricle: −1 LV, +1 RV |

`phi_sin` and `phi_cos` are the sine and cosine of φ; `bridge` (with valve bridges) is 0 on the
ventricles, 1 on the LV bridge and 2 on the RV bridge.

**UVC or Cobiveco?** Use UVC to work with models built on UVC: the KCL/CARP pipelines, published
cohorts that ship UVC fields (such as Rodero et al. 2021, compared [below](#published-uvc-fields-kclcarp-pipeline))
and rule sets written in z, ρ, φ, ν. Use Cobiveco (`cardiac_coordinates.compute`,
[Method](method.md)) otherwise: Schuler et al. (2021) designed it to remove inconsistencies of UVC,
and it runs on coarser meshes. UVC's φ is defined per ventricle, −π to π in the LV and −π/2 to π/2
in the RV, with ν saying which applies; and UVC needs a septum with interior vertices down to the
apex ([Inputs](#inputs)).

## Method

The steps follow `@uvc`'s `computeAll` (without its remeshing), each in its own module:

1. **RV septum** (`uvc.septum`). An `RV_SEPTUM` marker if the mesh has one. Otherwise the RV
   endocardial facets whose Cobiveco ridge Laplace value is above 0.5 (`septum_method="laplace"`,
   the default), or Bayer's region growing from a seed over facets whose normals differ by
   1 − n·n′ < `t_sept` (`septum_method="normals"`, opt-in). The septum is returned in
   `UVC.septum_facets`.
2. **ν and the split** (`uvc.split`). A Laplace solution, 0 on the LV endocardium, 0.5 on the RV
   septum and 1 on the RV free wall. A cell belongs to a side only if all its vertices do by the
   0.51 threshold (below it the LV, else the RV); a mixed cell is on neither side. Each side keeps
   its largest face-connected component of cells, and a vertex without a cell of its side takes the
   value of the nearest vertex of that side (`split.fill`). ν is −1 / +1, and each side is a
   submesh of the input mesh (no remeshing).
3. **ρ** (`uvc.transmural`). A Laplace solution per submesh. In the LV: 0 on the LV endocardium, 1 on
   the epicardium, the RV septum and the interface. In the RV: 0 on the free-wall endocardium and 1
   on the epicardium.
4. **z** (`uvc.apicobasal`). A Laplace solution, 0 on a band of vertices through the wall at the apex
   and 1 on the base, is sampled along the shortest geodesic on the surface from the epicardial apex
   point to the base. z is the normalised distance along the geodesic at which a vertex's Laplace
   value occurs. The apex is Cobiveco's (a vertex of the epicardial septal curve) unless `apex` is
   given. The geodesic is computed by fast marching and a steepest-descent trace
   (`uvc.geodesic`, numpy).
5. **φ in the LV** (`uvc.rotational`). The junction curves (where the LV/RV interface meets the
   epicardium and the RV septum) are cut into an anterior and a posterior part. Four Laplace
   solutions (`laplace["lap1"]` to `["lap4"]`) then place φ = 0 on the septum, ±π on the free wall,
   ±π/2.5 at the endocardial junction and ±π/2 at the epicardial junction, and a last Laplace
   solution gives φ.
6. **φ in the RV**. A Laplace solution with ±π/2 on the interface to the LV, the sign taken from the
   LV's second Laplace solution at the nearest LV vertex. Where that solution is within
   `rotational.LAP2_ZERO_RTOL` (1e-8) of its largest magnitude it counts as 0, so the point is free
   (as where it is exactly 0): its sign there is solver noise and would depend on the number of ranks
   (CHD3568301, 0.3.0: 19 RV vertices off `@uvc` by more than 0.1 on 1 and 2 ranks, 571 on 4).
7. **Valve bridges** (`uvc.bridges`, Bayer 2018 §2.9.2, on by default on a mesh with valves). The
   wall between the mitral and the aortic valve (LV) and between the tricuspid and the pulmonary
   valve (RV) is cut off with the CobivecoX cut and gets its own z (1.0 on the free-wall ring, 1.25
   on the septal ring), φ (−π at the inflow valve, +π at the outflow valve) and ρ. The ventricles'
   base is then the two rings and the valve rims outside the bridges. Details in
   [Valve bridges](#valve-bridges).

Where the paper and `@uvc` differ, and where this code differs from both, is listed in
[Differences](differences.md#uvc); the agreement with `@uvc` is measured
[below](#reference-comparison).

## Inputs

`compute(mesh, ffun, markers, ...)` takes a tetrahedral or hexahedral mesh
([Hexahedral meshes](hexahedral.md); P1 or higher geometry degree; the coordinates are P1, Q1 on
hexahedra, on the vertices; any unit, as tolerances are relative to the mean edge length),
its facet tags and the markers `name -> (tag, dim)`:

- `LV_ENDO`, `RV_ENDO` and `EPI` are required.
- The base is `BASE` or the four valves `MV`, `AV`, `TV`, `PV`. Without `BASE` and without
  bridges, every valve facet is the base, as in `@uvc`.
- `RV_SEPTUM` is optional (the septum is detected without it).
- `names` maps the keys (`lv_endo`, `rv_endo`, `epi`, `base`, `mv`, `av`, `tv`, `pv`, `rv_septum`) to
  the mesh's own marker names.

The meshes of cardiac-geometriesx can be used as they are.

**Mesh size.** The septum must have interior vertices down to the apex, or the junction curve does
not reach it and the rotational step raises a `ValueError`. On the UK Biobank mean shape this needs
`char_length` 3.5 mm or finer, 3 mm being the safest ([below](#ukb-mean-shape-char_length-at-most-35-mm)).
`@uvc` fails on the same meshes. Check a new kind of mesh at the size you intend to use.

## Options

| option | default | effect |
|---|---|---|
| `apex` | Cobiveco's apex | the point z starts from |
| `septum_method` | `"laplace"` | `"normals"`: Bayer's region growing; it falls back to `"laplace"` with a warning when the region covers less than 10 % or more than 70 % of the RV endocardium |
| `septum_seed` | the RV endocardial vertex nearest the LV endocardium | the seed of `"normals"` (needs it); give a point inside the septum, as the default can lie on the basal rim |
| `t_sept` | 0.005 | the threshold of `"normals"` on 1 − n·n′ (measured on geo1; the paper's 0.05 leaks over the whole RV) |
| `bridges` | the bridges whose valves the mesh has | `("lv", "rv")`, one of them, or `()`: no bridge, every valve facet is the base (`@uvc`) |
| `z_fronts` | `"single"` | the true shortest distance to the base (paper); `"per_source"`: `@uvc`'s one fast-marching front per base vertex (z differs by at most 0.0086) |
| `septum_point` | none | LV-only meshes: a point whose direction from the long axis is φ = 0 ([LV-only meshes](#lv-only-meshes)) |
| `anterior_point` | none | LV-only meshes: a point on the side of φ > 0 (the default is the anterior side by chirality) |
| `petsc_options` | `solvers.default_petsc_options` | PETSc options of every Laplace solve |

`septum_seed` and `t_sept` need `septum_method="normals"` (`compute` raises a `ValueError` otherwise, and the command line's `--septum-seed` and `--t-sept` an error).

The command line has the same options: `--apex X Y Z`, `--septum-method`, `--septum-seed X Y Z`,
`--t-sept`, `--bridges lv rv` / `--no-bridges` and `--z-fronts`, and for LV-only meshes
`--septum-point X Y Z` and `--anterior-point X Y Z`. An option of the other method is an error, and so
is an option of the other geometry (the septum options on an LV-only mesh, the two points on a
biventricular one).

## Result and info

`UVC.options` records the inputs; `UVC.laplace` holds the raw Laplace solutions (`nu`, `z`,
`lap1` to `lap4`). `UVC.info` (JSON-able, saved with the result) records what the computation chose
and every fallback it took. Each fallback also logs one warning (rank 0, logger
`cardiac_coordinates`); `compute` warns rather than fails where `@uvc` raises, except in these
cases, which raise a `ValueError` (on every rank): a side without an interface to the other (no
LV/RV interface), a septum with no interior vertex (no junction curve, [Inputs](#inputs)), a first
Laplace solution of φ that does not change sign or whose zero surface the apical line does not cut
in two, and an apex that cannot be reached from the base on the surface (apex not connected to the
base).

| key | meaning |
|---|---|
| `septum_method`, `septum_fallback`, `septum_empty`, `septum_area_fraction` | how the RV septum was found; a region-growing result outside 10 to 70 % falls back to the Laplace septum |
| `septum_seed`, `septum_t_sept` | with `"normals"` requested: the seed vertex of the region growing (`[x, y, z]`) and its threshold |
| `apex_method`, `apex`, `apex_vertex_excluded`, `apex_far_from_surface`, `apex_band_on_base` | the apex used; the apex vertex skipped as the geodesic's start (as `@uvc`); a given apex far from the surface; base vertices inside the apex band |
| `apex_epi`, `apex_nodes` | the epicardial LV-RV apex vertex the geodesic starts from (`[x, y, z]`); the number of vertices in the apex band |
| `geodesic_length`, `geodesic_points`, `geodesic_incomplete` | the geodesic of z; continued along vertices when its trace stopped above the base |
| `junction_split` (per curve: `threshold`, `pieces` or `pca`), `junction_split_reason`, `junction_fallback`, `junction_fallback_reason` | how each junction curve was cut into its anterior and posterior part; `pca` is `@uvc`'s fallback plane, with a warning, and `junction_fallback_reason` says why it was needed |
| `rv_interface_points`, `rv_interface_plus`, `rv_interface_minus`, `rv_interface_lap2_distance` | the RV's ±π/2 sets; the largest distance, in mean edge lengths, from an RV interface vertex to the LV vertex whose second Laplace value gives its sign |
| `rho_clipped` | the largest change made by clipping ρ to [0, 1] |
| `bridge_rho_clipped` | with valve bridges: the largest change made by clipping the bridges' ρ to [0, 1] |
| `base_from_valves` | True when every valve facet is the base (no bridge) |
| `bridges`, `bridges_shared_vertices`, `bridge_fallback` | per bridge: its counts and clipping, and `start_fallbacks`, the paths of its cut that took the fallback start search; the vertices on both bridges; per bridge whose cut failed: why (its valves are then the base) |

## Sources

- Bayer J, Prassl AJ, Pashaei A, et al. Universal ventricular coordinates: A generic framework for
  describing position within the heart and transferring data. Medical Image Analysis 45:83-93, 2018.
  doi:10.1016/j.media.2018.01.005. The method; where it is silent or ambiguous we follow `@uvc`.
- Cobiveco's MATLAB class `@uvc` ("Universal Ventricular Coordinates (according to Bayer 2018)"),
  Copyright (c) 2021 Steffen Schuler, Karlsruhe Institute of Technology, Apache License 2.0,
  <https://github.com/KIT-IBT/Cobiveco>. `uvc/split.py`, `transmural.py`, `apicobasal.py` and
  `rotational.py` are ported from it and changed (Python/dolfinx, MPI-parallel, rank-independent);
  each says so in a header, and `NOTICE` lists them. The geodesic (`uvc/geodesic.py`) is our own
  implementation of the published fast-marching and tracing algorithms that `@uvc` calls.
- The valve bridges' cut is the CobivecoX cut (Pankewitz et al. 2024) of this package
  (`bridges`), ported from Cobiveco v1.1.1.

## Reference comparison

`cardiac_coordinates.uvc.compute` follows the UVC of Bayer et al. (2018) as Cobiveco's MATLAB class
`@uvc` implements it, except where the paper and `@uvc` differ and the author decided for the paper
(z from one front, junction curves in two pieces; [Differences](differences.md#uvc)). We compare
with `@uvc` itself, run in Octave 8.4 (`scripts/uvc_reference/`, README there), on the same mesh with
the same inputs: our markers, our detected septum (geo1: `@uvc`'s own class 6 septum) and our apex,
written as `@uvc`'s point classes (1 base, 2 epicardium, 3 LV endocardium, 4 RV free wall, 5 the apex
vertex, 6 septum; on valve meshes every valve facet is class 1, as `@uvc` does). Meshes: Cobiveco's
example `geo1`, the pinned `biv_fine` ellipsoid, and the ten CobivecoX patients (valve meshes, the
valves taken as the base): 12 meshes, and the UKB mean shape at 3 mm, a 13th, which is not in the
test asset (its `@uvc` run is in `docs/results/uvc_reference.json` only).

**ν is identical on every vertex of all 13 meshes. ρ agrees to a median of 1e-9 with a handful of
single-vertex outliers. z agrees to 1e-4 to 3e-3 (median; at most 8.6e-3, and 1.17e-2 on one vertex of
CHD4918401): the difference of the one-front distance we compute and `@uvc`'s one front per base
vertex. φ agrees to 1e-5 in the LV on ten of the 12 meshes (CHD1055302 and CHD9100701 only when
`@uvc`'s arbitrary tie is given to us, see below) and, in the RV, but for at most 19 vertices per
mesh; on biv_fine and CHD5287101 (and ukb_mean at 3 mm) φ differs over the sector between our
two-piece cut of the junction curve and `@uvc`'s PCA plane, by design.** The numbers are
|ours − theirs| per vertex (φ as the angle difference, wrapped to [−π, π]; ν mapped to −1/+1);
`junction split` is how each junction curve (epicardial / endocardial) was cut in anterior and
posterior (`threshold` loop, two large `pieces`, or the `pca` plane that is `@uvc`'s fallback:
`@uvc` takes the PCA plane wherever we take `pieces`); "max at" is the distance of the vertex with the
largest error from the apex or the septum, h the mean edge length. Serial run, 2026-12-02 (`@uvc`
results of 2026-12-01, unchanged), `docs/results/uvc_reference.json` has the rest (bands of the
distance to the septum and to the apex, counts above 1e-4 to 1e-1, per side).

| mesh | vertices | h | junction split | ν ≠ | z: median / p95 / max | max at | ρ: median / p95 / max | max at | φ: median / p95 / max | max at |
|---|---|---|---|---|---|---|---|---|---|---|
| geo1 | 61 885 | 1.69 | threshold / threshold | 0 | 3.3e-03 / 4.7e-03 / 7.6e-03 | 2.6h from the apex | 3.3e-09 / 3.5e-08 / 1.6e-01 | apex vertex | 4.6e-07 / 2.9e-06 / 3.4e-06 | interior |
| biv_fine | 4 553 | 0.30 | pieces / pieces | 0 | 2.9e-04 / 2.2e-03 / 3.0e-03 | 3.3h from the apex | 0 / 2.3e-08 / 6.1e-02 | apex vertex | 5.2e-02 / 9.0e-01 / 3.1e+00 | 0.8h from the apex |
| ukb_mean (3 mm) | 9 834 | 3.34 | pieces / threshold | 0 | 1.6e-03 / 2.3e-03 / 2.5e-03 | 3.3h from the septum | 0 / 1.5e-08 / 2.3e-07 | interior | 1.1e-04 / 6.8e-02 / 3.1e+00 | 1.3h from the septum |
| CHD0017001 | 158 497 | 1.28 | threshold / threshold | 0 | 1.4e-04 / 2.1e-04 / 2.3e-04 | interior | 7.4e-10 / 2.8e-08 / 8.9e-02 | 0.8h from the septum | 5.5e-07 / 5.0e-06 / 1.4e+00 | 0.8h from the septum |
| CHD0033401 | 180 965 | 1.28 | pieces / pca | 0 | 5.2e-04 / 2.7e-03 / 8.6e-03 | 3.1h from the apex | 4.5e-10 / 2.7e-08 / 1.5e-06 | interior | 1.7e-06 / 1.4e-05 / 1.4e-05 | interior |
| CHD1055302 | 138 815 | 1.27 | threshold / pca | 0 | 4.4e-04 / 1.3e-03 / 1.3e-03 | interior | 0 / 2.8e-08 / 2.7e-07 | interior | 9.7e-03 / 5.9e-02 / 3.1e+00 | 0.7h from the apex |
| CHD3568301 | 230 301 | 1.29 | threshold / pca | 0 | 4.6e-05 / 3.8e-04 / 6.4e-04 | interior | 2.4e-09 / 4.5e-08 / 2.9e-02 | 1.2h from the septum | 2.6e-06 / 3.3e-03 / 1.5e+00 | 1.1h from the septum |
| CHD3667101 | 170 204 | 1.28 | threshold / pca | 0 | 1.9e-03 / 3.0e-03 / 5.8e-03 | apex vertex | 1.5e-09 / 2.7e-08 / 2.4e-05 | interior | 6.6e-07 / 4.3e-06 / 6.1e-01 | 0.9h from the septum |
| CHD4918401 | 123 301 | 1.27 | pieces / pca | 0 | 2.1e-03 / 4.1e-03 / 1.2e-02 | 2.6h from the apex | 4.8e-12 / 2.8e-08 / 1.4e-02 | 1.0h from the septum | 8.3e-07 / 8.4e-06 / 9.2e-06 | interior |
| CHD5287101 | 182 922 | 1.28 | pieces / threshold | 0 | 7.4e-04 / 3.5e-03 / 4.0e-03 | interior | 0 / 2.8e-08 / 2.5e-02 | 1.0h from the septum | 6.2e-03 / 2.7e-02 / 3.1e+00 | 2.7h from the apex |
| CHD5762701 | 146 658 | 1.27 | threshold / pca | 0 | 6.5e-04 / 1.2e-03 / 1.4e-03 | interior | 1.8e-10 / 3.4e-08 / 1.2e-06 | interior | 1.1e-06 / 9.5e-06 / 1.0e-05 | interior |
| CHD7552902 | 176 694 | 1.28 | threshold / pca | 0 | 1.2e-04 / 1.0e-03 / 1.3e-03 | interior | 1.1e-09 / 5.1e-08 / 1.1e-01 | 0.9h from the septum | 7.9e-07 / 1.0e-05 / 1.1e-05 | interior |
| CHD9100701 | 166 059 | 1.27 | threshold / pca | 0 | 8.3e-04 / 3.4e-03 / 4.2e-03 | interior | 0 / 2.8e-08 / 2.5e-05 | interior | 1.7e-02 / 8.1e-02 / 3.1e+00 | 3.6h from the apex |

### z: one front, a smooth difference

`@uvc` runs one fast-marching front per base vertex; we run one front from all base vertices (the
true shortest distance, Bayer 2018 §2.4). The geodesic length differs slightly, so z is rescaled
by a nearly constant factor: a median of 1e-4 to 3e-3 and a 99th percentile of at most 5e-3 on every
mesh, at most 8.6e-3 but for one vertex (CHD4918401, 1.17e-2, 2.6h from the apex). The reference test
checks z of the default run against these numbers and, in a second run with `z_fronts="per_source"`
(`@uvc`'s fronts), against the old tight bounds: median 2.9e-6, 95th percentile 2.3e-5, 99th
percentile 3.4e-4. The few vertices of that run above 1e-3 are within 4.1h of the apex: `@uvc`
samples 8.5e-17 where the Laplace solution is 0 at the apex band, which adds an entry to its
interpolation table (geo1 8.7e-3, CHD4918401 9.3e-3, CHD3667101 6.4e-3). `@uvc`'s z is NaN at 2 to 6
vertices on four patients (outside its interpolation table); ours is clamped and finite; they are
left out of the statistics and counted (`n_nan`).

### ρ: the bulk agrees to the solver tolerance, the outliers are single vertices

The table's ρ (and `docs/results/uvc_reference.json`) was measured before ours was clipped to [0, 1].
Since then the comparison clips `@uvc`'s ρ too; that changes biv_fine only (6.1e-2 to 5.1e-7). Before
clipping, both codes leave [0, 1] by the same amount, to 1.3e-9 on the ten patients (0.0015 to 0.28).

Away from the septum and the apex vertex, ρ agrees to 1.2e-6 at most (beyond 4h of the septum, all
12 meshes). The outliers:

- **ρ at the apex vertex** (geo1 0.16: 1.0 against 0.84; biv_fine 0.061: 1.0 against 1.06).
  `@uvc` gives the class 5 apex vertex no value in the RV transmural solve (its RV epicardium is
  class 2 only, `computeTransmural.m`), so the vertex is free there and solved, even beyond 1.
  We give it the epicardial value 1, as the paper's apex is an epicardial point.
- **ρ at one vertex next to the septum** on five patients (CHD0017001 0.089, CHD7552902 0.11,
  CHD3568301 0.029, CHD5287101 0.025, CHD4918401 0.014; 0.8 to 1.2h from the septal surface). These
  are exact equal-distance ties in the nearest-vertex fill of the vertices outside their side's
  submesh (7 of 7 traced); at most 2 vertices per mesh are above 1e-2.

### φ: the junction curve, and `@uvc`'s tie

The junction curves are cut in an anterior and a posterior part. A curve in one piece is cut by a
threshold loop, as in `@uvc`. A curve in several pieces is cut by `@uvc` with the plane through its
point of lowest z Laplace. We split it into its two large pieces when exactly two are large (the
apex vertex cuts the curve into its anterior and posterior half) and take `@uvc`'s plane only
otherwise. Why: on the apex band the z Laplace is exactly 0, so the plane's point is the first of 3
to 5 ties in `@uvc`'s own point order (the order of VTK's cells; no partition-independent rule
reproduces it), while the two pieces are tie-free. A guard keeps this to the apex: the pieces are used only if the gap between them is at
the apex, both gap ends within 0.4 of the curve's z Laplace range above its lowest value (measured:
0.0 for ukb_mean at 3 mm, CHD0033401, CHD4918401 and CHD5287101, 0.25 and 0.28 for biv_fine, whose
coarse mesh makes the gap one edge wide); otherwise the PCA plane and a warning.

The consequence is in the table. Where a curve is split in two pieces φ moves away from `@uvc`'s
over the sector between the two cuts: biv_fine 2014 vertices above 0.1 of 4553, CHD5287101 1089
of 182 922, ukb_mean at 3 mm 327 of 9 834 (up to π); on CHD0033401 and CHD4918401 the two cuts
are the same to 1e-5. With `@uvc`'s plane and tie forced on our side (the test's second run) φ agrees
again to 1e-5 on these meshes (biv_fine 1.6e-6 max, CHD0033401 1.4e-5). The two-piece split also gives a slightly lower anterior-positive fraction than the PCA plane on biv_fine (the
posterior third of the LV has φ < 0 on 0.913 of its vertices, 1.0 before; the test bound is 0.88).

Where a curve still takes the PCA plane the tie still matters: CHD1055302 and CHD9100701 differ from
`@uvc` on 2796 and 5157 vertices (up to π) with our choice (the lowest canonical id). Forcing
`@uvc`'s point on our side makes φ agree there:

| mesh | φ median / p95 / max, ours' own choice | with `@uvc`'s choice (test only) |
|---|---|---|
| CHD1055302 | 9.7e-3 / 5.9e-2 / 3.1 | 2.1e-7 / 3.3e-6 / 0.47 (one RV vertex) |
| CHD9100701 | 1.7e-2 / 8.1e-2 / 3.1 | 1.0e-6 / 8.3e-4 / 3.1 (6 RV vertices above 0.1) |

The with-tie numbers are test-only (`tests/reference/test_uvc_reference.py`, `DEFAULT_TIE` and
`APEX_TIE`); `compute` does not take `@uvc`'s point. The other meshes that take the PCA plane do
not depend on the tie (CHD0033401's endocardial curve, CHD3568301, CHD3667101, CHD4918401,
CHD5762701, CHD7552902), and φ in the LV agrees to 1e-5. In the RV a few vertices (up to 19 per
mesh, CHD3568301) are in the other ±π/2 set, which moves φ by about 1e-3 elsewhere in the RV
(CHD3568301 p95 3.3e-3). Four of 23 traced are the same fill ties as for ρ; the rest are not
traced. The bound in the test is the count of vertices above 0.1 (`PHI`).

### UKB mean shape: char_length at most 3.5 mm

The UKB mean shape (ED, with valves) needs a mesh of `char_length` 3.5 mm (mean edge length 3.75
mm) or finer; 3 mm (about 9 800 vertices, h 3.3 mm) is the safest. Coarser meshes have no septal interior
vertex in the apical half, so the junction curve stops at z = 0.23 to 0.55 instead of 0 and never
reaches the apex: the first zero surface is not cut in two by the apical line and the rotational
step raises a `ValueError`. The sweep (ours and `@uvc` alike, `@uvc` fails in the same step):

| char_length / h (mm) | vertices | `compute` | `@uvc` | lowest z on the junction | φ against `@uvc`, > 0.1 (old PCA rule) |
|---|---|---|---|---|---|
| 5 / 4.85 | 3 713 to 3 865 | fails (some meshes run through) | fails | 0.55 | |
| 4.5 / 4.46 | 4 481 | fails | fails | 0.43 | |
| 4 / 4.21 | 5 381 | fails | fails | 0.23 | |
| 3.5 / 3.75 | 7 209 | runs | runs | 0.00 | 163 |
| 3 / 3.34 | 9 834 | runs | runs | 0.00 | 0 |
| 2.5 / 2.88 | 14 839 | runs | runs | 0.00 | 219 |
| 2 / 2.39 | 24 674 | runs | runs | 0.00 | 0 |
| 1.5 / 1.83 | 50 282 | runs | runs | 0.00 | 448 |

(The sizes are from the investigation of 2026-12-01; the 5 mm mesh is not the same on every gmsh
run, 3713 to 3865 vertices, so that one size sometimes runs through and cannot be a test.) The φ
column is the old rule (PCA plane in both codes); the differences at 1.5, 2.5 and 3.5 mm are the
tie. ν, z and ρ match `@uvc` at every size that runs (z ≤ 5e-4, ρ ≤ 0.023 with `@uvc`'s fronts).
With `bridges=()` the same step raised (fewer than 3 points for the apical PCA plane) on one fresh
3 mm mesh, in the docs build of 2026-12-03 (CI's gmsh), while 30 local fresh 3 mm meshes ran with and
without bridges; the cause is not yet investigated. No change of the rules was found that rescues 4 to 5 mm (two pieces, the paper's apical band for
the septal cut, both: all still fail, since the failure is upstream of the split). A junction
defined from the faces between LV and RV cells rather than from interior vertices is the likely
robust fix and is not done. The slow test runs `compute` on the 3 mm mesh and checks the ranges (gmsh's 3 mm mesh varies by a few
vertices from run to run). ρ is clipped to [0, 1] (`info["rho_clipped"]`): on eleven such meshes its
Laplace solution leaves [0, 1] at a few vertices on eight, down to −0.26; `@uvc` has the same values to 2e-7
on the two worst, except at the RV apex vertex.

### Reproduce

`scripts/uvc_reference/README.md` has the commands. Octave takes 15 s (geo1) to 3 minutes per mesh
and `compute` 1 to 26 s. The slow test `tests/reference/test_uvc_reference.py` compares with the
`@uvc` results stored in the release asset `test-data-v2` (16.1 MB, `uvc_reference.tar.gz`: per mesh
the values `tv`, `tm`, `ab`, `rt` of `@uvc` in the mesh's vertex order, with a checksum of the
vertices; the UKB mean shape is not in it) in two runs: the default (bounds per mesh from the table
above, about twice the measured value; outlier counts as measured) and one with `@uvc`'s fronts, PCA
plane and ties (the tight bounds of the first comparison). It checks the location of each outlier
vertex, with the measured values in its comments.

## Published UVC fields (KCL/CARP pipeline)

The comparison with `@uvc` above checks the port on the same mesh and inputs. To see how close our
UVC come to fields made by the original KCL/CARP pipeline, we compare with a published cohort, on
its meshes, with inputs derived from its element tags.

**On five meshes of Rodero et al. (2021), ρ agrees to a median of 0.03 in the LV and 0.01 in the RV,
z to 0.02 to 0.06, ν on 98 % of the vertices, and φ to a median of 0.2 to 0.5 rad (12 to 27°), with
the same sign convention. The differences are systematic, not noise: they come from the inputs and
from choices the two pipelines make differently, and they are one to several orders of magnitude
larger than the differences to `@uvc` above.** Use these numbers as the expected disagreement when you mix our
UVC with KCL/CARP UVC fields; do not expect vertex-level agreement.

**Data.** "Virtual cohort of adult healthy four-chamber heart meshes from CT images", Zenodo record
4590294 (doi:10.5281/zenodo.4590294, version 1.0.0), licence CC BY 4.0; please cite Rodero C,
Strocchi M, Marciniak M, et al., PLoS Comput Biol 17(4):e1008851, 2021. Twenty four-chamber meshes
(mean edge length 1.05 mm on the ventricles) with point data ρ, φ, Z and V on the ventricles. The
script `scripts/uvc_published/compare_published.py` downloads the cases at run time (54 to 103 MB
each; nothing is redistributed), checks their size and MD5, and runs serially in 60 to 95 s per case
after the download. We ran five cases (05, 07, 12, 15, 18), chosen as the smallest downloads; the
other cases run with `--cases`.

**Inputs from their tags.** The ventricles are the cells tagged LV or RV myocardium (1, 2). A facet of
their boundary is `BASE` where it touches the mitral or tricuspid valve-plane cells (7, 8). Their Z is
1 there and 0.62 to 0.93 on the aortic and pulmonary valve planes, so their base is the MV and TV, as
the record says. Facets on the aortic and pulmonary valve planes (9, 10) are left unmarked (free in
every solve). Facets on any other tissue (atria, aorta, pulmonary artery, inlet borders) are `EPI`
(their ρ is 1 on the atria, aorta and pulmonary artery). The remaining free surface falls into three connected parts: the largest is
`EPI`, and of the other two, the one on LV cells is `LV_ENDO` and the other `RV_ENDO`. `compute` then
runs with its defaults (septum by the ridge Laplace, Cobiveco's apex, no bridges: there are no valve
markers, and their Z is at most 1). Conventions: their V is our ν (−1 LV, +1 RV); their φ has our sign
(the opposite sign gives a median difference of 1.6 to 1.9 rad); φ differences are wrapped to
[−π, π].

| case | vertices | ν ≠ V | z LV: median / p95 | z RV | ρ LV | ρ RV | φ LV | φ RV |
|---|---|---|---|---|---|---|---|---|
| 05 | 220 983 | 5 060 (2.3 %) | 0.044 / 0.107 | 0.057 / 0.084 | 0.027 / 0.121 | 0.008 / 0.074 | 0.418 / 0.838 | 0.207 / 0.644 |
| 07 | 239 537 | 4 432 (1.9 %) | 0.042 / 0.112 | 0.018 / 0.079 | 0.027 / 0.112 | 0.006 / 0.064 | 0.345 / 0.913 | 0.259 / 0.588 |
| 12 | 235 068 | 3 681 (1.6 %) | 0.060 / 0.117 | 0.054 / 0.087 | 0.031 / 0.123 | 0.008 / 0.079 | 0.315 / 0.774 | 0.294 / 0.649 |
| 15 | 241 926 | 3 764 (1.6 %) | 0.050 / 0.126 | 0.024 / 0.087 | 0.030 / 0.102 | 0.005 / 0.073 | 0.463 / 1.145 | 0.466 / 1.217 |
| 18 | 218 077 | 4 213 (1.9 %) | 0.060 / 0.124 | 0.047 / 0.086 | 0.029 / 0.116 | 0.006 / 0.079 | 0.364 / 0.876 | 0.302 / 0.733 |

|ours − theirs| per vertex, LV and RV by their V, on the vertices where ν = V; φ in rad.
`docs/results/uvc_published.json` has p99, max, the signed medians, the φ ranges and a second run
with their apex (2026-12-02).

What differs, and why:

- **ν.** The 1.6 to 2.3 % of vertices where ν ≠ V lie within 1 to 5 mm of their LV/RV interface (case
  18). Their V follows the element tags (the septum is LV myocardium); ours is the Laplace split at
  0.51. The two interfaces are a few cells apart, by construction.
- **ρ.** Ours is higher in the LV by a median of 0.024 to 0.029 (signed). The surfaces are the same,
  but where the septum ends and how the LV/RV interface is treated (ρ = 1 on it in the LV, as `@uvc`)
  depend on each pipeline's split.
- **z.** Ours is lower by a median of 0.01 to 0.06 (signed), and correlates with theirs at 0.965 to
  0.994 per ventricle. Their apex is not ours: their Z is 0 on a cluster of 22 to 47 LV vertices
  through the wall, 17 mm from Cobiveco's apex on case 18. Giving `compute` their apex (the mean of
  the cluster's epicardial vertices) does not reduce the difference (LV median 0.045 to 0.072). So
  the difference is in how z is built from the apex (the geodesic and its normalisation, the apex
  band). The record does not describe this, and we cannot check it.
- **φ.** The sign and the ±π cut at the LV free wall agree. The difference is largest on the
  posterior side of the septum (case 18: a median of 0.5 to 0.6 rad where their φ is between −2 and 0,
  0.09 to 0.15 where it is above 1). This is where the junction curves and the septum's extent set
  the ±π/2 and 0 boundaries, and both are found differently: their septum and junctions come from
  their own pipeline (we have no surface tags for them), ours from the ridge Laplace and the
  Laplace split. Their RV φ is not bounded by ±π/2 (its range runs from −1.6 to −1.2 at the
  lowest up to 1.5 to 1.8 at the highest), so their RV φ may not have the ±π/2 interface values of Bayer 2018 and `@uvc`.

**A KCL patient mesh with CARP UVC** (point data `COORDS_PHI`, `COORDS_RHO`, `COORDS_Z`, element tags
1, 3, 4) is an LV-only mesh: one endocardial and one epicardial surface, 67 cm³, 120 681 vertices and
615 323 tetrahedra. Its tags 1, 3 and 4 are tissue classes inside the LV wall, not ventricles: each
spans the whole range of ρ. BiV UVC does not apply; it is compared with the
[LV-only UVC](#lv-only-meshes) below. The script reports the surface counts (`--kcl`).

**On this mesh the LV-only UVC agrees with CARP's ρ to a median of 0.015, z to 0.049 and φ, after the
best constant rotation, to 0.19 rad (11°).** It has no surface tags, so we recovered them from CARP's
own fields: a facet of the boundary is `EPI` where all three vertices have ρ = 1, `LV_ENDO` where
they have ρ = 0 and `BASE` where they have z = 1 (all within 1e-6; the base first). This gave 38 866
`EPI`, 30 417 `LV_ENDO` and 6 348 `BASE` facets and no facet in two classes, and 7 facets, at the rims,
in none: the surfaces are recovered cleanly. There is no septum or valve marker, so the clue is
`"fixed"` and φ = 0 is the global x axis; `info["phi_anchor"]` has the chirality rule and the
centreline has 20 bins. The computation takes 5 s serially.

| field | |ours − CARP|: median / p95 | note |
|---|---|---|
| z | 0.049 / 0.116 | correlation 0.990 |
| ρ | 0.015 / 0.055 | |
| φ | 0.188 / 0.536 rad | after a constant rotation of −2.89 rad (−165°) of ours against CARP's, the sign as CARP's |

CARP's φ has our sign convention: with the opposite sign the median is 1.41 rad (the best rotation for
each sign). The rotation is the offset between our fixed φ = 0 and CARP's, which the markers cannot
give; a `septum_point` in CARP's φ = 0 direction removes it. The z difference is of the size of the
published-cohort comparison above, whose differences come from the apex and the normalisation of z.
The check is a scratch script and is not part of the package.

## LV-only meshes

**A mesh with the left ventricle alone gets a UVC in which z and ρ are those of the BiV UVC and φ is a
plain angle around the centreline of the LV cavity.** Bayer et al. (2018) and `@uvc` need both
ventricles; this definition of φ has no paper or code ([Differences](differences.md#lv-only-uvc)).
Use it for LV-only models, such as the KCL patient mesh [above](#published-uvc-fields-kclcarp-pipeline). The demo [LV-only UVC](/demos/uvc_lv_only.py)
runs it on the UK Biobank LV and on an LV ellipsoid.

**Inputs and detection.** A mesh without an `RV_ENDO` marker is LV-only (`info["geometry"]` is `"lv"`,
else `"biv"`; there is no flag). It has `LV_ENDO` and `EPI`, and `BASE` or both `MV` and `AV`. The two
surfaces that faced the cut-away RV, `RV_SEPTUM` and `SEPTAL_BRIDGE`, are optional and are the anchor of
φ. `TV`, `PV` and `RV_ENDO` are an error: that is a BiV mesh with a marker missing or renamed. If
boundary facets carry none of the markers (a BiV mesh whose `RV_ENDO` was forgotten), one warning gives
their number (`info["untagged_boundary_facets"]`); the mesh is still computed as LV-only. `names` also
maps `septal_bridge`.

**What is computed.**

- **z** as in the BiV UVC: the Laplace solution from the apex to the base and the geodesic that
  normalises it. The apex is the epicardial vertex farthest from the base along the long axis, or
  `apex` snapped to the nearest epicardial vertex. A given `apex` more than 3 mean edge lengths from
  the epicardium is warned about and recorded in `info["apex_far_from_surface"]`, as in the BiV UVC.
- **ρ** as in the BiV UVC: 0 on `LV_ENDO`, 1 on the other surfaces but the base. At a rim, a vertex on
  `LV_ENDO` and `EPI` is 1 and a vertex on `LV_ENDO` and an RV-facing surface is 0 (as in the BiV UVC).
- **ν** is −1 everywhere, and `septum_facets` is empty.
- **The LV bridge** (MV to AV) is cut off by default as in the BiV UVC, with its own z (1 to 1.25), ρ
  and φ (−π at the MV, +π at the AV). `bridges=()` keeps the valves in the base.
- **φ** is the angle around the long axis, measured at each z from the centreline.

**The anchor: what φ = 0 means.** φ = 0 is the direction from the long axis to the first clue that is
available. `info["phi_anchor"]["clue"]` says which:

| clue | φ = 0 points to | when |
|---|---|---|
| `"user"` | the point `septum_point` | the option is given |
| `"rv_septum"` | the area centre of the `RV_SEPTUM` facets, else of `SEPTAL_BRIDGE`: the mid-septum | one of the markers is present |
| `"aortic_valve"` | the area centre of the `AV` facets | there is no such septum marker |
| `"fixed"` | the global x axis, the global y axis when x is within 25° of the long axis | nothing else; one warning, since φ = 0 then has no anatomical meaning |

A surface without area or whose centre lies on the long axis is skipped (one warning,
`info["phi_anchor"]["skipped"]`). The direction is the offset of the point from the straight long axis
through the centre of area of the LV endocardium, with its axial part removed; a `septum_point` on the
axis raises a `ValueError`. φ then follows the clue's side of the heart, so the same mesh gives a
different φ with a different clue: compare φ of two LV-only results only with the same clue.

**The sign.** Anterior is φ > 0, as in the BiV UVC. Hearts are not mirror images, so the side is fixed
by the chirality of the heart: anterior is the side of the cross product of the anchor direction and
the base-to-apex direction (`CHIRALITY` = +1). We measured it against the BiV UVC on two BiV meshes,
with the BiV septum centre as the anchor; the rule gives the sign of the BiV φ on 0.95 of the LV
vertices with |φ| between 0.3 and 2.8 (0.94 on a BiV ellipsoid, 0.96 on the UK Biobank mean shape;
the opposite sign 0.06 and 0.04). The rest is where the plain angle and the BiV φ differ (see *Plain angle and BiV φ* below).
`anterior_point` overrides the rule: its side is φ > 0 (`info["phi_anchor"]["sign_rule"]` is then
`"anterior_point"`, else `"chirality"`). A point in the plane of the long axis and the anchor direction
gives no side and raises a `ValueError`.

**The sign check.** With the `"rv_septum"` clue and no `anterior_point`, and an `AV` marker, the centre
of the aortic valve lies anterior of the septum, so its φ must be positive. If it is not, the mesh may be
mirrored and one warning says so (pass `anterior_point` to override); the sign is kept and the result is in
`info["phi_anchor"]["phi_sign_check"]`. The other clues and a given `anterior_point` need no check.

**The centreline.** At each z the centre of the cavity is the area-weighted centre of the LV
endocardial facets in a bin of z; φ is then the angle around the line through these centres (linear in z
between them, constant outside), so that it follows a curved ventricle. The bins:

- N = max(3, min(20, floor(L / (2h)))) equal bins of z in [0, 1], with L the extent of the LV
  endocardium along the long axis and h the mean edge length. The bin count adapts because a bin
  narrower than the mesh holds a ragged piece of the ring whose centre is off the axis by a fraction
  of h: with 20 bins on an LV ellipsoid at 3 mm the largest error of φ was 0.40 rad, with 4 it is 0.11
  rad next to the apex and 0.04 rad elsewhere. The count used is `info["centreline_levels"]` (4 on the
  ellipsoid, 13 on the UK Biobank LV, 20 on the KCL mesh above).
- A facet goes to the bin of its mean z. A facet with any vertex at z > 1 (on the bridge) goes to none.
- Above the last bin whose facets leave no angular gap wider than 60° around the long axis (the
  bridge leaves only part of the ring in the top bins), the centre is held at that bin's.
- A vertex within 1e-6 mean edge lengths of the centreline (`ON_AXIS`) has no angle: it takes the circular mean of
  its neighbours' angles.

**Plain angle and BiV φ.** The BiV φ is the solution of Laplace problems between the LV's interface
to the RV and its free wall; the LV-only φ is a geometric angle. They agree in sign over most of the
LV (0.95 above) but are not the same function, and **not comparable near the septum**, where the BiV
φ is pinned at ±π/2 on the RV insertions and the plain angle is not. Do not mix the two in one analysis.
**φ jumps at the bridge:** on the ventricle φ runs from −π to π around the free wall, and on the LV
bridge from −π at the MV to +π at the AV, so φ is discontinuous where the bridge meets the ventricle,
as in the BiV UVC.

**Conversion to Cobiveco.** `uvc.to_cobiveco(result)` returns the fields `ab`, `tm`, `tv`, `rt`,
`rtSin`, `rtCos` and, with a bridge, `bridge`, as P1 functions on the mesh, without any new
computation. It raises a `ValueError` for a BiV result. `rt` takes φ = 0 for the mid-septum, which
holds when φ is anchored on the septum (clue `rv_septum` or `user`); with the `aortic_valve` or
`fixed` clue `rt` is shifted by the angle between that anchor and the septum (about 0.05 with the
AV on the UKB LV), and `to_cobiveco` warns.

| Cobiveco | from the LV-only UVC |
|---|---|
| `ab` | `z` on the ventricle; `1 + 2 (z − 1)` on the bridge (z in [1, 1.25] becomes [1, 1.5]) |
| `tm` | `1 − ρ` (Cobiveco's `tm` is 1 on the endocardium) |
| `tv` | 0 |
| `rt` | `(5/6 − φ / 2π) mod 1` on the ventricle (the septal anchor, φ = 0, is Cobiveco's mid-septum, 5/6); `1.25 + φ / 4π` on the bridge (1.0 at the MV, 1.5 at the AV) |
| `rtSin`, `rtCos` | `sin(2π rt)`, `cos(2π rt)` everywhere, the bridge included (as CobivecoX stores them) |
| `bridge` | the UVC `bridge` |

**rt runs against φ.** We measured the direction on the LV of a CobivecoX case (φ anchored at the BiV
septum centre): of the 338 604 mesh edges between ventricle vertices with |φ| > 0.5 that change in both
`rt` and φ, `rt` and φ rise together on 1.5 % and in opposite directions on 98.5 %. So `rt` falls as φ
rises, hence the minus sign.

The `info` keys of an LV-only result are `geometry`, `phi_anchor` (`clue`, `direction`, `centre`,
`sign`, `sign_rule`, `chirality`, and `skipped`, `surface` and `phi_sign_check` where they apply),
`centreline_levels`, `centreline_held_from` (the z from which the centre is held; null if nowhere),
`apex_method` and `apex`, the z entries `apex_epi`, `apex_nodes`, `geodesic_length` and
`geodesic_points`, `rho_clipped`, `untagged_boundary_facets`, and the bridge entries (with
`bridge_rho_clipped`) and
`base_from_valves` as for the BiV UVC. On an LV-only mesh `laplace` holds `z` only.

## Valve bridges

On a mesh with the four valves, `compute` cuts off both valve bridges of Bayer et al. (2018, §2.9.2)
by default: the LV bridge (the wall between the mitral and the aortic valve, with the aortic root,
`UVC.bridge` = 1) and the RV bridge (the wall between the tricuspid and the pulmonary valve, with the
RV outflow tract, `UVC.bridge` = 2). Each gets its own z, φ and ρ: z = 1.0 on the ring touching the
free wall and 1.25 on the ring touching the septum, φ = −π on the mitral / tricuspid and +π on the
aortic / pulmonary side, so z > 1 only in the bridges. `bridges=()` keeps all valve facets as the base,
as `@uvc` does; the reference comparison above runs so. `bridges=("lv",)` or `("rv",)` cuts one bridge
only. The rings are not placed by hand as in the paper: they are the two cut faces of the CobivecoX
cut (the septal one is the one nearer the septal surface), and each bridge is grown by a one-cell
collar around its outflow valve (AV, PV), so that every outflow vertex belongs to it. The rules, and
why a rule per vertex does not work, are in
[Differences](differences.md#valve-bridges-bayer-2018-292-rings-from-the-cobivecox-cut).
There is no reference to compare with (`@uvc` has no bridges); the checks are the values the paper
states, continuity at the free-wall ring, robustness and rank independence (`tests/uvc/test_bridges.py`).

### LV bridge

**The cut succeeded on all ten CobivecoX patients and on all 59 fresh UKB meshes at 3 mm tried with the
start-search fallback (39 BiV, 20 LV-only; 2026-12-03).** The authors' start search alone failed on one
of each (an MV start point, its new end 1.41 and 1.34 h away), and on 3 of 20 BiV and 4 of 20 LV-only
meshes in an earlier sample (2026-12-02). **On every mesh it cut:**

- **z** spans exactly [1, 1.25] in the bridge, with the ring values exact, and stays at most 1 (+1e-10)
  off the bridge.
- **φ** is exactly −π on the mitral rim and +π on every AV vertex.
- **ρ** in the bridge spans [0, 1].
- **The two cut faces** are told apart by a clear margin of distance to the septum on all but one
  patient.

Where the authors' start search finds no vertex near a start point, the fallback start search of the
CobivecoX cut chooses that path's ends (one warning per path, recorded in
`info["bridges"]["lv"]["start_fallbacks"]`; [Differences](differences.md#cobivecox-without-base-ukb-meshes)).
Where the cut still fails, `compute` warns, records the reason in `info["bridge_fallback"]` and keeps
the valve facets as the base.

| mesh | bridge vertices: cut, with collar | ring: septal / free wall / collar | mean distance to the septum, septal / free-wall face (mm) | AV vertices in the bridge: cut, with collar | free-wall ring: max z jump on an edge |
|---|---|---|---|---|---|
| CHD0017001 | 1766, 2191 | 112 / 151 / 161 | 13.8 / 23.6 | 153, 343 of 343 | 0.012 |
| CHD0033401 | 1509, 1847 | 103 / 126 / 141 | 15.1 / 21.4 | 147, 326 of 326 | 0.013 |
| CHD1055302 | 1082, 1390 | 72 / 77 / 123 | 10.1 / 10.9 | 128, 285 of 285 | 0.006 |
| CHD3568301 | 2258, 2694 | 120 / 158 / 176 | 13.6 / 18.6 | 171, 400 of 400 | 0.015 |
| CHD3667101 | 1332, 1705 | 62 / 182 / 158 | 3.5 / 23.8 | 143, 338 of 338 | 0.009 |
| CHD4918401 | 1616, 1961 | 79 / 108 / 132 | 7.8 / 18.8 | 154, 326 of 326 | 0.010 |
| CHD5287101 | 1598, 1876 | 128 / 93 / 125 | 6.8 / 17.7 | 129, 276 of 276 | 0.013 |
| CHD5762701 | 1833, 2155 | 98 / 126 / 130 | 9.9 / 20.2 | 133, 294 of 294 | 0.011 |
| CHD7552902 | 1478, 1857 | 90 / 77 / 169 | 12.0 / 22.2 | 170, 371 of 371 | 0.008 |
| CHD9100701 | 2426, 2745 | 166 / 173 / 135 | 7.6 / 15.2 | 134, 297 of 297 | 0.015 |
| UKB mean, 3 mm (one mesh) | 314, 369 | 35 / 33 / 37 | 8.4 / 15.2 | 27, 45 of 45 | 0.032 |
| UKB mean, 3 mm (8 fresh meshes) | 294 to 335, 355 to 394 | | | 43 to 49 of 43 to 49 | |
| UKB LV-only, 3 mm (one mesh) | 317, 374 | 34 / 35 / 41 | 5.8 / 12.4 | 28, 44 of 44 | |

Every cut surface is in exactly two parts with no island. The cut's vertices are those of CobivecoX's LV
bridge cells (`split_bridges`' `lv_cells`) on all ten patients, and the septal face is the one CobivecoX
calls septal (further along its left-right axis) on all ten. What the table shows:

- **The septal and free-wall faces are far apart except on CHD1055302** (10.1 against 10.9 mm): there
  the choice rests on a 0.8 mm margin; check it if that patient's bridge matters.
- **The free-wall ring is continuous.** z is 1 on it from both sides, and no edge from it jumps by more
  than 0.015 on the patients and 0.032 on the UKB mean shape (an edge of z near the base is 0.01 to 0.025
  there). The septal face steps from about 1 to 1.25, as in the paper.
- **The collar's ring is free in the bridge's z**: it takes 1.001 to 1.248 there on the patients, so it
  is a step of up to 0.25 against the ventricle's 1. A label there would switch from 1 to 1.25 inside
  the one-cell collar.
- **φ is not continuous across the ring.** The bridge's φ (−π along the mitral side to +π at the aortic
  side) replaces the ventricle's φ on the ring vertices, and the P1 field joins the two values across
  the one cell layer next to the ring.
- **ρ in the bridge** is solved on the bridge with 0 on the LV endocardium, 1 on its outer surface (EPI,
  or BASE as on the patients) and the ventricle's ρ on the ring. It spans [0, 1] on all meshes, and the
  ventricle's ρ is that of `bridges=()` exactly.
- **Clipping.** z and φ in the bridge are clipped to [1, 1.25] and [−π, π], because the discrete
  maximum principle fails on obtuse tetrahedra. The largest changes were 0.017 in φ (CHD3667101) and
  3.7e-3 in z (a fresh UKB mesh).
- **Ranks.** On 1, 2 and 3 ranks the bridge, its rings and its counts are identical. z differs from the
  serial run by at most 4.0e-10 and φ by 1.0e-9 (UKB mean shape, 3 mm).

The table above was measured with the LV bridge alone; with both bridges the LV bridge is the same
(the same cut and collar on all 21 meshes below).

### RV bridge

**The RV cut succeeded on all ten CobivecoX patients and on all 11 UKB mean shapes at 3 mm tried (the
cached mesh and ten fresh ones; the LV cut failed on two of them, and the RV bridge was built there
alone). On every mesh:**

- **z** spans exactly [1, 1.25] in the bridge, with the ring values exact, and z stays at most 1
  (+1e-10) off the bridges.
- **φ** is exactly −π on the bridge's TV vertices and +π on every PV vertex.
- **ρ** in the bridge spans [0, 1]; ν = +1 on it.
- **The two cut faces** are told apart by a wide margin: their mean distances to the septal surface
  are 1.2 to 2.0 mm against 11.0 to 19.5 mm on the patients and 3.0 to 3.6 mm against 26 to 29 mm on
  the UKB meshes. Every cut surface is in exactly two parts with no island.

| mesh | bridge vertices: cut, with collar | ring: septal / free wall / collar | mean distance to the septum, septal / free-wall face (mm) | PV vertices in the bridge: cut, with collar | TV vertices in the bridge | free-wall ring: max z jump on an edge |
|---|---|---|---|---|---|---|
| CHD0017001 | 2716, 3051 | 199 / 203 / 128 | 1.2 / 13.3 | 126, 294 of 294 | 123 of 483 | 0.030 |
| CHD0033401 | 4742, 5300 | 175 / 230 / 216 | 1.3 / 19.5 | 185, 478 of 478 | 142 of 466 | 0.011 |
| CHD1055302 | 3545, 3811 | 280 / 220 / 99 | 2.0 / 13.9 | 102, 228 of 228 | 132 of 500 | 0.024 |
| CHD3568301 | 4605, 4988 | 254 / 275 / 158 | 1.9 / 16.6 | 151, 356 of 356 | 167 of 599 | 0.023 |
| CHD3667101 | 2313, 2714 | 229 / 165 / 146 | 1.8 / 11.0 | 151, 356 of 356 | 97 of 313 | 0.044 |
| CHD4918401 | 2126, 2368 | 162 / 151 / 106 | 1.9 / 11.4 | 93, 212 of 212 | 102 of 353 | 0.036 |
| CHD5287101 | 2848, 3180 | 202 / 197 / 126 | 1.9 / 14.9 | 140, 307 of 307 | 142 of 550 | 0.018 |
| CHD5762701 | 3966, 4385 | 238 / 249 / 173 | 1.9 / 13.1 | 164, 376 of 376 | 132 of 414 | 0.025 |
| CHD7552902 | 5223, 5584 | 191 / 261 / 154 | 1.7 / 18.0 | 150, 321 of 321 | 146 of 539 | 0.023 |
| CHD9100701 | 2840, 3094 | 293 / 218 / 114 | 1.8 / 12.6 | 103, 219 of 219 | 150 of 558 | 0.034 |
| UKB mean, 3 mm (one mesh) | 676, 757 | 71 / 65 / 55 | 3.3 / 27.5 | 29, 53 of 53 | 28 of 78 | 0.046 |
| UKB mean, 3 mm (10 fresh meshes) | 581 to 693, 671 to 778 | 57 to 70 / 60 to 72 / 45 to 63 | 3.0 to 3.6 / 26.2 to 28.9 | 26 to 33, all 53 to 57 | 26 to 29 of 76 to 80 | 0.030 to 0.051 |

What the table shows:

- **The RV bridge is large on the patients.** Its cut takes 2 100 to 5 200 vertices (1.2 to 3.5 times
  the LV bridge): the CobivecoX RV cut runs from the tricuspid to the pulmonary valve across the RV
  outflow tract. On the patients 730 to 1 920 of its vertices are on BASE, its outer wall, and ρ = 1
  there.
- **The PV collar** brings the whole PV rim into the bridge; the cut alone holds 39 to 58 % of it
  (as for the AV). It adds 7 to 17 % to the bridge's vertices.
- **The septal surface** is the RV septum with the RV side of the LV/RV interface, as for the LV bridge.
  Either alone picks the same face on every mesh: with the RV septum alone the margins are the same as
  with both (1.2 to 2.0 against 10.9 to 19.4 mm), with the interface alone they are smaller but still
  clear (4.0 to 7.6 against 11.0 to 19.6 mm on the patients).
- **The free-wall ring is continuous.** z is 1 on it from both sides, and no edge from it jumps by more
  than 0.044 on the patients and 0.051 on the UKB meshes (median below 0.01). The jump grows with the
  edge length; the slope of z off the ring is at most 0.013 (LV) and 0.015 (RV) per mm on ten fresh UKB
  meshes. The septal face steps
  from about 1 to 1.25 (median edge jump 0.25), as in the paper.
- **Ranks.** With both bridges, on 1, 2 and 3 ranks the bridges, rings, counts and `UVC.bridge` are
  identical; z differs from the serial run by at most 8.0e-10, φ by 1.0e-9 and ρ by 3.8e-10 (UKB mean
  shape, 3 mm).
- **Clipping** of the RV bridge's z and φ is at most 1.8e-3 and 2.1e-3 (UKB) and 1.0e-4 and 1.4e-6
  (patients).

**The two bridges share no cell, but they may touch.** The LV bridge's AV collar can reach the RV cut on
the epicardium between the aortic and the pulmonary root: 0 to 4 shared vertices on the UKB meshes (2 on
the cached one), 1 on CHD0017001 and none on the other nine patients. A shared vertex is on both rings
and on the ventricles' base; it takes the RV bridge's values (z, φ, ρ, ν = +1, `UVC.bridge` = 2), so
the LV bridge's one cell at that vertex joins its own values to the RV bridge's there (on the UKB mesh
z 1.14 against 1.25, φ π against −0.7 to −1.0). A shared vertex on a valve rim keeps its own bridge's
φ instead (−π or +π), so the rim values hold on every valve vertex (author's ruling; no measured shared
vertex is on a rim, a test forces one). The LV bridge's ρ can differ slightly from `bridges=("lv",)`
at a shared vertex, as its ring value there comes from the RV ventricle. `info["bridges_shared_vertices"]`
counts them.
Bridges that share a cell would fall back for the RV (never seen).

**Fallback per bridge.** When one cut fails, `compute` warns once, records the reason in
`info["bridge_fallback"]["lv"]` or `["rv"]`, and keeps that bridge's valve facets in the base; the other
bridge is built as if it were alone (a forced RV failure gives the result of `bridges=("lv",)` exactly).
The ventricles' base with both bridges is the two rings and the MV and TV vertices outside the bridges;
the AV and PV belong to the bridges.
