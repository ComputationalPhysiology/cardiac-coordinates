# Method

The package follows the authors' MATLAB code, Cobiveco v1.1.1
(<https://github.com/KIT-IBT/Cobiveco>, the version that produced the CobivecoX reference data),
step by step. Where the code and the papers disagree, the code wins, because the reference data
was made by the code. The one change of substance is that **nothing is remeshed**. This page
describes the steps and what that change means; [Differences](differences.md) lists every
deviation in detail.

## The coordinates

| Field | Meaning | Range |
|---|---|---|
| `tv` | transventricular: which ventricle | 0 LV, 1 RV |
| `tm` | transmural | 0 epicardium and septal surface, 1 endocardium |
| `ab` | apicobasal | 0 apex, 1 base; CobivecoX bridges [1, 1.5] |
| `rt` | rotational | free walls [0, 2/3], septum [2/3, 1]; CobivecoX bridges [1, 1.5] |
| `rtSin`, `rtCos` | `sin(2π rt)`, `cos(2π rt)` | [-1, 1] |
| `bridge` | CobivecoX only | 0 ventricles, 1 LV bridge, 2 RV bridge |

The names and conventions are those of the authors' `result.vtu`, so results compare one to one.
Two of them differ from the papers: `tv` is 0 on the LV in the code (the 2021 paper's Eq. 10 says
the opposite), and the code scales `rt` on the ventricles to [0, 2/3] and [2/3, 1] in both
variants (the CobivecoX paper gives [0, 4/7] and [4/7, 6/7]). On the intervalvular bridges the
code stores the inflow-outflow coordinate in `rt` (1 at the inflow valve, 1.5 at the outflow
valve) and `ab` reaches 1.5; there is no separate field. `bridge` is this package's addition:
`rtSin` and `rtCos` alone cannot tell a bridge (`rt` in [1, 1.5]) from the free wall
(`rt` in [0, 0.5]).

## Variants and inputs

The input is a tetrahedral or hexahedral ([Hexahedral meshes](hexahedral.md)) dolfinx mesh with
facet tags. The surfaces are `LV_ENDO`, `RV_ENDO`, `EPI` and `BASE` for **Cobiveco** (a flat
base), and additionally the four valves `MV`, `AV`, `TV`
and `PV` for **CobivecoX**. CobivecoX runs when all four valves are marked; the variant can also be
forced. For CobivecoX, `BASE` is the epicardial rim between the valves (the authors'
`epi_base`) and is optional: meshes from the UK Biobank atlas have none, and `EPI` then covers the
whole epicardium. Marker names can be remapped (`names=`).

The mesh can be in any unit: every tolerance is relative to the mean edge length h, so a mesh in
metres gives the same coordinates as the same mesh in millimetres.

## Steps

The order is the code's `computeAllCobiveco` and `computeAllCobivecoX`:

1. **Transventricular `tv`.** A Laplace problem, 0 on `LV_ENDO` and 1 on `RV_ENDO`; `tv` is the
   solution rounded to 0 or 1. A cell whose mean solution is at least 0.5 is an RV cell, and the
   vertices shared by an LV and an RV cell form the septal surface.
2. **Transmural `tm`.** A Laplace problem, 0 on the epicardium (with `BASE`) and the septal surface,
   1 on the endocardia. The normalised gradient defines trajectories; the trajectory distances to
   the epicardium (`d_epi`) and to the endocardium (`d_endo`) solve a least-squares problem
   (`solveTrajectDist.m`), and `tm = d_epi / (d_epi + d_endo)`.
3. **Heart axes and apex.** The long axis is the direction most orthogonal to the LV endocardial
   normals (a p-norm fit). The left-right axis comes from the truncated septal surface. The apex is
   the point of the epicardial septal curve below the centre that is closest to the long-axis line
   through the centre.
4. **Ridge.** A Laplace problem, 0 on the epicardium and 1 on the septal surface. Its 0.5 level
   splits the free walls from the septum; the ridge vertices are split into anterior and posterior
   by the nearest point of the split septal curve.
5. **CobivecoX: intervalvular bridges.** Valve centres, start points at fixed angles around the
   valves, shortest paths on the endocardial graphs, and a fitted cut surface `z = f(x, y)` that
   cuts the LV bridge (between MV and AV) and the RV bridge (between TV and PV) off the ventricles.
   Where the authors' start search finds no path, a fallback picks the path's ends (logged, and
   recorded in `options["bridge_fallbacks"]`; see
   [Differences](differences.md#cobivecox-without-base-ukb-meshes)).
   The coordinates of the ventricles are then solved on the ventricular cells, those of the bridges
   on the bridge cells.
6. **Rotational `rt`.** Trajectory distances from the posterior and anterior ridge along the
   (flipped) transmural gradient give a ratio, scaled to [0, 2/3] on the free walls and [2/3, 1] on
   the septum. On the CobivecoX bridges, the same construction between the inflow and outflow
   valves gives `rt` in [1, 1.5] (the ratio clipped to [0, 1], see
   [Differences](differences.md#cobivecox-coordinates-computerotationalbridgesm-computeapicobasalbridgesm-computerotationalventriclesm-computeapicobasalventriclesm)).
7. **Apicobasal `ab`.** On ten isosurfaces of `tm`, contour lines of `rtSin` and `rtCos` (48 lines
   through the apex, split there into 96 halves) run from the apex to the base. A Laplace solution
   from the apex to the base orders the points along each line; the normalised length along the
   line from the apex, smoothed by a spline, is the line's `ab`. A regularised least-squares solve extends these values into the volume, with the
   smoothing weight searched (secant method) so that the misfit at the line points meets a
   target. CobivecoX: the base is the valves and the cut faces, and `ab` on the bridges is in
   [1, 1.5].

## No remeshing: staircase boundaries

The authors' code remeshes twice with mmg: along the 0.5 isosurface of the transventricular
solution (the septal surface) and along the 0.5 isosurface of the ridge solution. Their CobivecoX
code also remeshes the ventricular part twice. Every later step runs on the remeshed mesh, and the
results are interpolated back to the input mesh.

This package solves every problem on the input mesh. An internal boundary is the set of vertices
shared by a cell on each side, a "staircase" of facets, which is the rule the code applies to its
remeshed mesh. A cell is on one side when the mean of the solution over its vertices is at least
0.5. The bridge cut is a staircase in the authors' code too (it thresholds the original cells).

The consequence is that an internal boundary sits up to half a cell from the exact isosurface.
On the authors' ten CobivecoX patients, `tv` agrees on every vertex, and the errors in `tm`, `rt`
and `ab` are small and do not concentrate at the internal boundaries
([Reference comparison](reference.md)). The staircase also needs a few rules the code does not have,
for example to split a septal curve that is two vertices wide at the apex and to remove isolated
pockets of free wall that touch only one side of the ridge; each is described in
[Differences](differences.md).

## Discretisation

Every coordinate is a P1 (linear Lagrange) function on the mesh vertices, also on a higher-order
mesh. The code's cotangent Laplacian is the P1 stiffness matrix. The trajectory distances weight each
cell by 1/volume, as the code's unweighted sum over cells.

The Laplace solutions for the fiber methods (`fiber_methods=["bayer", "doste"]`) use Lagrange
elements of the geometry's degree, as fenicsx-ldrb does, so that fenicsx-ldrb can build fibers from
them directly.

Two of these solves are public, so that other packages do not need their own copies
(`cardiac_coordinates.fiber_laplace`):

- `apex_to_base(mesh, ffun, base_markers, apex_markers=None, petsc_options=None)`: 0 at the apex
  and 1 on the base, in Lagrange of the geometry's degree. The apex is the `apex_markers` facets if
  given, else the point farthest from the base (ties broken independently of the partition).
  `bayer_laplacians` uses it for its `apex` solution.
- `endo_epi_laplace(mesh, ffun, endo_marker, epi_marker, function_space="P_1", petsc_options=None)`:
  0 on the endocardium and 1 on the epicardium, solved in P1 with exact Dirichlet values and
  interpolated into `function_space` (`"DG_0"`, `"Quadrature_4"`, ...) if that is not `"P_1"`.
  The default solver is the one above, which is also cardiac-geometriesx's.

## Solvers

- **Laplace problems and the apicobasal extrapolation:** CG with algebraic multigrid (GAMG),
  relative tolerance 1e-10, an error if not converged (fenicsx-ldrb's defaults). After each solve
  the Dirichlet values are set exactly. If a default solve fails, it is retried once with a direct
  solve (MUMPS LU) and a warning is logged. This happens, for example, for the ridge problem of one
  reference case run serially. `petsc_options` replaces the defaults; options you pass are never
  retried.
- **Trajectory distances:** a direct solve (MUMPS LU) by default. On staircase boundaries the
  least-squares systems are nearly singular, and CG with GAMG broke down on one reference case and
  gave partition-dependent results on another. A small scale-free regularisation
  (`1e-8 · Σ |∇d|²`) makes the system definite. `trajectory_petsc_options` replaces the defaults.
- **Without PETSc** (DOLFINx built without petsc4py, as on Windows): every solve is direct, with
  SuperLU_DIST in parallel and scipy's SuperLU in serial (`cardiac_coordinates.linalg`). The
  apicobasal extrapolation, whose smoothness matrix is the product `K diag(1/m²) K`, is assembled
  with scipy and solved on rank 0. PETSc options are ignored with a warning, and nothing is retried.
  The results agree with the defaults above to the CG tolerance.

## Parallel runs

Results do not depend on the number of MPI ranks, up to solver tolerance. Every decision per vertex
(septal vertex, side of a cut, nearest point, ties) is made so that owners and ghosts agree: ties
are broken by exact coordinates or global indices, not by the local numbering. The geometric steps
(axes, curves, splines, shortest paths) work on small surface or curve data gathered on every rank;
the volume work stays distributed.

Results agree across rank counts, but they are not bit-identical. The steps between the solves are
partition-independent: given the same inputs, the apicobasal step (contours keyed by exact
coordinates, point location, exact sums) gives the same values on any number of ranks up to the
last bits of the parallel PETSc products. The solves themselves are not: the GAMG preconditioner
and MUMPS's ordering depend on the partition, and later steps amplify the difference. Two sources
remain:

- **Solver tolerance** (`ksp_rtol` 1e-10). The Laplace solutions differ by up to about 5e-8
  between rank counts. Downstream this reaches about 2e-4 in `tm` on a coarse, one-cell-thick
  mesh, and about 2e-6 in `ab` on a patient mesh (CHD0017001).
- **Contour duplicate tolerance** (`DUPLICATE_TOL` = 1e-4 mean edge lengths, MATLAB's value).
  Contour points just above this distance apart make the smoothing spline nearly interpolating,
  which amplifies round-off in the contour points by up to about 1e7. On CHD0017001 this leaves
  `ab` differences of about 2e-6 even with direct solves.

Serial runs are bit-reproducible with one thread (`OMP_NUM_THREADS=1`). With several OpenMP
threads, MUMPS and the threaded BLAS round differently from run to run, and parallel runs are not
reproducible either, even on the same number of ranks, because MUMPS's scheduling is not
deterministic. This round-off is usually invisible, but on a mesh where a CobivecoX bridge path is
borderline it can decide whether the path needs its fallback (`options["bridge_fallbacks"]`); set
`OMP_NUM_THREADS=1` for reproducible results. For tighter agreement of the Laplace solutions, `tm` and
`rt`, pass `petsc_options` with a smaller `ksp_rtol` (for example 1e-14, at about the same cost on
the meshes we tried) or with a direct solver (MUMPS LU, about twice the time and memory at 160 000
vertices).
