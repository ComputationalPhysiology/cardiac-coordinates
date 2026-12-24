# cardiac-coordinates on hexahedral meshes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cobiveco, CobivecoX and UVC (BiV and LV-only) run natively on hexahedral meshes (Q1 solves), partition-independent, with tet results bit-for-bit unchanged.

**Architecture:**
- Rule 1: topology uses the real cells and facets.
- Rule 2: surface geometry splits each quad into 2 triangles along the diagonal through its smallest canonical id.
- Rule 3: volume geometry (isosurfaces, point location, barycentric interpolation) runs on a virtual 24-tet split per hex, built by a new module `virtual.py`. On tet meshes the module is the identity.
- A same-domain comparison against the explicit 24-tet mesh validates the result.

**Tech Stack:** DOLFINx 0.12, numpy, scipy, mpi4py, basix (reference topology), pytest, cardiac-geometriesx 0.27 (`cell_type="hexahedron"`).

**Spec:** `docs/superpowers/specs/2026-12-23-hexahedral-meshes-design.md`

## Global Constraints

- Tet results stay bit-for-bit identical: the whole existing suite passes unchanged, serial and `mpirun -n 2`, including the MATLAB-reference and pinned-mesh tests.
- Native: solves run in the mesh's own space (Q1 on hex). Never solve on a tet split and transfer.
- Partition independence: hex results on 1 and 2 ranks agree with the tolerances the tet partition tests use. Keys and tie-breaks are derived from canonical ids (`parallel.canonical_ids`) or exact coordinates, never from rank or local order.
- Test extras floor `cardiac-geometriesx>=0.27.0` and `ukb-atlas>=2.4.0`, in both places where `pyproject.toml` lists them.
- Supported cells are tetrahedron and hexahedron. Any other cell, or a mixed mesh, raises a `ValueError` that names the cell type.
- `inputs.from_files` stays tet-only.
- Geometry degree 1 and 2. Virtual points are corner means (straight-sided virtual tets).
- Test command: `/tmp/claude-0/s/607233395835/scratchpad/ct.sh [-n 2] <pytest args>`. It puts `src` and the deps folders on PYTHONPATH.
- Commits: `REPO=$PWD bash /tmp/claude-0/s/607233395835/scratchpad/commit.sh "<msg>" <files>`. It runs pre-commit twice and adds the Co-Authored-By line. Never push.
- Never apt-install packages that pull in OpenMPI.

## Review Focus

1. **A face centre shared by two ranks** must have the same key and bit-identical coordinates and values on both ranks. Otherwise isosurfaces crack at partition boundaries or `merge` duplicates points. Pinned by `test_virtual_keys_partition_independent` (Task 3) and `test_hex_isosurface_partition_independent` (Task 4).
2. **A point exactly on a shared hex face or a virtual-tet face** must go to one cell, by the real hex's centroid, as for tets. It must not go to whichever virtual tet comes first. Pinned by `test_locate_on_shared_face` (Task 5).
3. **Quads in sorted-row form** lose their edges. Rule 1 code must keep quads in canonical cyclic form, or `_single_faces` invents diagonals as boundary edges. Pinned by `test_single_faces_quads_no_diagonals` (Task 6).
4. **A tet mesh going through the new code paths** must get exactly the arrays it gets today: same dofmap, keys and order. Pinned by `test_virtual_identity_on_tets` (Task 3) and the unchanged tet suite at every task end.
5. **Order-2 hex geometry:** the virtual points use vertex coordinates (`dof_coordinates` of the P1 space), not the curved map. `_trajectory_forms` takes the integrated branch. Pinned by `test_cobivecox_hex_order2` (Task 7).

---

### Task 1: Hex fixtures, cell check, trajectory volume

**Files:**
- Modify: `pyproject.toml` (test extras floors)
- Modify: `tests/conftest.py` (hex fixtures)
- Create: `src/cardiac_coordinates/cells.py`
- Modify: `src/cardiac_coordinates/solvers.py` (`_trajectory_forms`)
- Modify: `src/cardiac_coordinates/result.py` and `src/cardiac_coordinates/uvc/compute.py` (call the check)
- Test: `tests/test_hexahedral.py` (new; all hex tests of Tasks 1–8 go here unless named otherwise)

**Interfaces:**
- Produces:
  - `cells.is_hex(mesh) -> bool`.
  - `cells.check_supported(mesh) -> None`. It raises `ValueError(f"cardiac-coordinates supports tetrahedral and hexahedral meshes, got {name}")`.
  - Session fixtures in `tests/conftest.py`, each returning `(mesh, ffun, markers)` with `_facet_markers`, plus a `_serial` variant on `MPI.COMM_SELF` as `biv_fine_serial` does:
    - `hex_biv`: cgx `biv_ellipsoid(cell_type="hexahedron", char_length=0.25)`;
    - `hex_lv`: `lv_ellipsoid(cell_type="hexahedron", psize_ref=3)`;
    - `hex_ukb`: `ukb(cell_type="hexahedron")` with its default size, through `_ukb_mean_geometry`-style caching with the folder `ukb_hex_ed_<cl>`.

- [ ] **Step 1: Write failing tests**
  - `test_trajectory_forms_hex(hex_biv)`: `solvers._trajectory_forms` on the hex mesh runs. The DG0 weight equals `1 / assembled cell volume`, and the volumes sum to `assemble_scalar(1*dx)` within 1e-12 relative.
  - `test_check_supported_rejects_prism`: on `dolfinx.mesh.create_unit_cube(..., CellType.prism)`, `check_supported` raises `ValueError` matching "prism".
  - `test_check_supported_accepts`: passes for tet and hex unit cubes.
- [ ] **Step 2: Run them.** Command: `ct.sh tests/test_hexahedral.py`. Expected: the trajectory test fails with "Not handled: CellVolume", and the others fail with an ImportError on `cells`.
- [ ] **Step 3: Implement.**
  - `_trajectory_forms` uses `CellVolume` only when `degree == 1 and mesh.topology.cell_type == CellType.tetrahedron`.
  - `cells.py` holds the two functions.
  - `result.compute` and `uvc.compute.compute` call `check_supported` first.
  - Raise the floors in `pyproject.toml`.
- [ ] **Step 4: Run.** Command: `ct.sh tests/test_hexahedral.py tests/test_solvers.py`. Expected: PASS.
- [ ] **Step 5: Commit:** "hex: fixtures, supported-cell check, integrated trajectory volume on non-simplices".

### Task 2: Quad facets as triangles (Rule 2)

**Files:**
- Modify: `src/cardiac_coordinates/surfaces.py`
- Modify: `src/cardiac_coordinates/uvc/apicobasal.py` (`_surface`)
- Modify: `src/cardiac_coordinates/uvc/lv_rotational.py` (`_facet_geometry`)
- Test: `tests/test_hexahedral.py`

**Interfaces:**
- Consumes: `parallel.canonical_ids`.
- Produces:
  - `surfaces.facet_dofs(V, facets) -> np.ndarray`: (m, k) local P1 dofs per facet in the facet's reference vertex order (k = 3 or 4). It returns `(0, k)` for no facets, with k from the cell type.
  - `surfaces.triangulate(rows: np.ndarray, keys: np.ndarray) -> np.ndarray`: rows of 3 pass through unchanged. Each row of 4 (reference order a, b, c, d; cyclic order a, b, d, c) gives 2 triangles. The diagonal is a–d if `min(keys[row])` is at a or d, else b–c. That gives (a, b, d), (a, d, c) or (a, b, c), (b, d, c). `keys` (local dofs → canonical id) decides.
  - `facets_surface` and `boundary_surface` return the same `Surface`, with triangles from `triangulate`. `uvc/apicobasal._surface` does the same. `lv_rotational._facet_geometry` returns per-facet areas and centres summed over the facet's triangles.

- [ ] **Step 1: Write failing tests.**
  - `test_hex_boundary_surface_area(hex_biv)`: `boundary_surface(V, ffun, [EPI])` has `2 *` the global number of EPI quads as triangles. Its total area equals `assemble_scalar(1*ds(EPI))` within 1e-3 relative (curved quads vs flat triangles: relax if measured otherwise, with a ledger ruling).
  - `test_hex_surface_partition_independent` (`@pytest.mark.mpi`): the triangles' canonical ids (sorted rows, sorted) equal those of the same surface from `hex_biv_serial`.
  - `test_triangulate_diagonal`: a hand-made quad row with keys putting the minimum at b gives the b–c diagonal.
- [ ] **Step 2: Run.** Expected: FAIL with "cannot reshape array ... into shape (3)".
- [ ] **Step 3: Implement** the two helpers, and switch the three call sites to `facet_dofs` + `triangulate`. The tet paths produce the identical arrays.
- [ ] **Step 4: Run.** Commands: `ct.sh tests/test_hexahedral.py tests/test_axes.py tests/uvc/test_apicobasal.py tests/uvc/test_lv_rotational.py`, then `ct.sh -n 2 -m mpi tests/test_hexahedral.py`. Expected: PASS.
- [ ] **Step 5: Commit:** "hex: quad facets as two triangles along the smallest-id diagonal".

### Task 3: The virtual 24-tet split (Rule 3 core)

**Files:**
- Create: `src/cardiac_coordinates/virtual.py`
- Create: `tests/hexsplit.py`. Copy it from fenicsx-ldrb `tests/hexsplit.py`; it is an independent explicit split mesh for the tests.
- Test: `tests/test_virtual.py`

**Interfaces:**
- Consumes: `parallel.canonical_ids`, `dof_coordinates`, `gather`, `cells.is_hex`.
- Produces:

```python
@dataclass(frozen=True)
class VirtualTets:
    points: np.ndarray  # (n_local_dofs + n_virtual, 3)
    tets: np.ndarray  # (k, 4) indices into points
    keys: np.ndarray  # (len(points),) partition-independent int64 keys; vertices: canonical id
    cell: np.ndarray  # (k,) local owned cell of each virtual tet
    corners: (
        np.ndarray
    )  # (n_virtual, 8) local dofs averaged for each virtual point (-1 padded: faces use 4)

    def extend(
        self, values: np.ndarray
    ) -> np.ndarray: ...  # (n_local_dofs[, m]) -> (len(points)[, m])
    def extend_global(
        self, values_global: np.ndarray
    ) -> np.ndarray: ...  # by canonical id -> by key


def virtual_tets(V: dolfinx.fem.FunctionSpace, canon: np.ndarray) -> VirtualTets: ...  # collective
```

**Building it:**
- **Tets:** per owned hex, for each of its 6 reference faces (`basix.topology(CellType.hexahedron)[2]`) and each of the face's 4 edges, one tet: (edge v0, edge v1, face centre, cell centre).
- **Mean order:** corners are sorted by canonical id, then summed left to right, then divided by the count. This applies to coordinates, `extend` and `extend_global`, so they are bit-identical across ranks.
- **Keys:**
  - vertices keep their canonical id, in [0, N);
  - face centres get `N + rank of the sorted 4-tuple of corner canonical ids` among all faces of all owned hexes on all ranks (one allgather + `np.unique(axis=0)`);
  - cell centres get `N + F + rank of the sorted 8-tuple`.
- `extend_global` needs the global key → corner canonical ids table, so keep it from the allgather.
- **On tets:** `points = dof_coordinates(V)`, `tets = V.dofmap.list[:n_owned]`, `keys = canon`, `cell = arange`, `corners` empty, and `extend` is the identity (no copy needed).

- [ ] **Step 1: Write failing tests** (unit cube hex meshes `create_unit_cube(comm, 2, 2, 2, CellType.hexahedron)`, plus one with perturbed interior vertices):
  - `test_virtual_volume`: per hex, the virtual tet volumes (absolute) sum to the hex volume (`assemble DG0 TestFunction*dx`) within 1e-12 for the planar-faced cube. For the perturbed mesh, the total matches `assemble(1*dx)` within 1e-2 relative.
  - `test_virtual_conforming` (serial): every virtual triangle (sorted key triple) appears in 1 tet (on the boundary) or 2 tets (interior), and the boundary ones lie on exterior facets.
  - `test_virtual_extend_q1_exact`: for a Q1 field u interpolated from `x*y*z + x`, `extend(u)` at each centre equals u evaluated there by `Function.eval` within 1e-14.
  - `test_virtual_keys_partition_independent` (`mpi`): the gathered `(key, point)` pairs, sorted by key, equal the serial ones bit for bit.
  - `test_virtual_identity_on_tets`: on a tet mesh, `tets is`/equals the owned dofmap, `keys` equals `canon`, and `extend(v)` equals `v`.
- [ ] **Step 2: Run.** Command: `ct.sh tests/test_virtual.py`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `virtual.py`.**
- [ ] **Step 4: Run.** Commands: `ct.sh tests/test_virtual.py`, then `ct.sh -n 2 -m mpi tests/test_virtual.py`. Expected: PASS.
- [ ] **Step 5: Commit:** "hex: virtual 24-tet split for volume geometry".

### Task 4: Isosurfaces on hex

**Files:**
- Modify: `src/cardiac_coordinates/apicobasal.py` (`_contour_surfaces`)
- Test: `tests/test_virtual.py`, `tests/test_hexahedral.py`

**Interfaces:**
- Consumes: `virtual_tets`, `VirtualTets.extend`, `extend_global`.
- Produces: `_contour_surfaces(V, tm, values_global, ids)`, with the signature and return unchanged. Inside, `vt = virtual_tets(V, ids)`, `isosurface(vt.points, vt.tets, vt.extend(tm.x.array[:num_dofs(V)]), level, keys=vt.keys)`, and the fields come from `vt.extend_global(values_global)[cs.edges]`.

- [ ] **Step 1: Write failing tests.**
  - `test_hex_isosurface_matches_split_mesh`: on a perturbed hex cube, take a Q1 field and its P1 counterpart on `hexsplit.split_hexahedra` (nodal values at the centres from `p1_values_at_nodes`). The isosurface at 0.37 from `_contour_surfaces` and the `contours.isosurface` on the split mesh have the same point set (rows sorted lexicographically, `allclose` 1e-12) and the same total area.
  - `test_hex_isosurface_partition_independent` (`mpi`): the `_contour_surfaces` outputs on `hex_biv` equal those of `hex_biv_serial` bit for bit (points, triangles, fields).
- [ ] **Step 2: Run.** Expected: FAIL (shapes (n, 8) vs (4,)).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Commands: `ct.sh tests/test_virtual.py tests/test_hexahedral.py tests/test_apicobasal.py tests/test_contours.py`, then the `-n 2 -m mpi` run. Expected: PASS.
- [ ] **Step 5: Commit:** "hex: tm isosurfaces on the virtual tets".

### Task 5: Point location and barycentric interpolation on hex

**Files:**
- Modify: `src/cardiac_coordinates/apicobasal.py` (`_sorted_cells`, `_locate`, `_point_matrix`, `_extrapolate_scipy`)
- Modify: `src/cardiac_coordinates/cobivecox.py` (`_bary_values`)
- Test: `tests/test_virtual.py`

**Interfaces:**
- Consumes: `virtual_tets` (the `cell` and `corners` arrays).
- Produces:
  - `_locate(V, points) -> (mine, cell_dofs (k, w), weights (k, w))`, where w is the cell width (4 tet, 8 hex). `weights` are the virtual barycentric weights spread onto the hex corners: a centre's weight is split equally over its corners and summed per corner. Each row sums to 1.
  - `_point_matrix` and `_extrapolate_scipy` use w instead of 4.
  - `_bary_values` returns the same as now, with hex cells handled the same way.
- **Tie and fallback rules** (spec): the containing cell is the real hex with the smallest centroid. The centroid comes from `_sorted_cells`, generalised to w corners: sort by coordinates, pairwise sum in that order, divide by w; for w = 4 the existing expression stays, so tets are bit-identical. Inside means some virtual tet of the hex has min barycentric >= -`BARY_TOL`. A point in no cell takes the nearest hex centroid and extrapolates with that hex's virtual tet whose centroid is nearest.

- [ ] **Step 1: Write failing tests.**
  - `test_locate_linear_exact` (perturbed hex cube): for random interior points, `weights @ f[cell_dofs]` reproduces `f = 2x - y + 3z + 1` within 1e-12, and the rows sum to 1.
  - `test_locate_on_shared_face`: a point exactly on the face between two hexes goes to the hex with the smaller centroid, and the answer is the same on 2 ranks (`mpi`).
  - `test_bary_values_hex`: `cobivecox._bary_values` on a hex submesh reproduces a linear field within 1e-12.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Commands: `ct.sh tests/test_virtual.py tests/test_apicobasal.py tests/test_cobivecox.py`, then `-n 2 -m mpi tests/test_virtual.py`. Expected: PASS.
- [ ] **Step 5: Commit:** "hex: point location and barycentric interpolation through the virtual tets".

### Task 6: UVC rotational topology on hex cells and quads (Rule 1)

**Files:**
- Modify: `src/cardiac_coordinates/uvc/rotational.py` (`_lv_surface`, `_sign_change_cells`, `_single_faces`, and the callers' `k` arguments)
- Test: `tests/uvc/test_rotational.py`

**Interfaces:**
- Produces:
  - `_lv_surface(lv, canon) -> (m, k)` facets in **canonical cyclic form**. Triangles keep today's sorted rows. A quad is written cyclically (reference a, b, d, c), rotated so its smallest id is first, and turned so the smaller neighbour is second.
  - `_sign_change_cells -> (m, w)` cells in the dofmap's reference order (tets keep sorted rows).
  - `_single_faces(cells, kind)` with kind in `"tet_faces"`, `"triangle_edges"`, `"hex_faces"` and `"quad_edges"`. Hex faces come from the basix face table and are returned in canonical cyclic form. Quad edges are consecutive pairs of the cyclic form, sorted. Callers pick the kind from the row width.
  - Classes (`cls_g[rows].min(axis=1)`), `_all_in` and `np.unique(rows)` work on any width, unchanged.

- [ ] **Step 1: Write failing tests.**
  - `test_single_faces_quads_no_diagonals`: two quads sharing an edge give 6 boundary edges, none of them a diagonal.
  - `test_single_faces_hex`: two hexes sharing a face (12 vertices) give 10 boundary quads.
  - `test_canonical_quad_form`: a quad given in different reference rotations gives the same row.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Tet results must stay identical: the tet branch uses the same code as now.
- [ ] **Step 4: Run.** Command: `ct.sh tests/uvc/test_rotational.py tests/uvc/test_compute.py`. Expected: PASS.
- [ ] **Step 5: Commit:** "hex: UVC rotational topology on hex cells and quad faces".

### Task 7: End-to-end methods, CLI, order 2 and partitions

**Files:**
- Modify: whatever an end-to-end run still finds. Each fix follows Rules 1–3 and gets its own ledger ruling naming the rule.
- Test: `tests/test_hexahedral.py`

- [ ] **Step 1: Write failing tests:**
  - `test_cobiveco_hex(hex_biv)`: `compute(..., names=BIV_NAMES)` completes. Every coordinate is finite on all dofs, `tm, ab ∈ [0, 1]` and `rt ∈ [0, 1]`.
  - `test_uvc_biv_hex(hex_biv)` and `test_uvc_lv_hex(hex_lv)`: `uvc.compute` completes with finite values in their documented ranges.
  - `test_cobivecox_hex(hex_ukb)`, plus `test_cobivecox_hex_order2` (`slow`; the UKB hex at `order=2`, with the geometry degree asserted to be 2).
  - `test_cli_hex(hex_biv, tmp_path)`: the CLI on the saved hex geometry folder writes its outputs.
  - `test_hex_partition_independent` (`mpi`): Cobiveco on `hex_biv` vs `hex_biv_serial`, compared at canonical ids with the existing partition-test tolerances. UVC BiV is compared the same way.
- [ ] **Step 2: Run.** Command: `ct.sh tests/test_hexahedral.py`. Expected: FAIL at the first remaining tet assumption, or PASS where Tasks 1–6 already cover it.
- [ ] **Step 3: Fix the remaining assumptions** per the rules.
- [ ] **Step 4: Run.** Commands: `ct.sh tests/test_hexahedral.py --runslow`, then `ct.sh -n 2 -m mpi tests/test_hexahedral.py`. Expected: PASS.
- [ ] **Step 5: Commit:** "hex: Cobiveco, CobivecoX and UVC end to end on hexahedra".

### Task 8: Same-domain agreement with tet

**Files:**
- Create: `docs/hexahedral_agreement.py` (the measurement script, like fenicsx-ldrb's)
- Test: `tests/test_hexahedral.py`

**Interfaces:**
- Consumes: `tests/hexsplit.py`.
- Produces: `AGREEMENT_BOUNDS = {case: (median, p95)}` for these cases:
  - `"cobiveco-biv"`;
  - `"uvc-biv"`;
  - `"uvc-lv"`;
  - `"cobivecox-ukb"`.

**Comparison:**
- Each coordinate is compared at the hex nodes: the hex result (Q1) against the result on `split_hexahedra(mesh, ffun)` (P1).
- Linear coordinates (tm, ab, tv, rho, z) use the absolute difference.
- Rotational coordinates (rt in [0, 1] and φ in [-π, π]) use the circular difference.
- The median and p95 are taken over all nodes and coordinates of the case, per coordinate.

- [ ] **Step 1: Measure.** Run `docs/hexahedral_agreement.py` and record each case's median and p95 per coordinate in the ledger.
- [ ] **Step 2: Write the tests** `test_agreement[case]` with bounds = measured × 1.5, rounded up to 2 significant digits. Mark the slow cases `slow`.
- [ ] **Step 3: Run.** Command: `ct.sh tests/test_hexahedral.py -k agreement --runslow`. Expected: PASS.
- [ ] **Step 4: Commit:** "hex: same-domain agreement with the 24-tet split".

### Task 9: Docs

**Files:**
- Create: `docs/hexahedral.md`
- Modify: `_toc.yml`, `README.md`, `docs/index.md` (one line pointing to the page)

- [ ] **Step 1: Write the page.**
  - What works on hexahedra: the methods, the CLI and geometry order 1 and 2.
  - The three rules, in user terms.
  - What does not work: `from_files`, mixed meshes and prisms.
  - The agreement table from Task 8.
  - How to reproduce it with `docs/hexahedral_agreement.py`.
- [ ] **Step 2: Check.** Run `pre-commit` on the files; every link and the toc entry must resolve. Expected: pass.
- [ ] **Step 3: Commit:** "docs: hexahedral meshes page".

## Final checks

- `ct.sh` full serial suite with `--runslow`. Expected: all pass, with the tet tests unchanged.
- `ct.sh -n 2 -m mpi`. Expected: all pass.
- `git diff main --stat` touches no MATLAB reference data.
