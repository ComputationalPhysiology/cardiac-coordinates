# Regions

`cardiac_coordinates.regions(coords)` tags every cell with one region, derived from the coordinates
at the cell midpoint (the mean of the vertex values):

- the 17 AHA segments of the LV (tags 1–17), with the thresholds of the authors' own Cobiveco
  parcellation (`examples/example_aha_parcellation.m` and `examples/README_AHA_parcellation.md` in
  the Cobiveco repository);
- the 15 RV regions of Zhong et al. (2012) (tags 18–32, tag 17 + Zhong's number, the numbering of
  Doste et al. 2019);
- the LV outflow tract, LVOT (tag 33), on CobivecoX meshes.

The tags and names are those of cardiac-geometriesx 0.20 (`biv_region_markers()`), so meshes
from both packages can be compared directly. They are **not** the authors' numbering for the RV:
see the warning below.

## How a cell is classified

**Bridges (CobivecoX).** A cell with a vertex on the LV bridge is in the LVOT (33). A cell with a
vertex on the RV bridge is split by `rt` on the bridge (1 at the tricuspid valve, 1.5 at the
pulmonary valve): inlet (32) for `rt` < 1.25, outlet (31) otherwise. The cut at the middle is this
package's choice.

**LV or RV.** From the transventricular Laplace solution (0 on `LV_ENDO`, 1 on `RV_ENDO`). A free-wall
cell is RV when the solution is at least 0.5. A septal cell (`rt` in [2/3, 1)) is RV when the solution
is above `1 - rv_septum_fraction`. The default 0.5 splits the septum where `tv` does; 1/3
approximates Doste et al. (2019).

**Levels.** From `ab`, with the ends of the authors' script: apex `ab <= 1/10`, apical
`1/10 < ab <= 4/10`, mid `4/10 < ab <= 7/10`, basal `ab > 7/10`. With `levels="short-axis"` the
same fractions apply to the height above the apex along the long axis, as image-based AHA
segmentations do. The sectors come from `rt` either way. Zhong's RV regions have no apex cap, so
RV cells with `ab <= 1/10` join the RV apical level.

**Sectors** from `rt` (lower bounds inclusive; `rt = 1` counts as 0):

| Level | LV (AHA) | RV (Zhong) |
|---|---|---|
| basal, mid | inferior [0, 1/6), inferolateral [1/6, 1/3), anterolateral [1/3, 1/2), anterior [1/2, 2/3), anteroseptal [2/3, 5/6), inferoseptal [5/6, 1) | inferior [0, 2/9), lateral [2/9, 4/9), anterior [4/9, 2/3), anteroseptal [2/3, 5/6), inferoseptal [5/6, 1) |
| apical | inferior [0, 5/24) and [23/24, 1], lateral [5/24, 11/24), anterior [11/24, 17/24), septal [17/24, 23/24) | inferior [0, 1/3), anterior [1/3, 2/3), septal [2/3, 1) |
| apex | `ab <= 1/10`, no sectors | none (joins apical) |

On a CobivecoX mesh the levels span the whole ventricular part (`ab` from 0 to 1). The authors'
extended scheme (`example_extended_aha_parcellation.m`: levels squeezed into `ab <= 4/5`, an extra
basal band and bridge regions) is not used. On a flat-base (Cobiveco) mesh there are no valves, so
`RV-OUTLET`, `RV-INLET` and `LVOT` stay empty; `regions` returns the names of empty regions.

## Template regions: `cardiac_coordinates.aha`

`regions` works on any mesh that has coordinates. `cardiac_coordinates.aha` holds the other method,
moved here from cardiac-geometriesx with the same names, tags and results: `biv_aha` and
`biv_regions(mesh, ffun, markers, landmarks, rv_septum_fraction=0.5)` tag a UK Biobank
biventricular mesh (the 17 AHA segments and, for `biv_regions`, the 15 RV regions and the LVOT, in
the tags above) from the atlas's landmarks (`landmarks_<case>.json` of ukb-atlas >= 2.2:
`insertion`, `rv_freewall`, `rv_septum`, `valves`), and `lv_aha` tags a prolate-ellipsoid LV.
Use it when the mesh has those landmarks and you want the regions of the template; use `regions`
for everything else (Cobiveco meshes, other atlases, any mesh with coordinates). The two differ in
how they place the regions (see the comparison in the [reference page](reference.md)).

## Our tags and the authors' tags

```{warning}
Tags 18–34 mean different regions in this package and in the authors' parcellation. The authors
give the RV the same AHA-like layout as the LV (18–34, including an RV apex). This package uses
Zhong's 15 RV regions (18–32) and the LVOT (33), as cardiac-geometriesx. Do not compare region
tags between the two schemes without mapping them first. Tags 1–17 mean the same LV regions in both.
```

| Tag | This package (name, region) | Authors' `example_aha_parcellation.m` |
|---|---|---|
| 1 | `BASAL-ANTERIOR` | basal anterior (LV) |
| 2 | `BASAL-ANTEROSEPTAL` | basal anteroseptal (LV) |
| 3 | `BASAL-SEPTAL` (inferoseptal) | basal inferoseptal (LV) |
| 4 | `BASAL-INFERIOR` | basal inferior (LV) |
| 5 | `BASAL-POSTERIOR` (inferolateral) | basal inferolateral (LV) |
| 6 | `BASAL-LATERAL` (anterolateral) | basal anterolateral (LV) |
| 7 | `MID-ANTERIOR` | mid anterior (LV) |
| 8 | `MID-ANTEROSEPTAL` | mid anteroseptal (LV) |
| 9 | `MID-SEPTAL` (inferoseptal) | mid inferoseptal (LV) |
| 10 | `MID-INFERIOR` | mid inferior (LV) |
| 11 | `MID-POSTERIOR` (inferolateral) | mid inferolateral (LV) |
| 12 | `MID-LATERAL` (anterolateral) | mid anterolateral (LV) |
| 13 | `APICAL-ANTERIOR` | apical anterior (LV) |
| 14 | `APICAL-SEPTAL` | apical septal (LV) |
| 15 | `APICAL-INFERIOR` | apical inferior (LV) |
| 16 | `APICAL-LATERAL` | apical lateral (LV) |
| 17 | `APEX` | apex (LV) |
| 18 | `RV-BASAL-ANTERIOR` | basal anterior (RV) |
| 19 | `RV-BASAL-LATERAL` | basal anteroseptal (RV) |
| 20 | `RV-BASAL-INFERIOR` | basal inferoseptal (RV) |
| 21 | `RV-BASAL-INFEROSEPTAL` | basal inferior (RV) |
| 22 | `RV-BASAL-ANTEROSEPTAL` | basal inferolateral (RV) |
| 23 | `RV-MID-ANTERIOR` | basal anterolateral (RV) |
| 24 | `RV-MID-LATERAL` | mid anterior (RV) |
| 25 | `RV-MID-INFERIOR` | mid anteroseptal (RV) |
| 26 | `RV-MID-INFEROSEPTAL` | mid inferoseptal (RV) |
| 27 | `RV-MID-ANTEROSEPTAL` | mid inferior (RV) |
| 28 | `RV-APICAL-ANTERIOR` | mid inferolateral (RV) |
| 29 | `RV-APICAL-INFERIOR` | mid anterolateral (RV) |
| 30 | `RV-APICAL-SEPTAL` | apical anterior (RV) |
| 31 | `RV-OUTLET` (RV bridge, pulmonary side) | apical septal (RV) |
| 32 | `RV-INLET` (RV bridge, tricuspid side) | apical inferior (RV) |
| 33 | `LVOT` (LV bridge) | apical lateral (RV) |
| 34 | (none) | apex (RV) |

The authors' level ends: their README's prose gives half-open intervals (apex [0, 1/10), ...), and
its table gives `ab < 1/10` for the LV apex but `ab <= 1/10` for the RV apex. Their script uses
`ab <= 1/10` for both, and `(a, b]` for the levels above. This package follows the script.

## Checks

- On the UK Biobank mean shape and on all ten CobivecoX reference patients every one of the 33
  regions is non-empty, and the tags are the same on 1, 2 and 4 MPI ranks.
- On the UK Biobank mean shape, with `levels="short-axis"`, the regions were compared cell by cell
  with cardiac-geometriesx's template-based regions; the Dice overlap per region is on the
  [Reference comparison](reference.md) page.
