# Reference comparison

Pankewitz et al. (2024) published ten patients with tetralogy of Fallot together with their
CobivecoX coordinates, computed by the authors' MATLAB code (Zenodo,
[10.5281/zenodo.10577973](https://doi.org/10.5281/zenodo.10577973), CC BY 4.0). Their
`result.vtu` is on the same mesh as the input, so we compare vertex by vertex.

**On the ventricles, `rt` and `ab` agree with the authors' to a median of 0.002 to 0.004 and 0.002 to 0.007
per case, and the errors do not concentrate at the internal boundaries.** `tv` agrees on every
vertex of every case. `tm` differs most within two cells of the septum, where our staircase sits up
to half a cell from the authors' remeshed isosurface: its 95th percentile is 0.051 to 0.068 over the
whole mesh and 0.009 to 0.014 at least 2h from the septum
([Method](method.md#no-remeshing-staircase-boundaries)). On the bridges the per-case medians of
`rt` and `ab` are at most 0.017. We and the authors put 32 to 269 vertices per case in different
parts (ventricles, LV bridge, RV bridge), out of 120 000 to 230 000.

The numbers below are |ours − theirs| per vertex. `rt` on the ventricles is compared as a circular
quantity (0 and 1 are the same place). "Ventricles" and the bridges are the vertices both results
put there (the reference's bridge vertices are those with `ab > 1` or `rt > 1`); "label mismatches"
counts the vertices that we and the authors put in different parts. h is the mean edge length.
Run with the package defaults on 4 MPI ranks (default solver options), package version
0.1.0.dev0.

Regression thresholds (`tests/test_cobivecox.py`, slow tests, every case; author's decision
2026-11-30): ventricles `rt` median < 0.005 and p95 < 0.025; ventricles `ab` median < 0.01 and
p95 < 0.06; bridges `rt` median < 0.005 and `ab` median < 0.025.

## Whole mesh: `tv` and `tm`

| case | vertices | h (mm) | `tv` mismatches | `tm` median | `tm` p95 | `tm` median, ≥ 2h from septum | `tm` p95, ≥ 2h from septum |
|---|---|---|---|---|---|---|---|
| CHD0017001 | 158497 | 1.28 | 0 | 6.8e-04 | 5.9e-02 | 4.8e-04 | 8.5e-03 |
| CHD0033401 | 180965 | 1.28 | 0 | 6.2e-04 | 5.2e-02 | 4.4e-04 | 9.6e-03 |
| CHD1055302 | 138815 | 1.27 | 0 | 9.2e-04 | 6.4e-02 | 6.4e-04 | 1.0e-02 |
| CHD3568301 | 230301 | 1.29 | 0 | 6.2e-04 | 5.5e-02 | 4.4e-04 | 1.3e-02 |
| CHD3667101 | 170204 | 1.28 | 0 | 7.3e-04 | 6.3e-02 | 5.1e-04 | 1.1e-02 |
| CHD4918401 | 123301 | 1.27 | 0 | 8.4e-04 | 6.8e-02 | 5.5e-04 | 1.1e-02 |
| CHD5287101 | 182922 | 1.28 | 0 | 7.3e-04 | 6.6e-02 | 4.8e-04 | 9.1e-03 |
| CHD5762701 | 146658 | 1.27 | 0 | 7.1e-04 | 6.2e-02 | 5.0e-04 | 8.8e-03 |
| CHD7552902 | 176694 | 1.28 | 0 | 7.5e-04 | 5.1e-02 | 5.6e-04 | 1.4e-02 |
| CHD9100701 | 166059 | 1.27 | 0 | 7.9e-04 | 6.6e-02 | 5.3e-04 | 9.6e-03 |

## Ventricles: `rt` and `ab`

| case | vertices | `rt` median | `rt` p95 | `ab` median | `ab` p95 | label mismatches |
|---|---|---|---|---|---|---|
| CHD0017001 | 154755 | 2.3e-03 | 8.9e-03 | 2.4e-03 | 1.2e-02 | 69 |
| CHD0033401 | 175369 | 2.5e-03 | 1.2e-02 | 2.3e-03 | 1.1e-02 | 32 |
| CHD1055302 | 134865 | 1.9e-03 | 6.4e-03 | 3.0e-03 | 1.6e-02 | 35 |
| CHD3568301 | 224266 | 2.4e-03 | 1.2e-02 | 2.8e-03 | 2.2e-02 | 69 |
| CHD3667101 | 167225 | 2.0e-03 | 9.8e-03 | 7.1e-03 | 2.0e-02 | 35 |
| CHD4918401 | 120086 | 3.0e-03 | 1.2e-02 | 4.3e-03 | 1.5e-02 | 36 |
| CHD5287101 | 179121 | 3.1e-03 | 1.6e-02 | 3.5e-03 | 1.8e-02 | 40 |
| CHD5762701 | 141608 | 3.7e-03 | 1.4e-02 | 5.1e-03 | 2.4e-02 | 41 |
| CHD7552902 | 170636 | 2.5e-03 | 9.9e-03 | 3.2e-03 | 1.0e-02 | 46 |
| CHD9100701 | 161497 | 2.6e-03 | 1.3e-02 | 3.3e-03 | 4.1e-02 | 269 |

## Bridges: `rt` and `ab`

| case | LV vertices | LV `rt` median | LV `rt` p95 | LV `ab` median | LV `ab` p95 | RV vertices | RV `rt` median | RV `rt` p95 | RV `ab` median | RV `ab` p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| CHD0017001 | 1473 | 5.9e-04 | 5.4e-03 | 6.6e-04 | 4.8e-03 | 2200 | 8.0e-04 | 1.9e-02 | 5.2e-03 | 5.1e-02 |
| CHD0033401 | 1259 | 5.1e-04 | 5.5e-03 | 4.8e-04 | 2.8e-03 | 4305 | 2.0e-04 | 1.8e-03 | 4.3e-04 | 3.4e-03 |
| CHD1055302 | 916 | 6.6e-04 | 1.1e-02 | 7.1e-04 | 3.5e-03 | 2999 | 4.4e-04 | 2.4e-03 | 1.6e-03 | 1.0e-02 |
| CHD3568301 | 1960 | 5.7e-04 | 2.8e-03 | 3.6e-04 | 1.7e-03 | 4006 | 4.3e-04 | 2.4e-03 | 1.7e-03 | 1.3e-02 |
| CHD3667101 | 1061 | 1.8e-03 | 5.5e-02 | 2.4e-03 | 9.8e-03 | 1883 | 5.9e-04 | 1.0e-02 | 2.6e-03 | 1.7e-02 |
| CHD4918401 | 1389 | 7.8e-04 | 8.0e-03 | 1.9e-03 | 8.4e-03 | 1790 | 4.8e-04 | 4.7e-03 | 1.0e-03 | 1.1e-02 |
| CHD5287101 | 1358 | 3.8e-04 | 2.3e-03 | 4.1e-04 | 3.2e-03 | 2403 | 3.8e-04 | 3.3e-03 | 1.3e-03 | 1.2e-02 |
| CHD5762701 | 1589 | 4.5e-04 | 8.4e-03 | 3.8e-04 | 3.3e-03 | 3420 | 4.0e-04 | 2.1e-03 | 8.4e-04 | 2.2e-02 |
| CHD7552902 | 1289 | 8.3e-04 | 6.0e-03 | 6.6e-04 | 4.5e-03 | 4723 | 2.9e-04 | 1.1e-03 | 5.1e-04 | 4.7e-03 |
| CHD9100701 | 2071 | 5.5e-04 | 3.1e-03 | 3.4e-04 | 2.3e-03 | 2222 | 1.1e-03 | 7.2e-03 | 1.7e-02 | 5.5e-02 |

## Ventricles by distance to the nearest internal boundary

The largest per-case median and 95th percentile of |Δ| on the ventricles in each band of distance to the nearest internal boundary (septum, ridge or cut face; in units of h, `[lo, hi)`): about the same in every band.

| band | `rt` max median | `rt` max p95 | `ab` max median | `ab` max p95 |
|---|---|---|---|---|
| `[0h,0.25h)` | 2.2e-03 | 1.7e-02 | 7.1e-03 | 4.5e-02 |
| `[0.25h,1h)` | 2.7e-03 | 1.4e-02 | 7.7e-03 | 5.1e-02 |
| `[1h,2h)` | 3.0e-03 | 1.2e-02 | 9.3e-03 | 5.6e-02 |
| `[2h,4h)` | 3.4e-03 | 1.4e-02 | 8.1e-03 | 5.8e-02 |
| `[4h,inf)` | 4.8e-03 | 1.7e-02 | 6.6e-03 | 3.7e-02 |

## Regions on the UK Biobank mean shape

There is no reference parcellation from the authors' code. As an independent check, the regions of
the UK Biobank mean shape (5 mm, `levels="short-axis"`) are compared cell by cell with
cardiac-geometriesx's template-based regions (`biv_regions`, from the atlas's own landmarks). The
two methods define the regions differently (the template method is `cardiac_coordinates.aha`, see [Regions](regions.md); it needs the atlas's landmarks, `regions` does not), so the overlap is expected to be partial: the Dice
overlap is 0.27 to 0.81 per region. The apex cap is where they differ most: ours takes the lowest
tenth of the apex-to-base extent, about six times the template's apex region. All 33 regions are
non-empty in both. Output of `tests/test_regions.py::test_ukb_vs_template`:

```text
region                    ours  template  dice
 1 BASAL-ANTERIOR             316      365  0.540
 2 BASAL-ANTEROSEPTAL         139      284  0.454
 3 BASAL-SEPTAL                86      313  0.386
 4 BASAL-INFERIOR             183      284  0.660
 5 BASAL-POSTERIOR            226      307  0.694
 6 BASAL-LATERAL              261      348  0.611
 7 MID-ANTERIOR               272      337  0.562
 8 MID-ANTEROSEPTAL           246      185  0.594
 9 MID-SEPTAL                 243      179  0.687
10 MID-INFERIOR               281      233  0.537
11 MID-POSTERIOR              257      295  0.377
12 MID-LATERAL                256      316  0.444
13 APICAL-ANTERIOR            430      333  0.624
14 APICAL-SEPTAL              187      220  0.688
15 APICAL-INFERIOR            359      292  0.553
16 APICAL-LATERAL             391      330  0.521
17 APEX                       457       75  0.267
18 RV-BASAL-ANTERIOR          658      509  0.387
19 RV-BASAL-LATERAL           470      451  0.615
20 RV-BASAL-INFERIOR          400      773  0.670
21 RV-BASAL-INFEROSEPTAL       59       98  0.395
22 RV-BASAL-ANTEROSEPTAL      118      123  0.407
23 RV-MID-ANTERIOR            497      364  0.511
24 RV-MID-LATERAL             488      404  0.664
25 RV-MID-INFERIOR            529      423  0.571
26 RV-MID-INFEROSEPTAL        112       75  0.449
27 RV-MID-ANTEROSEPTAL        154       95  0.418
28 RV-APICAL-ANTERIOR         531      390  0.764
29 RV-APICAL-INFERIOR         578      474  0.812
30 RV-APICAL-SEPTAL           253      133  0.617
31 RV-OUTLET                  869     1357  0.781
32 RV-INLET                   415      480  0.758
33 LVOT                       385      261  0.607
agreement (all cells): 0.601
```
