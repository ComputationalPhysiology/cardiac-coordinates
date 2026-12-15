# Reference comparison with Cobiveco's `@uvc`

The same-mesh check of `cardiac_coordinates.uvc.compute` against the MATLAB class `@uvc` of Cobiveco
(Bayer et al. 2018, a checkout of `https://github.com/KIT-IBT/Cobiveco`, folder `@uvc`), run in Octave. The Octave container is the
`octave` service of the paper repository's devcontainer (`environment/octave/`, container
`cardiac-octave`). Both codes get the same inputs: the same markers, septum and apex.

| file | what it does |
|---|---|
| `export_inputs.py MESH_FOLDER OUT` | our septum and apex, then `OUT/heart.vtu` and `OUT/heart_for_UVC.vtp` with `@uvc`'s point classes: 1 base (all valve facets on a valve mesh), 2 epicardium, 3 LV endocardium, 4 RV endocardium (free wall), 5 the apex (one vertex), 6 RV septum |
| `run_uvc.sh OUT` | rewrites the inputs uncompressed (VTK 9.1 in the Octave image), runs `@uvc` with `docker exec`, writes `OUT/result/result.vtu` (`tv`, `tm`, `ab`, `rt`, `rtSin`, `rtCos`) |
| `compare_all.py --work DIR --out FILE` | all meshes: `uvc.compute`, export, `run_uvc.sh`, `compare.uvc_error_stats`; `--archive` packs the reference asset |

`DIR` must be a folder that this machine and the Octave container both see (a bind mount at the same
path). `run_uvc.sh` needs `UNCOMPRESS_VTK`, the path of `uncompress_vtk.py` in the Octave recipe
(the paper repository's `environment/octave/`, which also builds the container image). Optionally
`OCTAVE_CONTAINER` names the container (default `cardiac-octave`).

## Reproduce

```bash
export CARDIAC_COORDINATES_DATA=<folder with the CobivecoX zip>   # or let it download
export UNCOMPRESS_VTK=<recipe folder>/uncompress_vtk.py
python3 scripts/uvc_reference/compare_all.py --work <work folder> \
    --out docs/results/uvc_reference.json --archive <work folder>/uvc_reference.tar.gz
```

Re-running only our side (after a change of `compute`'s defaults) keeps `@uvc`'s earlier results with
`--reuse` (no Octave, no `--archive`: the asset holds `@uvc`'s results and does not change).

The meshes are `geo1` (Cobiveco's example; its own septum, class 6, and its own apex), `biv_fine`
(the pinned `biv_fine.msh` of release `test-data-v1`), `ukb_mean` (the UKB mean shape at 3 mm; 5 mm has no UVC from
either code, docs/uvc.md; it is not in the asset) and the ten
CobivecoX patients. Octave takes 15 s (geo1) to 3 minutes (the patients) per mesh. The
statistics (`docs/results/uvc_reference.json`) and what they show are in `docs/uvc.md`.

## The asset of the slow test

`tests/reference/test_uvc_reference.py` compares with `@uvc`'s results, which it does not run:
`uvc_reference.tar.gz` holds, per mesh (geo1, biv_fine, the ten patients; not ukb_mean), `<mesh>.npz`:
`@uvc`'s point data `tv` (uint8), `tm`, `ab`, `rt` (float32) in the vertex order of the exported
`heart.vtu` (`result.vtu` keeps it, which `pack` checks), `points`, those vertices (float64), and
`points_sha256`, their sha256 (float64 bytes). The test matches `points` to its own mesh's vertices
by position, so the vertex order of `mesh.geometry.x`, which changes between DOLFINx versions, does
not matter. (An asset without `points`, as `test-data-v2`, works only where `geometry.x` has the
order of the run's DOLFINx: the test then compares `points_sha256`.) Its URL, size and sha256 are
pinned in `tests/conftest.py`.

To repack the asset from the `@uvc` results already in a work folder (no Octave, no runs of ours):

```bash
python3 scripts/uvc_reference/compare_all.py --work <work folder> --pack-only \
    --archive <work folder>/uvc_reference.tar.gz
```

```bash
gh release create test-data-v2 <path to uvc_reference.tar.gz> \
    --repo ComputationalPhysiology/cardiac-coordinates --prerelease \
    --title "Test data v2: @uvc reference results" \
    --notes "Outputs of Cobiveco's @uvc (Octave 8.4) on geo1, biv_fine and the 10 CobivecoX patients, for tests/reference/test_uvc_reference.py. Made by scripts/uvc_reference/compare_all.py --archive."
```

The test downloads it once to `~/.cache/cardiac-coordinates/`. Without it the test is skipped
locally and fails on CI (`CI` set).
