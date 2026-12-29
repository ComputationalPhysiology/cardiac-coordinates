# Coordinates, markers and regions

## Cobiveco and CobivecoX (`cardiac_coordinates.compute`)

| Field | Meaning |
|---|---|
| `coords.tv` | ventricle: 0 LV, 1 RV |
| `coords.tm` | transmural: 0 epicardium and mid-septum, 1 endocardium |
| `coords.ab` | apicobasal: 0 apex, 1 base (up to 1.5 on the valve bridges) |
| `coords.rt` | rotational, 0 to 1 (up to 1.5 on the valve bridges) |
| `coords.rt_sin`, `coords.rt_cos` | its sine and cosine: interpolate these, since `rt` jumps |
| `coords.bridge` | CobivecoX: 0 ventricles, 1 LV bridge, 2 RV bridge |

`variant="cobiveco"` or `variant="cobivecox"` overrides the automatic choice.

## UVC (`cardiac_coordinates.uvc.compute`)

| Field | Meaning |
|---|---|
| `uvc.z` | apicobasal: 0 apex, 1 base (up to 1.25 on the valve bridges) |
| `uvc.rho` | transmural: 0 endocardium, 1 epicardium |
| `uvc.phi` | rotational, in radians: 0 mid-septum, anterior positive |
| `uvc.phi_sin`, `uvc.phi_cos` | its sine and cosine: interpolate these, since `phi` jumps |
| `uvc.nu` | ventricle: -1 LV, 1 RV (-1 everywhere on an LV alone) |
| `uvc.bridge` | with `bridges=...`: 0 ventricles, 1 LV bridge, 2 RV bridge; else None |

It works on a BiV and on an LV alone. On an LV, say where the septum is:

```python
import cardiac_coordinates
import cardiac_geometries

geo = cardiac_geometries.mesh.lv_ellipsoid("lv")
uvc = cardiac_coordinates.uvc.compute(
    geo.mesh,
    geo.ffun,
    geo.markers,
    names={"lv_endo": "ENDO"},
    septum_point=(0.0, 10.0, 0.0),  # the direction of phi = 0, seen from the long axis
)
```

## Markers

`markers` maps a name to `(tag, dim)` or `[tag]`. Both methods need `LV_ENDO`, `EPI` and either `BASE`
or the valves; a BiV also needs `RV_ENDO`. `names` maps the keys `lv_endo`, `rv_endo`, `epi`, `base`,
`mv`, `av`, `tv` and `pv` to other names. All four valves are needed for CobivecoX.

## Regions (`cardiac_coordinates.regions`)

Returns cell tags, `name -> (tag, dim)`, and the names of the empty regions. Tags 1 to 17 are the AHA
segments, 18 to 32 the RV regions of Zhong et al. (2012), and 33 the LV outflow tract.

- `levels="ab"` (default) cuts along the apicobasal coordinate; `levels="short-axis"` uses planes
  across the long axis, as image-based AHA segments do.
- `rv_septum_fraction=0.5` is the share of the septum that belongs to the RV.

It needs a Cobiveco or CobivecoX result, not UVC.

## Files and the command line

`cardiac_coordinates.save` writes `.vtkhdf` (opens in ParaView), `.h5` or `.bp`, and
`cardiac_coordinates.load` reads them back. The command does the same, under `mpirun` too:

```bash
cardiac-coordinates ukb/geometry.h5 -o coordinates.vtkhdf --regions
cardiac-coordinates biv/geometry.h5 -o biv.vtkhdf --names lv_endo=LV --names rv_endo=RV
cardiac-coordinates ukb/geometry.h5 -o uvc.vtkhdf --method uvc
```

It takes the marker names from the file, from a `markers.json` beside it, or from `--markers`.
