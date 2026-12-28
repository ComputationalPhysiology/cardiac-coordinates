# Gotchas

Checked with cardiac-coordinates 0.6.0.dev0 and DOLFINx 0.12.

## "Required boundary 'lv_endo' not found"

The mesh uses other marker names. The message lists them: map them with `names`
(`--names lv_endo=LV` on the command line). When only `rv_endo` is missing, the mesh is an LV, and
Cobiveco does not apply: use `cardiac_coordinates.uvc.compute`.

## UVC fails on a coarse mesh

"the LV submesh has no interface to the RV" and "fewer than 3 points for a PCA plane" both mean that
the mesh is too coarse to resolve where the ventricles meet. Use about 3 mm on an atlas heart, and
`char_length=0.25` (cm) for the BiV ellipsoid of cardiac-geometriesx, or use Cobiveco.

## The transmural directions are opposite

Cobiveco's `coords.tm` is 0 on the epicardium; UVC's `uvc.rho` is 0 on the endocardium. In Cobiveco
the septum has `tm` 0 in its middle, not on one side.

## Do not interpolate or average `rt` or `phi`

They jump where the circle closes. Use the sine and cosine fields, and recover the angle with
`arctan2`.

## RV region numbers differ from the Cobiveco authors'

Tags 18 to 32 follow Zhong et al. and cardiac-geometriesx, and 33 is the LV outflow tract. The
authors' parcellation numbers the RV differently. Tags 1 to 17 agree.

## Cavities have to be left out

On a mesh whose cavities are meshed too, compute on a submesh of the wall. cardiac-geometriesx does
this by itself for its closed atlas geometries.
