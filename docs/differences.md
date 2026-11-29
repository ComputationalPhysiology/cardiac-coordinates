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
