# Final-pick manifest: box2_a2_combo10.csv (06:45 default per the pick rule) — J11b, box3 (3 Nov ~03:20 UTC)

Source: box2's `box2_combo10_repro.zip` (box-results; env.txt + box/final/requirements-lock.txt). Shared members, pool, blend recipe and
cache recipes as in box/final/MANIFEST_combo8.md and MANIFEST_combo9.md; differences below.
- File md5: `ea3f3feff4dc2d8a8c39dd7a16c21c8e` (box-candidates `box2_a2_combo10.csv`). Recipe: deterministic Caruana-48 full-val refit
  (wblend), a2-form. In-sample val 0.81903. Honest nested vs a2 +0.00050 (4/4), vs combo9 +0.00011 (4/4) (box2).
- Kept json (18 families): `box/final/kept_combo10.json`.
- Refit weights (/48): box5_j40dk16 16, rgxg6 9, box2_l15_l14hg6 5, tsfx24g 4, box2_j18g6x 3, box4_j26a4s 3, rggen 2, mnlx_tsf_k20_seed0 1,
  mnlx_warm_k12_seed0 1, tsfx20g 1, tsfx16g 1, k20r5lw6g 1, l15_l1xm 1.
- New members vs combo9: box5_j40dk16 (J40d: rare-item cols = J29 clicker centroids + full 50k EASE lambda 1000 per cutoff, box/box5_j40d_cols.py +
  box/drivers/box5_j40d.sh, appended to the K16 J26 MNL inputs, seeds 0,1); box4_j26a4s (J37: J26a K24 seeds 0-3) and box5_j26k16a4s (J38, weight 0).
- **Cross-host byte identity CONFIRMED** (box3, fresh Python 3.12 venv from the lock file, box2's deterministic box2_combo_va.py WRITE=,
  all 18 members md5-checked): rebuilt md5 ea3f3feff4dc2d8a8c39dd7a16c21c8e = shipped.

## combo10r (variance-trimmed variant, superseded by combo10 / combo10bag)
`box2_a2_combo10r.csv` md5 eca457cb07f475a5235cf33fdb4080a1: combo9 set + box4_j26a4s, box5_j26k16a4s; L33 bag over 16 event halves
(BAG=16). Cross-host byte identity CONFIRMED on box3 (pinned 3.12 env, BAG=16 WRITE=, bag-mask fix applied): rebuilt md5 = shipped.
This is the first cross-host check of the BAG recipe, the same path as combo10bag.
