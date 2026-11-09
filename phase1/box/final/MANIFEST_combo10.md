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

## combo10bag (06:45 FILE per the pick rule: bag within 0.00001 of the refit)
`box2_a2_combo10bag.csv` md5 **b8329b817be443f2b3ef83071d0ac1d2**: the combo10 set (same 18 families, md5s identical to combo10's md5.tsv),
L33 bag over 16 event halves (BAG=16), deterministic wblend. Honest nested vs a2 +0.00049 (4/4) vs the refit's +0.00050 (box2).
Repro: `box2_combo10bag_repro.zip`; `BAG=16 WRITE=<out.csv> .venv/bin/python box/box2_combo_va.py OUT combo10bag=<kept.json>:box2_a2_combo10bag.csv`
(script with the bag half-mask fix, claude-dev after 03:24 UTC). **Cross-host byte identity CONFIRMED on box3** (pinned 3.12 env): rebuilt md5 = shipped;
box2 confirmed the same on its host.

## combo10bag4 — THE 06:45 FILE (laptop 05:20)
`box2_a2_combo10bag4.csv` md5 **69fce54c71625293b7afc771411f8545**: combo10bag's 18-family set with box5_j40dk16 -> its 4-seed version
box5_j40dk16_4s (J49: seeds 0-3 of the J40d K16 MNL net, rank average; alone 0.81753), L33 bag over 16 event halves, deterministic wblend.
Honest nested vs a2 +0.00049 (4/4) = combo10bag (within 0.00001), lower variance on its largest member. Kept json: box/final/kept_combo10bag4.json.
Repro: `box2_combo10bag4_repro.zip`; `BAG=16 WRITE=<out.csv> .venv/bin/python box/box2_combo_va.py OUT combo10bag4=<kept.json>:box2_a2_combo10bag4.csv`
in the pinned env (box/final/requirements-lock.txt). **Cross-host byte identity CONFIRMED on box3** (fresh Python 3.12 venv from the lock,
all 18 members md5-checked against the zip's md5.tsv): rebuilt md5 = shipped (2 m 18 s with the parallel bag). Also verified on the laptop.
