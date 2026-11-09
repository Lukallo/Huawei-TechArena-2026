# Handoff: pt2 (issue #23), 28 Oct 2026

The pt2 branch ends here, merged into `main`. Details, closed lines and run notes are in `docs/PT2_STATUS.md`.
Validation is `VAL_DAY=4`; board ≈ validation + 0.0137 (held on 28 Oct).

## Where we are

- **Board: 0.826853, 22nd** (`submission_pt2_super_v2_greedy.csv`, 28 Oct 04:46; local backup
  `submission_pt2_BEST_0826853.csv`). Top 15 is about 0.82845 (+0.0016). Phase One ends 4 Nov.
- **Next to upload: `submission_pt2_greedy_k28.csv`** (28 Oct 13:17). Same recipe with tsf_k24/k28 added. GBDT group
  val 0.81321 against 0.81293 before; greedy +0.00046 over the group in 2-fold CV. Expected board about 0.8271.
- **Running overnight:** `run_tsf_seed.sh`: tsf_k20 and tsf_k24 with `PIPE_SEED=1` (families `tsfs_k*`), then
  `super_v2.py` rewrites `submission_pt2_super_v2_greedy.csv`. Copy it under a new name before uploading.

## The families

`tsf` = `WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1` on the production flags, built with `run_final_families.sh <K>`.

| K_SVD | 14 | 16 | 18 | 20 | 24 | 28 |
|---|---|---|---|---|---|---|
| tsf bag val | 0.81194 | 0.81261 | 0.81282 | **0.81298** | 0.81275 | 0.81192 |
| warm bag val | 0.81059 | 0.81120 | 0.81142 | 0.81158 | 0.81117 | 0.80973 |

The K trend peaks at 20–24; K = 28 is weaker alone but the greedy blend still gives it weight 8 of 48.
Greedy weights (13:17): tsf_k20 8, tsf_k24 8, tsf_k28 8, tsf_k16 3, tsf_k14 2, tsf_k18 1, MNL warm nets k16 6 / k12 4.

## Closed today (don't redo)

- **SWA / many epochs on the sphere fit** (`sphere_fit.py --swa`): dev log loss 1.479 → 1.443, but within-event AUC
  plateaus at 0.7942–0.7944 (production fit 0.7942, start 0.7931) over 40 epochs; a single iterate at epoch 40 drops
  to 0.7929. Every sphere-fit variant tried tops out about +0.0013 over the start vectors: a data ceiling, not an
  optimisation one.
- **Eval time structure**: eval is each user's first event in a 7-day window after the data (lag median 17 h,
  90th percentile 70 h). Final training already uses first events up to day 7 at every cutoff, so lags up to 6 days
  are covered. No mismatch to fix.
- **Luka's v39 in the greedy blend**: 20% → 0.826671 (−0.00018).
- **Nets on top of the GBDT families**: ±0.00003 on validation.

## Next steps

1. Upload `submission_pt2_greedy_k28.csv`; tomorrow, the seed-run greedy CSV.
2. The families give a few ten-thousandths each, which isn't enough for top 15 alone. A bigger lever has to come
   from information the stack doesn't use yet, not from refitting the same item vectors (closed above).
3. Memory: one pipeline peaks at about 6.6 GB; run heavy jobs one at a time. A Claude Code memory reap kills only
   its wrapper shell; driver scripts and Python children keep running, so check outputs on disk before restarting.
