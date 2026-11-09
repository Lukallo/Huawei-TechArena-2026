# Fable round 3: running list (4 Nov, started 02:33 UTC)

Mission: a better taste estimate, built as a decorrelated lineage. Gate: rider/family over `box2_PROBE_P5_va.npy`
(val 0.81935), weight by grid search on training folds, 4 event folds x 2 fold seeds.
Scratch: `scratchpad/f3/` (scripts `a*.py`, `e*.py`).

## Fresh-eyes facts (own measurements)
- Items: median 4 clicks / 61 impressions before the val cutoff (p90 10 / 139). Only 236 items have 30+ clicks.
- Twin v3 (data/twin_v3): warm-up clicks are 581k vs 247k pre-cutoff train clicks; per item median 9 warm vs 4
  train. The warm-up is the larger half of the item click evidence.
- Impression matrix split-half CCA: about 15 replicable dims (0.91 .. 0.30, then a cliff) = the exposure sampler.
- The twin rule that matters (QUEUE.md, twin v3): +0.0038 global AUC per +0.01 item cos. Production items sit at
  cos 0.834 (val-weighted 0.875); sphfit with TRUE users reaches only 0.847 / 0.887.

## Tests

| # | Hypothesis | Test | Number | Verdict |
|---|---|---|---|---|
| 1 | The real click matrix has more than 8 taste dims once exposure is removed | split-half CCA of SVD-24 item factors: clicks, clicks minus user rate x impressions, impressions | clicks 0.29 then <0.13; residual 0.14 then <0.12; impressions ~15 dims 0.91..0.30 | inconclusive (the click SVD is noise-dominated at 4 clicks/item); exposure = ~15 dims |
| 2 | **Item vectors are far from the Bayes limit** (twin v3, 2,000-4,000 val-shown items, Metropolis on S^7, exact 11-way MNL + outside, pre-cutoff day 4) | posterior mean with oracle side info (true users, exposure offsets, c_u, warm slates known) | **cos 0.899 / val-weighted 0.928** vs production sphfit 0.833 / 0.875 and sphfit with TRUE users 0.846 / 0.887 | huge headroom (+0.05 cos; the twin rule says +0.0038 AUC per +0.01) |
| 2b | Which part carries it | same, switches | known warm slates 0.902/0.929; **no warm-up 0.720/0.791**; warm clicks vs 9 popularity companions (real-data condition) 0.879/0.912; same with Rocchio users (cos 0.79 to truth) 0.840/0.881 (base 0.834/0.875); posterior mean beats best sample by +0.007..+0.011 | warm-up is half the evidence; with true users the correct likelihood gives +0.03 over sphfit-trueU; with Rocchio users +0.006 |
| 2c | Fully realistic: Rocchio users, other items at the estimate, no exposure, constant c, fitted beta | e2 F | postmean 0.8387/0.8795 vs base 0.8344/0.8747; best sample 0.8300 (below base) | the MEAN is what pays, not a better optimiser |
| 3 | User side: exact posterior mean of each user (Metropolis over u and c_u) beats Rocchio | e3, 3,000 val users | given true items: Rocchio 0.850, posterior mean 0.842; given base items 0.818 vs 0.810 | DEAD: Rocchio is already the (vMF) posterior-mean direction for users |
| 4 | **Posterior-mean item basin, all 50k items, twin evaluator** (e4: Rocchio users, fitted beta/c0/gamma, one step from production sphfit) | r7 evaluator, twin global AUC of the light estimator | cos 0.8342 -> **0.8385**; **global 0.82709 -> 0.82849 (+0.0014)**, within +0.0014, taste-only within +0.0010 | LEAD (twin). Port to real data |
| 5 | **Real data, day 4**: `fable3_pmitems.py` (one step from `sphfit_c4_k24_prod`) | raw Rocchio-taste cos on the 479,090 val rows | within 0.79351 -> **0.79411 (+0.00059, SE 0.00046)**; global taste-only +0.0007, **8/8 folds positive** (+16 +100 +86 +71 / +25 +2 +114 +131 e-5); x posterior length (certainty) global +0.0013 more | LEAD on real data; needs the production head (box) |
| 6 | Variants on the twin harness (2,000 items) | LOO users / beta x0.8 / per-user reliability weights sqrt(n/(n+n0)) | 0.8364 / 0.8388 / 0.8391 (n0 10), 0.8388 (n0 40) vs 0.8387 | DEAD: in-sample Rocchio users and the fitted beta are fine |
| 6b | Warm-up companions from the user's own pre-cutoff impressions (exposure-like) instead of global popularity | twin harness | true users 0.8779 (pop 0.8778); Rocchio users 0.8389 (0.8387) | DEAD: the known-slate gain (0.902) is the warm slates' skip evidence, not available on real data |
| 6c | New taste as a rider over P5 (no head) | gate.py, grid w, 4 folds x 2 seeds | taste_pm +0.000000 (2/8); pm - prod +0.000010 (5/8); x certainty -0.000002; certainty -0.000003; as a family 0 (w=0) | as expected: P5 absorbs a raw taste column; the gain must come through the head (box job) |
| 8 | MC noise in the posterior mean | twin harness: seeds 1/2, Rao-Blackwell, 3x longer chain, averages | single 0.8393/0.8394; RB 0.8393; 3x chain 0.8394; **average of 2 seeds 0.8408** | the seed-to-seed noise is the random warm-up companion draw, not the chain |
| 9 | **v2: expected companion sum** for warm clicks: rest = 9 * E_pop[exp(beta u.v)] per user (M=400 items) | twin harness | **0.8411 / 0.8814** (one chain; 2 chains 0.8414); with true users 0.8795; user-own-impression expectation 0.8406 | KEEP v2 (`WARMEXP=pop`): one-step gain over base +0.0067 cos (was +0.0045) |
| 3b | User posterior mean with the v2 expected-companion warm-up term | e3, 3,000 val users | given true items 0.8519 vs Rocchio 0.8501; given base items 0.8184 vs 0.8181 | DEAD at current item quality |
| 7 | Iterating helps through better users | Rocchio users from pm items (twin), alpha 0.5/0.8/1.1, certainty powers 0-3 | user cos 0.8164 -> 0.8167..0.8176 | users are count-limited; one item step carries the gain |

## BOX JOB: F3PM24, production K24 exposure family on posterior-mean sphere items (posted to the coordinator 04:0x UTC)
- code: `fable3_pmitems.py` (repo root, untracked on the laptop; numpy/scipy only, ~150 lines). Copy it to the box repo root.
- what: the box's own K24 lineage (box/work/k24: `ft_c*_k24_*.npz`, leak-fixed `sphfit_c{c}_k24_lw.npy`, prep logs)
  with ONE change: the sphere items are replaced by their posterior mean (script docstring). Same FT, same caches code,
  same family.py arm as the box's k24g (= tsfx24g recipe). Control = the box's existing k24g family val/final files.
- run:
  ```
  W=box/work/f3pm24; mkdir -p $W
  for f in train eval meta; do ln -s ../../../data/$f.npz $W/$f.npz; done
  for f in box/work/k24/ft_c*_k24_*.npz box/work/k24/sphfit_c*_k24_lw.npy box/work/k24/prep_*.log; do ln -s ../k24/$(basename $f) $W/; done
  for d in 1 2 3 4 5 6 7; do OMP_NUM_THREADS=2 python -u fable3_pmitems.py DAY=$d DATA=$W INIT=_k24_lw OUTTAG=_f3lw ITERS=1 > $W/f3pm_d$d.log 2>&1 & done; wait
  grep -L PMITEMS_OK $W/f3pm_d*.log      # must print nothing
  nohup bash box/drivers/fam2.sh f3pm24 24 "SPHFIT_TAG=_f3lw1" > box/logs/fam_f3pm24.log 2>&1   # prep is skipped (files exist)
  # then box/family.py val + final for f3pm24 exactly as for k24g (same arm/config), gate, keep
  ```
- gate: (1) standalone val AUC and within-event Spearman vs k24g (the control): expect +0.0002..+0.0008 standalone,
  rho 0.97-0.99. (2) as a family vs P5: rank-blend `w*rank(f3pm24)+(1-w)*rank(P5)`, w by grid on training folds, 4 event
  folds x 2 seeds; and the house gate vs pool + kept. (3) as a k24g replacement in the blend if it beats k24g standalone.
- resources: fable3_pmitems per day 0.7-1.3 GB, 6-15 min (2 threads; 7 at once < 10 GB); then a normal fam2 lineage
  (caches ~1 h, family ~1 h).
- leak check: at cutoff c the script reads events with e_ts < c only (asserted), history clicks with ts < T0 only
  (warm-up), companion rates from pre-c impressions, init = the leak-fixed sphfit at the same c. No labels at or after c.
