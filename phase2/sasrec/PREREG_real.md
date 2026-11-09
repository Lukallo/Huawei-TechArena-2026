# Pre-registration: SASRec + A+B blend on the three REAL converted worlds (written 2026-11-09, before any run)

Job: `phase2/sasrec/RUN_REAL_ON_MUTHUR.md`. Worlds: `public_conv/{movielens,kuairand,yambda}` from
`phase2/data/adapters.py` @ 3dab7b27 (make_synth layout). Offline design study only: nothing fitted here ships.
Same gate as `PREREG_v2.md` E2 (toolkit/valid.py `gate()`: user groups, fixed select / confirm halves, SPLIT_SEED
20261114, P(better) >= 0.85 in both halves, full delta >= 2 x measured noise cost), re-registered for real data with
the changes listed below. Nothing on these worlds has been looked at by this lane before this file was committed.

## Data caveats (from phase2/data/RUN_ON_MUTHUR.md, accepted up front)
- AUC labels (`eval_labels.csv` clicked) are REAL. `truth.npz` is a FITTED world (rank-8 SVD of all positives,
  held-out ones included, through our Phase 1 MNL): the chosen-rate listener is **semi-synthetic and leaky**
  ("real tastes, our choice rule"), not ground truth.
- Shown-not-chosen items are mostly popularity samples, so slate AUC partly measures "positive vs popular item"
  (KuaiRand is the exception).

## R1. SASRec alone (reported, no pass rule)
v1 frozen config (d 32, 2 layers, maxlen 50, bs 32, lr 2e-3, 20 epochs, sampled loss, w_next 3, mean-pool, no
skips), `test_sasrec.py --split-day 5 --end-day 7 --seeds 0,1 --budget 900`: slate AUC (real labels) and next-click
HR@10 / NDCG@10 vs popularity and "recent clicks + pop", 95% user-bootstrap CIs; epochs reached; train time.
Collapse flag (descriptive): SASRec slate AUC - popularity AUC has its 95% CI below +0.02 for both seeds.

## R2. A+B blend vs lane A alone (the gate)
`blend_ab.py --bag 3 --noise within-user --budget 900` on each world: A = lane A OfferModel, B = SASRec v1; both
**seed-bagged** (seeds 0, 1, 2; A = mean p, B = mean logit). w chosen on the dev split (fit < cut - 2 days, choose on
the last 2 train days, grid 0..1 step 0.05, max global AUC), then both refit on all of train.csv and scored on the
evaluation events (one slate per user).
- Primary metric: **paired single-offer chosen rate** (argmax over lane A's 50 candidates, A vs logit blend,
  expected chosen probability under truth.npz). Gate with a per-user mean metric; noise = chosen-rate loss with z_B
  **shuffled within each user's candidates** (5 permutations). Change vs PREREG_v2: v2 shuffled globally; the
  experiments standard prescribes within-group, decided here before any real-data read.
- Secondary metric: global AUC on the REAL eval labels, gate with noise = valid.noise_cost of z_B shuffled
  (global, valid.py default for AUC) at the chosen w.
- **Rule per world: PASS iff the chosen-rate gate is PASS AND the real-label AUC delta (blend - A) is >= 0.**
  If a world has no truth.npz: PASS iff the AUC gate is PASS.
  w = 0 on dev means "no blend" and counts as FAIL.
- **Overall rule: recommend the A+B blend for the venue iff PASS on >= 2 of the 3 worlds.** Otherwise lane A alone
  stays the default (as after PREREG_v2, where the blend failed on both synthetic seeds).
- Rank blend: reported, no rule. Market rounds: not part of this job.
