# Pre-registration: SASRec v2 and the A+B blend (written 2026-11-09 ~12:25 UTC, before any blend, confirm or market read)

Data: `make_synth.py --users 3000 --items 2000`, dataset seeds 0 and 1. `truth.npz` is read only by the listener
simulation. Gate = `toolkit/valid.py` `gate()`: user groups, fixed select / confirm halves (SPLIT_SEED 20261114),
P(better) >= 0.85 in both halves, full delta >= 2 x measured noise cost. Ledger: `phase2/sasrec/ledger_v2.jsonl`.

## E1. SASRec v2 vs v1 (alone)
- Dev (selection only, no rule): dataset seed 0, fit < day 4, test day 4. Variants: v1; v1 + full CE; skips=1 (typed);
  skips=1 + full CE; skips=1 + maxlen 100. Single model seed. The best dev slate AUC defines "v2". If no typed
  variant beats v1 on dev, v2 = the best non-typed variant, and typed events are reported as a negative result.
- Confirm: dataset seed 1, fit < day 5, test days 5-7, model seeds 0 and 1, v1 as the paired control (same seed).
  Metric: global slate AUC of `score()`; noise = 0 (model change, no added column).
  **Rule E1: v2 PASSES iff gate PASS for both model seeds.** HR@10 / NDCG@10 reported with user-bootstrap CIs, no rule.
- Item 2 (full-catalogue CE vs sampled): reported from the same runs (dev table + confirm if v2 uses full CE), no rule.

## E2. A+B blend (lane A GBDT `score()` + SASRec), `phase2/sasrec/blend_ab.py`
- **Primary B = v1 (frozen default, 20 epochs, sampled loss, no skips)**, chosen now, before any v2 confirm read.
  Secondary B = v2 (as defined by E1 dev), same protocol, reported.
- Per dataset seed (0 and 1): dev = fit A and B on train.csv before cut - 2 days; choose w on the train slates of the
  last 2 days (grid 0..1 step 0.05, max global AUC) for the logit blend (1-w) logit(p_A) + w z_B and the rank blend.
  Test = refit both on all of train.csv, score the evaluation events (one slate per user), eval_labels.csv.
- (a) AUC: gate(base = A alone, cand = logit blend at the dev w), noise = measured `noise_cost` of z_B shuffled at w.
- (b) Single-offer chosen rate (test_offer.py listener): argmax over lane A's 50 candidates by A vs by the blend.
  gate with a mean metric over users; noise = chosen-rate loss with z_B shuffled at w (5 permutations).
- **Rule E2: the blend PASSES iff (a) and (b) are gate PASS on both dataset seeds** (logit blend; the rank blend is
  reported, no rule). Expectation written now: small or no gain (lane A already has explicit taste features;
  Phase 1 lesson 13 says blends usually help, the README of lane B says the gain may be small).

## E3. Market, one round (`phase2/market/run_round.py`), reported, no pass rule
- Markets seeds 5 and 6 (init defaults: 2000 users, 1000 items, 1000 requests, rivals popular/recent/coclick,
  release own, limit 60 s). Round 1: `agents/laneA`, then `--retry` with `agents/laneAB` (same requests, rivals and
  noise). W = the logit-blend w chosen on dev of dataset seed 1 in E2 (primary B = v1), AB_SKIPS 0.
- Report exp_share / exp_click_rate per run and the paired per-request difference of expected credit (from the
  hidden log, evaluation only) with its SE.
