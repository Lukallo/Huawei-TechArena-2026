# #68 tuned CatBoost: pre-registered rule (written before the round-1 run)

Rule (catboost_run.PREREG, printed by every --tune run):

> Tuned CatBoost (--tune) replaces the shipped LightGBM in lane A only if: the config is chosen ONLY on the inner validation slice (the last 20 % of the training 80 % by time; lane A fitted on the rest), by mean within-slate AUC; candidate 0 is lane A's default CatBoost config; then the chosen config and the shipped LightGBM (lane A default parameters) are refitted on the whole training 80 % and evaluated ONCE on the test 20 %. PASS iff paired within-slate AUC (cat - lgb, same test slates) has z >= 2 at --seed AND the same difference is > 0 when both are refitted with --seed + 1. Otherwise FAIL: LightGBM stays.

Search space (catboost_run.TUNE_SPACE), random search, rng seed = --seed:

- depth: [4, 5, 6, 7, 8, 10]
- learning_rate: [0.02, 0.03, 0.05, 0.08, 0.12]
- lambda_l2: [1, 3, 10, 30, 100]
- bagging_fraction: [0.7, 0.8, 1.0]
- feature_fraction fixed at 1.0 (CatBoost rsm is CPU-only: a CPU-tuned config must be the same model on the GPU)

Planned run: `python phase2/offer/catboost_run.py data/round-1/phase-2-round-1-input --tune 20 --device cpu` (seeds 0 and 1), on the organisers' round-1 release (main 1362a123). Result appended below after the run.

## Result (2026-11-14 12:46 UTC, rule committed earlier in 6454ab5): **FAIL, LightGBM stays**
Run exactly as planned (`--tune 20 --device cpu`, seed 0, round-1 release from main). Train 79,998 events / test
20,000 (8 Jan), inner fit 63,998 / validation 16,000, 2,831+ test slates with one click.

| | within-slate AUC (test) |
|---|---|
| shipped LightGBM (lane A default) | **0.6702** |
| tuned CatBoost (cfg 15: depth 6, lr 0.08, l2 100, bagging 0.8; 371 trees) | 0.6544 |
| untuned CatBoost (earlier run, same split) | 0.6582 |

- Pre-registered test: tuned cat − lgb, seed 0: **−0.0158 ± 0.0038 (z −4.2)**; seed 1: −0.0094 ± 0.0042 (z −2.2).
- Tuning helped on the inner validation slice only: 0.6310 (best) vs 0.6198 (cfg 0 = lane A default). Five configs scored
  within 0.002 of each other, and the gain did not carry over from 7 Jan to 8 Jan.
- Top features: item_ctr, item_clk_share, item_imp_share (item appeal), as for LightGBM.
- Log: `catboost_run.py` stdout; this file is the record.

Note (2026-11-14 17:28 UTC): this run used catboost_run's test histories as they were then: training period +
earlier test events' clicks (now `--test-hist all`). The default for the organisers' format is now training period only
(serving-like). On round 1 the two differ by 0.0002 within-slate AUC (0.6702 vs 0.6700), so the verdict stands; rerun with
`--test-hist all` to reproduce the numbers above exactly.
