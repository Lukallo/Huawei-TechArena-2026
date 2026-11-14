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
