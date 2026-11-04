# FeatureSalad: stacking ensemble of GBDTs and neural networks for EB-NeRD (Politecnico di Milano, 1st academic / 6th overall, RecSys Challenge 2024)
- **Authors / venue / year:** Politecnico di Milano RecSys team (recsyspolimi); RecSys Challenge 2024 workshop (ACM RecSys '24); 2024. Overview paper: arXiv 2409.20483 (Table 2/3).
- **URL:** https://github.com/recsyspolimi/recsys-challenge-2024-ekstrabladet ; https://arxiv.org/abs/2409.20483
- **Topic lane:** 3 challenge solutions
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Level-1: CatBoost classifier + CatBoost ranker (batched for memory) + LightGBM classifier + LightGBM ranker + 4 small neural tabular models (MLP, GANDALF, Deep&Cross, Wide&Deep) on the same feature matrix; mixing *classifier* and *ranker* objectives on identical features was their main source of diversity.
2. Level-2: only CatBoost and LightGBM classifiers, trained on the **validation (later-week) split augmented with level-1 predictions**; then level-1 models are retrained on train+validation and level-2 is applied to their test predictions. Final = average of the two level-2 models.
3. All level-1 models except the ranker were trained on a *subsample* of impressions (speed), which did not hurt AUC noticeably -- most of the signal is in the features, not the data volume.

## Relevance to our problem
Our Level-2 stackers overfit. Both Polimi and DeNA used the same protocol that avoids this: the stacker sees level-1 predictions **only on a time-disjoint later window** (never OOF-on-same-folds), with raw features optionally concatenated, and level-1 is then refit on everything. Also, our bags are all binary-logloss LightGBMs; adding a LambdaRank LightGBM and a CatBoost (ordered boosting = built-in protection against target leakage on id-like features) on the *same* matrix is a cheap source of decorrelated blend members. Lower rows per impression and the 1-click-per-slate structure make the ranker objective natural here.

## Testable in <=3 h on our features?
**yes.** How: (1) Train the current LightGBM feature matrix with `objective=lambdarank, group=event_id` (drop no-click events from the ranker's training set; keep them in validation) and with CatBoost `Logloss` (default ordered boosting, depth 6-8, 2000 iters, early stopping). (2) Rebuild the stacker: hold out the last training day; train level-1 bags on days 1-6, predict day 7; fit a tiny level-2 (LightGBM, 31 leaves, 200 trees, strong L2, or just logistic regression on logits) on day 7 with inputs = level-1 scores + prior-event bucket + slate-relative rank of each score; refit level-1 on days 1-7 and apply. ~2 h.

## Expected effect on global AUC and risk
Ranker + CatBoost blend members: +0.0001 to +0.0004 via Caruana blend (decorrelation). Correctly-protocolled stacker: 0 to +0.0003 over the Caruana blend; the benefit is mostly that the level-2 can learn segment-dependent weights (trust the taste models for heavy users, popularity/slate-relative models for cold users), which a global rank blend cannot. Risk: moderate -- day-7 holdout is only ~100k events, so keep level-2 tiny; verify on a separate day-6 holdout before trusting.
