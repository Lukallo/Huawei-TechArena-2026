# Second-opinion brief — Huawei TechArena 2026, Phase 1 (click prediction)

Paste this into another frontier model. The goal is a *fresh hypothesis we haven't tested*, not a re-derivation of the basics. We are 20th of 48, public AUC 0.825154; the top 10 starts at 0.827249 and the leader is at 0.832734.

## Task
Synthetic recommendation data. An **event** = one user shown **10 candidate items**; **at most one is clicked**; **37% of events have no click**. Predict P(click) for each of ~529k evaluation rows. Metric = **global ROC AUC over all rows** (not per-event). 10 submissions/day; final rank is on a held-back full eval set, public board is 30%.
Columns: rowid, event_id, user_id, item_id (all opaque/random), timestamp, time_bucket, day_type, history_item_ids (JSON: user's last ≤20 **clicked** items), history_timestamps. Training = 686,824 events over 7 days; eval = each user's **first event at/after the cutoff**.

## What we reverse-engineered about the generator (high confidence)
- User and item **taste vectors are unit vectors, ~uniform on an 8-dimensional sphere** (ranking peaks sharply at d=8; PCA excess kurtosis ≈ −0.55 ≈ −6/(d+2) for a uniform sphere). **No item bias.**
- Click = **multinomial logit**: P(j) ∝ exp(β·uᵀv_j + γ·repeat_j) with a **no-click outside option** exp(c_u). Fitted β≈4.7, γ≈0.3, per-user c_u ~ N(2.8, 0.6²).
- **Repeat bonus is real** beyond taste (≈1.5–1.8× at matched leave-one-out taste; rises with prior-click count).
- **Taste is static** (recency weighting hurts); **no sequence/order signal**; slates are 100% unique and only weakly taste-correlated; 2-week warm-up before training.

## What works (best pipeline, AUC ~0.832 day-6 val / ~0.810 eval-like / 0.8241 LB)
8-dim sphere item vectors (SVD → within-slate softmax fine-tuning → centre/top-8/normalize) → skip-aware (Rocchio) user taste → **Bayesian von Mises-Fisher posterior** predictive scoring with item-uncertainty shrinkage → probability-weighted skips (exact MNL gradient) → per-user no-click utility → **LightGBM** over taste/popularity/repeat/within-event-rank features, backbone = structural logit → **SlateNet** (feature transformer) blended with weight rising for late events → diverse bagging.

## Ruled out (tested with paired bootstrap CIs; all ≈0 or negative)
SASRec/RNN/Markov sequence models (SASRec = 0.53, random — the click is the taste-best of a fixed slate, not a sequence continuation); HistNet (candidate↔history attention); Item2Vec/PPMI item vectors (0.63 within-event); end-to-end joint MLE of the generator (0.821); XGBoost (≈LightGBM); exposure/propensity debiasing (ExpoMF/IPS); repeat-form variants; explaining-away; item time-dynamics; session dynamics; event-level (6h-cutoff) training; co-click graph smoothing; per-user MAP taste; pseudo-labeling; blend-weight optimization; data-tag features; calendar features; GBDT hyperparameter search; event-level has-click model / cross-event recalibration (all ≈0); a misspecification scan over many unseen quantities (no unmodeled signal); GroupCE-style cross-slate calibration is argued low-value because our losses are already global BCE.

## Diagnostics
- Within-event ranking is near-maxed (~0.81 eval-like). The biggest oracle gap is **has-click (event-level) prediction: ~0.68 vs ~0.79–0.90 achievable** — limited by noisy per-user propensity (median ~8 events/user).
- A synthetic twin (re-simulated from the generator) shows our user/item estimates are near the information limit (cos-to-truth ~0.91).
- Self-consistency: actual AUC 0.8305 vs expected-under-our-probs 0.8268 (we're underconfident, but AUC is rank-invariant to monotone recalibration).

## The question
Given all of the above, **what specific, testable hypothesis would you try next to gain +0.001–0.003 global AUC** — especially to improve event-level has-click prediction or cross-event score comparability — that we have NOT already ruled out? Be concrete (formula/algorithm), and say why it would beat a well-tuned Bayesian-MNL-on-a-sphere + GBDT ensemble on this specific static latent-factor generator. Flag anything that would be a label leak (we won't use those).
