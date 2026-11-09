# Second-opinion brief — ROUND 2 (Huawei TechArena 2026, Phase 1 click prediction)

Paste into another frontier model. **Round 1 already produced the ideas in section C — do NOT repeat them.** We want a *different* lever. We are 8th of ~28, public AUC 0.8241; leader 0.8279; pack bunched 0.824–0.828. Metric = global ROC AUC over all ~529k eval rows. Final rank = held-back full eval set (public board is 30%).

## A. Task
Event = one user shown 10 candidate items; at most one clicked; 37% of events have no click. Predict P(click) per row. Columns: opaque user_id/item_id/rowid/event_id, timestamp, history_item_ids (user's last ≤20 **clicked** items, with timestamps). Train = 686,824 events / 7 days; eval = each user's **first event at/after the cutoff**; a 2-week warm-up precedes training (its clicks appear in histories, its impressions do not).

## B. Reverse-engineered generator (high confidence)
Synthetic. User & item taste = **unit vectors ~uniform on an 8-D sphere** (no item bias). Click = **multinomial logit** P(j) ∝ exp(β·uᵀv_j + γ·repeat_j) with a **no-click outside option** exp(c_u); fitted β≈4.7, γ≈0.3, c_u~N(2.8,0.6²). Repeat bonus is real (~1.5–1.8× at matched taste). Taste static; no sequence/order signal; slates 100% unique, weakly taste-correlated.

## C. ALREADY SUGGESTED IN ROUND 1 / ALREADY TESTING — do not repeat
- **Full-slate joint posterior-predictive scoring** (average the actual 11-outcome multinomial over the joint posterior of u, c_u, item vectors; same draw across all 10 candidates; denominator before averaging; importance-sampling variant). *Under test.*
- **Explicit per-user c_u posterior** (1-D, from historical click/no-click vs slate attraction) instead of the point estimate. *Implemented.*
- **Per-user choice temperature β_u** (random-coefficient MNL). **We tested the falsification: per-user taste-sharpness split-half correlation = +0.10 vs +0.007 null → heterogeneous β_u is REAL. Features now under test.**
- **Warm-up no-click imputation for c_u** via Poisson arrival + negative-binomial evidence. *Queued.*
- Twin "ceiling ablation" (swap truth for estimates component-by-component). *Planned diagnostic.*

## D. Already ruled out (paired-bootstrap CIs; all ≈0 or negative)
SASRec/RNN/Markov (random — not sequential); HistNet; Item2Vec/PPMI; end-to-end joint MLE; XGBoost/CatBoost diversity; exposure/IPS debiasing; repeat-form variants; explaining-away; item time-dynamics; session dynamics; event-level (6h-cutoff) training; co-click graph smoothing; per-user MAP taste (vector); pseudo-labeling; blend-weight optimization; data-tag features; calendar features; GBDT hyperparameter search; event-level has-click model / post-hoc recalibration; GroupCE-style cross-slate loss (our losses already global BCE); Item2Vec; full misspecification scan over many unseen quantities (no unmodeled signal).

## E. Diagnostics
- Within-event ranking ~0.81 (eval-like) and appears near-maxed. Biggest oracle gap = **has-click / event-level (~0.68 vs ~0.79–0.90).**
- Twin (re-simulated from the generator): user/item estimates near the information limit (cos-to-truth ~0.91).
- Self-consistency: actual AUC 0.8305 vs expected-under-our-probs 0.8268 (we are underconfident, but AUC is rank-invariant to monotone recalibration).
- c_u posterior SD ~0.49 overall, ~0.56 for few-click users (uncertain for the inactive).

## F. The Round-2 question
Round 1 converged almost entirely on **has-click calibration via Bayesian posterior marginalization and per-user heterogeneity (c_u, β_u)** — we are already pursuing all of that. **Give us a lever that is NOT in sections C or D.** Specifically, consider:
1. Is within-event ranking *actually* maxed, or is there residual structure (e.g. the repeat/γ term, item-vector anisotropy, or an interaction) we're mis-fitting? How would you detect it?
2. Anything exploiting the **slate-generation process** itself (how the 10 candidates are chosen) that is label-safe and we haven't tried.
3. Any **estimator-theoretic** gain on the sphere vectors beyond our SVD→softmax-fine-tune→project pipeline that would survive the twin's information-limit finding.
4. Any reason the **public→private** gap or the eval-selection (first-event-per-user) structure could be exploited for the *final* ranking specifically.
Be concrete (formula/algorithm), say why it beats a Bayesian-MNL-on-a-sphere + GBDT + per-user (c_u, β_u) ensemble on THIS generator, and flag any label leak (we won't use those). If your best idea IS in section C, say so plainly rather than restating it.
