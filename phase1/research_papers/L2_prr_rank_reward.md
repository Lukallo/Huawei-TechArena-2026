# Probabilistic Rank and Reward: A Scalable Model for Slate Recommendation
- **Authors / venue / year:** Imad Aouali, Achraf Ait Sidi Hammou, Otmane Sakhi, David Rohde, Flavian Vasile (Criteo AI Lab) / arXiv 2208.06263 / 2022
- **URL:** https://arxiv.org/abs/2208.06263
- **Topic lane:** 2 slate/exposure
- **Licence / PDF stored:** link only

## 3-line takeaway
1. One categorical draw over {no-click, pos 1..K}: θ_0 = exp(yᵀφ) (context-only no-click score), θ_ℓ = exp(g(z)ᵀΨ_{s_ℓ})·exp(γ_ℓ) + exp(α_ℓ), P(click ℓ | slate) = θ_ℓ / (θ_0 + Σ_k θ_k), P(any click) = 1 - θ_0/Z.
2. Fit by maximum likelihood on logged (context, slate, reward, rank) tuples; it is the "exposure-aware MNL with no-purchase" written for recsys, O(K) per example, no catalog-wide softmax.
3. Because θ_0 does not depend on the slate, P(any click) is monotone in Σ_k θ_k: good slates get clicked more — the "slate quality" effect is *built in*, and the additive α_ℓ term captures accidental clicks (a floor on per-item click prob that helps cold rows).

## Relevance to our problem
This is the exact likelihood our 11-way MNL slate transformer already optimises, but PRR makes two things explicit that we can lift as features / decompositions: (a) the no-click utility should be a function of *user context only* (e.g. user's historical click rate, number of prior events, time-of-day), not of the slate; (b) per-item click prob factorises as P(any click | slate) × P(item | click, slate). Our Caruana blend mixes models that estimate these two terms with different quality — PRR suggests fitting them separately: a "reward" model for P(any click) (binary per event, slate-level features, all users incl. cold) and a "rank" model for P(item | click) (only clicked events, in-slate softmax), then multiplying. For cold users P(any click) is close to the global/time prior and P(item | click) ≈ 1/10 + item popularity — the product is better calibrated across users than a single pointwise GBDT, which matters for *global* AUC.

## Testable in ≤3 h on our features?
**yes.** How: (1) train LightGBM binary "reward" model at event level (label = event has a click; features = user history length, user hist click rate, slate logsumexp/max/mean of MAP-taste utilities, slate item-popularity stats, time features); (2) use the existing MNL slate transformer's in-slate softmax (dropping outside option, renormalised over 10 items) as P(item | click); (3) score = P(any click) × P(item | click); add as a new blend member and also as a GBDT column. Also try replacing our pointwise score with rank-blend of (score) and existing blend.

## Expected effect on global AUC and risk
+0.0002 to +0.0006 on global AUC (the decomposition mostly fixes cross-event calibration, which is where global AUC differs from per-slate AUC; the cold-user segment benefits since P(any click) is estimable without history). Risk: medium-low — the product can be worse than the pointwise model on warm users if P(any click) is noisy; blend weight by Caruana handles this.

**Caveat vs ALREADY_TRIED.md:** "P(any) recalibration" was already tried and was NEGATIVE, and slate-relative within-event terms have been val-positive / public-negative. The PRR angle that is *not* yet covered is the no-click utility being context-only (user activity, time) rather than slate-dependent — i.e. test the *reward* model with user/time features only and the slate aggregates removed; if it also fails to transfer, drop the lane.
