# BLOB: A Probabilistic Model for Recommendation that Combines Organic and Bandit Signals
- **Authors / venue / year:** Otmane Sakhi, Stephen Bonner, David Rohde, Flavian Vasile (Criteo AI Lab) / KDD 2020, arXiv 2008.12504 / 2020
- **URL:** https://arxiv.org/abs/2008.12504
- **Topic lane:** snowball from PRR / RecSim (backward, level 1: cited by PRR as the Criteo Bayesian predecessor; Criteo off-policy / likelihood line (c))
- **Licence / PDF stored:** link only

## 3-line takeaway
1. User latent ω_u ~ N(0, I_K); organic views v ~ Categorical(softmax(Ψω_u + ρ)); bandit click c | a ~ Bernoulli(σ(β_aᵀω_u + κ_a)) with per-item recommendability intercept κ_a and NO user-level bias term.
2. The click-response embeddings β are *priored on the organic embeddings*: β | Ψ ~ MatrixNormal(s⁺(w_a)·Ψ, s⁺(w_b)·ΨΨᵀ, s⁺(w_b)·ΨᵀΨ/P) — i.e. β_a = a·ψ_a + low-rank correction, with learned scalars w_a (action–history similarity strength) and w_b (action–action / history–history covariance strength); only two hyper-scalars govern how much the bandit model trusts the organic geometry.
3. For the user, only the posterior mean of ω_u from the (short) organic history is used at decision time; the N(0, I) prior shrinks it toward 0 for short histories, so the click logit for a cold user collapses to κ_a (item intercept) — the model degrades gracefully to a popularity ranking.

## Relevance to our problem
Our "organic" signal is the ≤20-click history (item co-occurrence geometry = MAP taste vectors ψ_i) and our "bandit" signal is the slate click. BLOB says: do not learn an independent click-side item vector; learn β_i = a·ψ_i + δ_i with δ shrunk by a *global* learned scalar, plus an item intercept κ_i. Our MNL slate transformer and ALS members learn item vectors from clicks freely, which for rarely-exposed items is high-variance; our MAP-taste members fix β = ψ (a = 1, δ = 0). BLOB's middle ground is a 2–3-hyperparameter hierarchical tie, and the item intercept κ_i is the explicit no-click-relative popularity (cf. S_lance_mnl_bandit_epoch_estimator.md). Also the "history–history" term (K×K covariance ΨᵀΨ/P) is a cheap way to express how *coherent* a user's clicked items are — a precision proxy for the user vector that our models only get through MC-u marginalisation.

## Testable in ≤3 h on our features?
**yes.** How: (1) 1.5 h: in the existing MNL slate transformer (or a plain 11-way softmax linear model), parametrise the item vector as β_i = a·ψ_i^{MAP} + δ_i with ψ fixed, scalar a learned, L2 on δ with weight λ swept over {∞ (δ=0), 10, 1, 0.1}, plus free item intercept κ_i and outside-option logit 0; fit on train, read slate log-likelihood and AUC per history bin on the house halves. (2) 30 min feature: history coherence = mean pairwise cosine of ψ over the user's clicked items (and its product with the user×item dot) as GBDT columns for users with ≥2 clicks; for 1-click users coherence is undefined → use the item's cluster tightness.

## Expected effect on global AUC and risk
+0.0001 to +0.0003 on global AUC (item-side variance reduction for rare items helps all users slightly; the structural change is small because MAP taste already fixes a = 1). Risk: low–medium; the swept λ may just pick δ = 0 (then the lane is confirmed null in <2 h). Not a within-event term, so no public-transfer penalty expected.
