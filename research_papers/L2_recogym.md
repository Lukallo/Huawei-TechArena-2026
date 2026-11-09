# RecoGym: A Reinforcement Learning Environment for the problem of Product Recommendation in Online Advertising
- **Authors / venue / year:** David Rohde, Stephen Bonner, Travis Dunlop, Flavian Vasile, Alexandros Karatzoglou (Criteo) / REVEAL workshop @ RecSys'18, arXiv 1808.00720 / 2018
- **URL:** https://arxiv.org/abs/1808.00720
- **Topic lane:** 2 slate/exposure
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Users belong to latent clusters in a parameterisable hidden space; organic view v_{u,p,t} ~ Bernoulli(σ(Λ_{u,p,t})) where Λ is a user×product log-odds (in the code: Λ = ω_uᵀβ_p with Gaussian ω, β); bandit click Φ = f(Λ + ε), i.e. **independent Bernoulli per shown item with a sigmoid of a low-rank user·item score plus noise and a global offset** (code: μ_bandit shifts CTR to ~1–2%).
2. No separate no-click entity: each recommendation is an independent binary; the user alternates between organic sessions (browsing, which reveals taste) and bandit sessions in a Markov chain, and Φ is time-indexed to allow drift/ad fatigue (not drifting by default).
3. Organic history (what the user viewed) is the only taste signal, exactly like our "last ≤20 clicks"; the recommended item is a single item per bandit event (K=1), not a slate.

## Relevance to our problem
RecoGym is the main *alternative* generative hypothesis to MNL: independent Bernoulli(σ(u·v + b)) per candidate. Under this form (i) slate composition does **not** change an item's click prob, (ii) multiple clicks per slate would be possible — but our data has at most one click per 10-item slate, which is strong evidence *against* independent-Bernoulli and *for* a single categorical draw with an outside option (RecSim NG / PRR / FINN form). So the paper's value is diagnostic: it tells us a pointwise sigmoid GBDT is the wrong likelihood, and that slate-normalised features should carry signal. A quick check: under MNL, P(click at all) should increase with the slate's logsumexp utility; under Bernoulli it increases with the *sum* of sigmoids — fit both and compare log-loss on held-out events.

## Testable in ≤3 h on our features?
**yes.** How: diagnostic only — compute per event S1 = Σ_j σ(a_j + b) and S2 = logsumexp_j(a_j) from MAP-taste utilities; fit two 1-feature logistic models for P(any click | event) and compare log-loss / AUC. Whichever wins tells us which slate-aggregate column (sum-of-sigmoid vs logsumexp) to feed to the GBDT; add the winner as a column.

## Expected effect on global AUC and risk
+0.0000 to +0.0002 directly; main value is choosing the right slate-aggregate feature for the other lane-2 items. Risk: none (diagnostic).
