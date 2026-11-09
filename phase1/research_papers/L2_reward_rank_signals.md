# Combining Reward and Rank Signals for Slate Recommendation
- **Authors / venue / year:** Imad Aouali, Sergey Ivanov, Mike Gartrell, David Rohde, Flavian Vasile, Victor Zaytsev, Diego Legrand (Criteo) / KDD'21 Workshop on Bayesian Causal Inference for Real-World Interactive Systems, arXiv 2107.12455 / 2021
- **URL:** https://arxiv.org/abs/2107.12455
- **Topic lane:** 2 slate/exposure
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Simplest "MNL with no-purchase" for slates: per-item score θ_i ≥ 0, global no-click score φ ≥ 0; for slate a, q(no click) = φ/(φ+Σ_j θ_{a_j}), p(click i) = θ_{a_i}/(φ+Σ_j θ_{a_j}); Gamma priors, MAP or Stan.
2. Three likelihoods: Reward (uses only "was the slate clicked"), Rank (uses only which item was clicked, drops φ), Full (multinomial over no-click + K items). Full always beats both; Reward degrades fastest as slate size grows; Rank ≡ Full only when φ = 0.
3. In their synthetic study φ=100 vs θ∈[1,6], i.e. the outside option dominates (no-click majority), the regime our data is in — so models that *only* learn from clicked events (in-slate softmax, pairwise rank losses) throw away the φ information that calibrates scores across slates.

## Relevance to our problem
Directly tells us which of our models mis-specify the generative form: any in-slate-only softmax/pairwise model (Rank) ignores φ and is miscalibrated across events; any pointwise binary model (closer to Reward+independent Bernoulli) ignores the within-slate competition. The Full likelihood = our 11-way MNL transformer, which is the right form if the simulator is MNL-with-outside-option. The paper's closed-form, non-personalised version is a strong *cold-user* estimator: with θ_i = item attractiveness (Gamma-posterior from item click/impression counts) and φ shared, P(click i | slate) for a user with no history is θ_i/(φ+Σ_j θ_{a_j}) — a slate-normalised item popularity, which differs from raw item CTR precisely on slates where many popular items compete.

## Testable in ≤3 h on our features?
**yes.** How: (1) estimate θ_i by MAP on train (Gamma prior, closed form: θ_i ∝ clicks_i / Σ_{slates containing i} 1/(φ+Σθ) iterated 10 times, φ from global no-click rate); (2) add θ_i/(φ+Σ_j θ_{a_j}) and φ/(φ+Σθ) as GBDT columns (the latter is a per-event "slate attractiveness" column); (3) also use it as the fallback score for 0-history users in the blend (replace/average with current cold-user score). Optionally personalise θ_i by multiplying with exp(taste utility) and renormalising.

## Expected effect on global AUC and risk
+0.0001 to +0.0003, mostly on 0–1-event users (26% of rows, AUC 0.75–0.79) where slate-normalised popularity is strictly more informative than raw item CTR. Risk: low; closed-form, minutes to compute.
