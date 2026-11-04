# Scalable Recommendation with Hierarchical Poisson Factorization

- **Authors / venue / year:** Prem Gopalan, Jake M. Hofman, David M. Blei / UAI 2015 (arXiv 1311.1704, 2013)
- **URL:** https://arxiv.org/abs/1311.1704
- **Found via:** simulator-inversion thread (ML / bandit / causal), level 1 (seed list item 4)
- **Topic lane:** 1 cold-start (hierarchical prior for user vectors)

## 3-line takeaway
1. Generative model: user activity ξ_u ~ Gamma(a′, a′/b′); user weights θ_uk ~ Gamma(a, ξ_u) (rate = ξ_u, so E[θ_uk] = a/ξ_u for *all* k); item popularity η_i ~ Gamma(c′, c′/d′); β_ik ~ Gamma(c, η_i); counts y_ui ~ Poisson(θ_uᵀ β_i). The per-user scalar ξ_u multiplies the whole user vector: a thin user's θ_u shrinks *as a block* toward small values, a heavy user's grows, and the direction of θ_u is learned separately from its length.
2. Inference is mean-field variational with auxiliary z_uik ~ Poisson(θ_uk β_ik); the update for the user's shape is γ_uk^shp = a + Σ_i y_ui φ_uik and the rate γ_uk^rte = ξ̂_u + Σ_i E[β_ik]; the activity update κ_u^rte = a′/b′ + Σ_k E[θ_uk] — closed form, O(non-zeros).
3. Only non-zero entries enter the likelihood (missing = Poisson zeros, implicitly down-weighted); Fig. 5 shows HPF ≥ MF/NMF/LDA at every user-activity percentile including the bottom 10 %, i.e. the activity-scaled prior is what keeps light users from being over-fitted.

## Relevance to our problem
HPF's ξ_u is a Gamma prior on the *scale* of the user vector, learned jointly with its direction: the length of the user vector encodes "how much evidence / how peaked", and the dot product θ_uᵀβ_i therefore shrinks all of a thin user's scores toward the item popularity term. In our vMF/MAP pipeline the analogous object is the posterior concentration κ_u (norm of the resultant Σ v_click + κ₀μ₀) and the per-user c_u / β_u temperature — both already explored (UCU ≈ 0, per-user β_u mixed) and A3 (κ(n)) is in flight. So HPF is **equivalent to A3 + MC-u marginalisation, not new**: the one genuinely different ingredient is that HPF puts the user-level scale *inside the likelihood* for warm and cold users alike (items also get a popularity scale η_i, i.e. the Poisson analogue of our item-CTR pseudo-count), and that the Gamma prior makes the per-user shrinkage multiplicative rather than additive. We could borrow the diagnostic: plot AUC against user-activity percentile for each blend member (HPF Fig. 5 style) to see which member actually carries the 1–4-click rows.

## Testable in ≤3 h on GBDT + posterior-taste features?
**no** (as a new lane) — the only quick, non-overlapping item is the Fig.-5 diagnostic: per blend member, AUC by pre-cutoff click-count bucket (0,1,2,3,4,5–9,10+), to pick members for a cold-aware re-blend; but activity-conditioned blend weights already LOSE (R174), so this is read-only.

## Expected effect on global AUC and risk
~0 beyond A3 / MC-u. Listed to close the "per-user activity scale" idea: it is the Poisson version of what is shipped/in flight.
