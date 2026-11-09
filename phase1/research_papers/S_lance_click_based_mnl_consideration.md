# The Click-Based MNL Model: A Framework for Modeling Click Data in Assortment Optimization
- **Authors / venue / year:** Ali Aouad, Jacob Feldman, Danny Segev, Dennis J. Zhang / Management Science 71(8), 2025 (SSRN 3340620, first version 2019)
- **URL:** https://pubsonline.informs.org/doi/10.1287/mnsc.2021.00281 (SSRN: https://doi.org/10.2139/ssrn.3340620)
- **Topic lane:** snowball from PRR / RecSim (forward, level 2: "consider-then-choose" slate choice with outside option fitted on logged personalised 6-item displays)
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Two-stage random-utility model on a displayed assortment: the customer forms a consideration set (items clicked), then chooses by MNL among the considered items plus the outside option; non-considered items have zero choice probability.
2. Fitted on Alibaba logs of personalised 6-product displays with sales + click data; the consideration stage is estimated with ML classifiers, the choice stage by MNL likelihood; outperforms plain MNL and latent-class MNL "in certain settings".
3. Key structural point for log-fitted slate models: the outside option competes only with the *considered* subset, so the no-click probability depends on how many items pass consideration — a slate-quality-dependent outside option, unlike PRR / Grant–Leslie where it is constant.

## Relevance to our problem
We observe at most one click per slate and no browsing, so the consideration stage is latent for us; the model is directly relevant only as the alternative generator hypothesis in which the outside option *is* slate-dependent (e.g. P(no-click) falls with the count of items above a taste threshold, not with the logsumexp). If the organiser's simulator used a threshold/consideration step, our logsumexp-based P(any click) aggregate would be mis-specified while a "count of items with utility > τ" aggregate would fit; this is a cheap addition to the B2 diagnostic. For 0–2-event users the consideration model implies a *harder* outside option (fewer items pass an uncertain taste threshold), which would show up as a lower click rate for thin users than MNL predicts.

## Testable in ≤3 h on our features?
**yes (diagnostic only).** How: 1 h on the house halves: fit three event-level logistic models for "event has a click" from the MAP-taste utilities u_1..u_10 of the slate: (i) logsumexp(u) (MNL + constant outside option), (ii) Σ_k σ(u_k) (independent Bernoulli), (iii) #{k : u_k > τ} with τ swept (consider-then-choose). Compare held-out log-loss and the dependence of residual click rate on history length; the winner tells us which slate aggregate (if any) deserves a column. Do not ship the aggregate as a within-event feature (block closed); use it only as an event-level P(any) term if (iii) wins decisively.

## Expected effect on global AUC and risk
0 to +0.0002 on global AUC directly (P(any) recalibration was already negative); the main value is generator identification: a decisive win for (iii) would reorder the whole lane list. Risk: low cost, high chance of a null result.
