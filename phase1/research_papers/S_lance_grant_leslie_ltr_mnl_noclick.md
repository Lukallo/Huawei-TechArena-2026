# Learning to Rank under Multinomial Logit Choice
- **Authors / venue / year:** James A. Grant, David S. Leslie (Lancaster) / arXiv 2009.03207, JMLR 2023 / 2020–2023
- **URL:** https://arxiv.org/abs/2009.03207
- **Topic lane:** snowball from PRR / RecSim (backward, level 1: PRR's "MNL with no-click" lineage; cited next to PRR in slate-MNL searches)
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Slate click model: P(click slot k | slate) = λ_k·α_{item(k)} / (1 + Σ_v λ_v·α_{item(v)}), P(no-click) = 1/(1+Σ λα). The outside option has FIXED weight 1 (not learned); items carry attractiveness α_j, positions carry λ_k.
2. Under this model the number of clicked slates before a no-click (same list) is Geometric with parameter 1/(1+Σλα); the MLE of attractiveness is a closed-form ratio of click counts to exposure weights (α̂_j = clicks_j / Σ λ over its placements), unbiased, with a geometric-martingale concentration bound; unknown λ handled by a 2-line EM with λ_1 ≡ 1.
3. With few observations the estimate of an unseen item/position collapses to 0 and must be floored at ε; i.e. the sparsity failure mode is in the *attractiveness ratio*, not in the choice rule.

## Relevance to our problem
This is the simplest statistically-grounded form of the "one MNL draw per slate + constant outside option" generator we rank at 65 %. It makes two things explicit that we can use directly. (i) IIA with a constant outside option: P(click i | slate)/P(no-click | slate) = α_i (position-free in our data), *independent of the nine co-shown items*. So the item attractiveness relative to no-click is estimable from clicks_i / (number of no-click slates containing i) with no slate normalisation and no softmax fit — a clean popularity prior for 0–2-event users. (ii) The user-side analogue: if the outside option is user-only (c_u), the clicked-events : no-click-events ratio of the user estimates Σ_slate α / c_u, and streaks of clicked events between no-clicks are memoryless (geometric). A rising hazard of "no-click" with streak length would instead indicate a budget / boredom mechanism (KuaiSim-style), which is the 35 % alternative.

## Testable in ≤3 h on our features?
**yes.** How: (a) 30 min generator diagnostic on train: per user, sequence of event labels (clicked / no-click); compute empirical hazard h(s) = P(no-click at event t | s consecutive clicked events before) for s = 0..6 and the same for time-gap bins. Flat h(s) ⇒ constant/user-only outside option (MNL draw); rising h(s) ⇒ budget/boredom. Also check that clicks_i/(no-click exposures of i) is stable across the ~20 exposure groups (IIA test). (b) 1 h feature: r_i = (clicks_i + a) / (no-click exposures_i + b) (EB-smoothed, training-period-only, time-safe) and its user-side twin r_u = (clicked events_u + a')/(no-click events_u + b'); add log r_i, log r_u and log r_i + log r_u as GBDT columns and as the "outside-option-relative" score for 0–1-event users in the blend. (c) 1 h: replace the learned outside-option bias in the MNL slate transformer by a fixed 0 logit plus log r_u offset (Grant–Leslie normalisation) and compare slate log-likelihood on the house halves.

## Expected effect on global AUC and risk
+0.0000 to +0.0004 on global AUC (mostly cold rows: a slate-free item prior that is consistent under the hypothesised generator; existing popularity features are exposure-normalised rather than no-click-normalised, so the column is cheap but partially redundant). Risk: low — between-user / between-item quantities, not within-event terms, so the val→public transfer problem does not apply; the diagnostic in (a) has independent value for pinning the generator.
