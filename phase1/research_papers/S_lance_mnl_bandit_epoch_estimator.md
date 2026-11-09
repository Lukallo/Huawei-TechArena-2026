# MNL-Bandit: A Dynamic Learning Approach to Assortment Selection
- **Authors / venue / year:** Shipra Agrawal, Vashist Avadhanula, Vineet Goyal, Assaf Zeevi (Columbia) / arXiv 1706.03880; Operations Research 67(5) 2019 / 2017–2019
- **URL:** https://arxiv.org/abs/1706.03880
- **Topic lane:** snowball from PRR / RecSim (backward, level 2: the MNL-with-outside-option estimation trick that Grant & Leslie 2009.03207 and the slate-MNL line build on)
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Choice over an offered set S plus outside option: P(i | S) = v_i / (v_0 + Σ_{j∈S} v_j), with v_0 ≡ 1 as the normalisation; a "no-purchase" is just the outside option being drawn.
2. Epoch trick: offer S repeatedly until a no-purchase; the number of times item i is chosen in the epoch is Geometric-ish with E = v_i — an *unbiased* estimator of v_i that needs no knowledge of the other items in S, because P(i|S)/P(0|S) = v_i/v_0 does not depend on S (IIA).
3. Confidence bounds on v̂_i shrink as 1/√(#epochs containing i); untried items default to an optimistic value — the sparse-data behaviour is entirely driven by how many *no-purchase-terminated* epochs the item appears in.

## Relevance to our problem
If the organiser's generator is one MNL draw per slate with a constant (or user-only) outside option, then item attractiveness relative to no-click is identified by the ratio (clicks on i) / (events where i was shown and nobody clicked), *regardless of co-shown items and exposure group*. This is a different estimator from our exposure-normalised popularity (clicks_i / exposures_i), which under MNL depends on the quality of the slates item i appears in (confounding by exposure group). For cold users, whose score is dominated by item-side terms, an unconfounded item prior is exactly the missing precision. The same identity gives a one-line GENERATOR TEST: under MNL + constant outside option, odds(click i : no-click) must be the same for item i across exposure groups; under independent Bernoulli clicks (or a budget model) it is not.

## Testable in ≤3 h on our features?
**yes.** How: (1) 45 min: from the training period compute for every item n_click_i, n_noclick_exposure_i; EB-smooth v̂_i = (n_click_i + m·p̄)/(n_noclick_exposure_i + m) with m chosen by held-out slate likelihood; compute per exposure group g the same ratio v̂_{i,g} and report the between-group dispersion of log v̂_{i,g} vs its binomial noise (IIA test: χ² ≈ dof ⇒ MNL-consistent). (2) 1 h: add log v̂_i and the MNL-implied slate click probability v̂_i/(1 + Σ_slate v̂_j) as GBDT columns and as a stand-alone member on 0-event users; compare against the existing popularity column on the house halves. (3) optional 1 h: use v̂_i as a fixed item intercept (not learned) in the MNL slate transformer and let the network learn only the user×item part — reduces item-intercept variance for rare items.

## Expected effect on global AUC and risk
+0.0001 to +0.0004 on global AUC if the IIA test passes (the gain is concentrated in 0–1-event rows where item priors dominate); ≈0 if the generator is Bernoulli/budget, in which case the test itself is the deliverable (it moves the 65/35 generator split). Risk: low — between-item quantity, leakage-safe if computed on training period only; redundancy with existing popularity is the main downside.
