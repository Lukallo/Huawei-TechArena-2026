# Fresh-eyes pass 2 (Sonnet): nothing survives

Method: 3 passes. Pass 1 listed 12 candidates from first principles. Pass 2 crossed off those matching the dead list. Pass 3 ran cheap checks (train.npz only, under 2 GB, labels only inside the compared window, scratch scripts outside the repo).

## Crossed off against the dead list (no check needed)
- Hidden engagement state (outcome of the last event) -> see check C4.
- Posterior-predictive instead of plug-in taste score -> same as seed-averaged taste vectors, per-user beta, history-length features in the GBDT.
- Multi-cutoff stacked training for eval-like rows -> the c2_/c3_/d6_ files show it exists.
- Lambda/global-AUC objective instead of BCE -> blend and stack variants, share temperature.
- Cold-user handling from slate mix -> exposure channel and transductive features.
- Pairwise slate interactions, sampling without replacement -> slate-context and co-show aggregates (and C5 shows no duplicates, so nothing to exploit).
- Warm-up click density as a has-click prior -> diag r14_warmrate (+0.00002).

## Checks run (all numbers measured)
- C1 item x time-of-day. Split days 0-3 / 4-6. Item-by-6-bin lift (shrunk) scored on later days, event-demeaned: AUC 0.5045 with the true bin. Shifting the bin to a wrong one gives 0.5038 to 0.5051. No item time preference. Dead.
- C2 user x time-of-day for has-click. User rate 0.619 event-AUC; user-by-bin rate 0.605, and shifted bins score the same 0.605-0.607. Click rate by 4h bin is flat 0.627-0.632, by day 0.626-0.632. Dead.
- C3 click delay. History click timestamp equals the train event timestamp exactly in 19,154 of 19,154 matches, and every timestamp is a whole minute. No delay signal exists in history.
- C4 state dependence. Within-user lag-1 click autocorrelation (weighted pair statistic): real -0.0521, shuffled-within-user -0.0515 to -0.0548. Same thing; no hidden engagement state. Gap-since-last-event residual is 0.000 +/- 0.002 in every gap bucket.
- C5 slates. 686,824 distinct slates, 0 duplicate items within a slate, same-timestamp neighbours share 0.003 items on average. No shared-slate structure.
- C6 item embedding prior. Fit item vectors (K=24, cutoff day 4) are near-isotropic: top 8 spectrum entries equal 0.06 each, k-means with K=20 leaves 0.69 of variance within clusters. A group/cluster hierarchical prior has nothing to shrink to.
- C7 has-click predictability. Per-user true sd of P(any) is about 0.14 (observed 0.147 vs binomial 0.044 at n>=80), but events per user median is 8, so reliability is low (R2 0.34 from own early rate alone). Adding history length, warm span, history diversity and slate popularity lifts R2 to 0.38, driven by hl/span (warm density), which the models already use. Slate popularity proxies add nothing (corr -0.01).

## Survivors
None at the +0.001 level. The only unexploited quantity I found is user P(any) noise (C7), and its available covariates are already features (r14_warmrate shows +0.00002).

## Verdict
The data is fully accounted for by: taste + exposure + per-user no-click propensity + noise. The 0.003 gap to the leaders looks like estimation efficiency (joint latent fit, posterior quality, blend), not an unseen signal. Nothing to try that is both new and cheap.
