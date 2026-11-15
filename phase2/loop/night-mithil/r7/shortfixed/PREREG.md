# Round 3: VENUE_SHORT_FIXED=100 (#120) vs lane A default, pre-registered 2026-11-15 11:03 UTC, before any run
Code: the round-3 build's own offer.py (tk_venue_r3b = 9f94d04): OfferModel(lib="lgb", device="cpu", seed=s) vs
OfferModel(..., short_fixed_rounds=100) = what VENUE_SHORT_FIXED=100 sets at build time. Nothing else differs.
Data: round-3 feedback (organiser 3-item slates, 6-8 Jan 2025 UTC; 1,999,900 events). Both splits are in lane A's SHORT regime.
- Split A: fit on events < 2025-01-08 00:00 (1736294400), test = 8 Jan.  Split B: fit < 2025-01-07 00:00 (1736208000), test = 7 Jan.
- Test slates: one-click slates with >= 2 items; test histories from the fit period only (serving-like).
- Metric: within-slate AUC (decider) and slate_acc; paired per slate, 1,000-resample user bootstrap; seeds 0 and 1.
- Control: permuted training item ids (one random bijection, seed 0) for the switch-on model: within-slate AUC must be < 0.52.
PASS iff: AUC(on) - AUC(default) has z >= 2 on BOTH splits at seed 0, > 0 on both at seed 1, and the control < 0.52 on both.
Also reported: smoothed item CTR (prior 20) on the same slates. If memory forces a user subsample, the same subsample is used for
both arms and it is reported. PASS only makes it a candidate: it still needs check_local with the switch on and Luka/Adarsh's call.
