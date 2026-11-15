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
Amendment (11:06 UTC, after an out-of-memory kill and before any metric was computed): the full split-B fit was
OOM-killed at 13.3 GB, so both arms use the same 40 % of users (crc32(user_id) % 100 < 40), as the rule above allows.

## Result (11:20 UTC): **FAIL as registered** (clause 1: split A z -0.42)
| cell | default AUC | switch AUC | Δ AUC (z) | Δ slate_acc (z) | CTR AUC |
|---|---|---|---|---|---|
| B seed 0 | 0.5573 | 0.5727 | +0.0154 ± 0.0038 (4.03) | +0.0130 (2.62) | 0.5741 |
| B seed 1 | 0.5632 | 0.5738 | +0.0106 ± 0.0034 (3.12) | +0.0126 (2.83) | 0.5741 |
| A seed 0 | 0.5707 | 0.5691 | −0.0015 ± 0.0036 (−0.42) | −0.0084 (−1.52) | 0.5740 |
| A seed 1 | 0.5711 | 0.5686 | −0.0025 ± 0.0035 (−0.71) | −0.0082 (−1.62) | 0.5740 |
Permuted-id control (switch on): B 0.5012, A 0.5009 (< 0.52). Peak RSS: 1-day fit ~6-7 GB, 2-day fit ~13 GB (40 % of users).
Reading: the switch helps only on a 1-day fit; with 2 days (the real build's case) default lane A already equals smoothed CTR.
