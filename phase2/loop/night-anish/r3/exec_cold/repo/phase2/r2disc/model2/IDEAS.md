# A stronger choice model for mode 4 - findings (14 Nov, ~17:10 Dublin)

Folder: C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/model2/
Scope: same emulation as bestresp/ (history = pre-round + round-1 events before day T, test = clicked round-1 rows >= T,
user state frozen at T). Current mode 4 reproduced exactly (T=4: on-slate 76.9, LB 47.8, h2h vs shipped +20.7, dEST +2.8).
SEs = user bootstrap (300). Halves = md5(user) % 2, as in the harness.

## Verdict (plain)
**Nothing beats the current mode 4 robustly. Keep mode 4 as it is.** Richer features move held-out log-likelihood by
0.1-0.8 %, top-1 by +0.3..+0.8 points, and the exactly-scored head-to-head against current mode 4 is noise
(+8 (SE 15) at T=4, -3 (SE 7) at T=3). Non-linearity (LightGBM) is worse than the linear model. The "times seen"
features asked for at 17:00 are strongly predictive online but HURT when the state is frozen (as it is at predict time).

## 1. Held-out log-likelihood / top-1 on real test slates (per clicked event; higher = better)
| model (conditional logit, L2=1) | k | T=4 LL (h0/h1) top-1 | T=3 LL (h0/h1) top-1 | T=2 LL (h0/h1) top-1 |
|---|---|---|---|---|
| current mode 4 (20 features) | 20 | -1.1186 (-1.1125/-1.1249) 58.13 | -1.1759 (-1.1773/-1.1745) 56.14 | -1.2459 (-1.2569/-1.2349) 52.83 |
| + item + interaction features ("RICH") | 43 | -1.1172 (-1.1063/-1.1286) 58.57 | -1.1664 (-1.1656/-1.1672) 56.95 | -1.2431 (-1.2568/-1.2293) 53.15 |
| + times-seen features | 29 | -1.1206 (-1.1124/-1.1292) 58.34 | -1.1717 56.47 | -1.2555 (-1.2692/-1.2417) 52.82 |
| RICH + times-seen | 52 | -1.1199 58.54 | -1.1662 57.01 | -1.2517 52.96 |
| current features, training lags 0+1 | 20 | -1.1170 58.05 | -1.1731 56.19 | (no lag eligible) |
| RICH + seen + staleness, lags 0+1 | 60 | -1.1203 58.77 | -1.1652 56.75 | -1.2547 52.59 |
SE of the LL difference vs current: RICH 0.0021 / 0.0019 / 0.0026 (so +0.7 / +5.0 / +1.1 SE); times-seen 0.0015 /
0.0011 / 0.0018 (-1.3 / +3.8 / **-5.3** SE); lags 0+1 0.0004 / 0.0002 (+4 / +14 SE, but the gain is 0.0016-0.0028 nats).
L2 = 10 / 100 and binned click-count / relative-max / rival-frequency one-hots: no change (within 0.0005).

RICH = ln(1+round-1 clicks), round-1 click share, pooled win rate, win rate against the user's other favourites,
time since last shown, lost-on-last-slate, last-click streak, 1/rank, and interactions of is-top / clicks / never-seen
with user activity, number of distinct favourites, time since the user's previous event, mean slate size, rival frequency.

## 2. Non-linearity: LightGBM listwise (rank_xendcg; fit2-comparable features, temperature fitted on a 20 % user holdout)
- With the leave-one-out item win-share features LightGBM decodes the label (holdout LL -0.6, test LL -1.25..-1.70,
  top-1 44-57): a leakage trap for any tree model on these features (not checked whether the earlier LightGBM attempt hit it).
- Without those features (lgb3.py): LightGBM test LL -1.184..-1.200 (T=4) / -1.217..-1.229 (T=3), top-1 57.1-57.9 /
  55.7-56.1, versus the linear model on the SAME features -1.145..-1.153 / -1.187..-1.200, top-1 57.9-58.2 / 55.9-56.1.
  No gain from trees (7 or 15 leaves, 100 or 300 trees). The linear clogit is the right model class here.

## 3. Policy metrics at delta = 0.10 (vs shipped rule "S" and vs current mode 4 "M")
| variant | T | on-slate % | on-slate score | LB | dLB vs M (SE) | h2h vs S: n, d (SE) | h2h vs M: n, d (SE) | calibrated dEST vs S (SE) | dEST vs M (SE), h0/h1 | dEST vs M, off-slate valued by mode 4's model |
|---|---|---|---|---|---|---|---|---|---|---|
| current mode 4 | 4 | 76.9 | 62.2 | 47.8 | - | 290, +20.7 (4.8) | - | +2.82 (0.38) | - | - |
| RICH | 4 | 69.0 | 63.7 | 43.9 | -3.90 (0.34) | 226, +24.8 (5.4) | 48, +8.3 (14.9) | +4.24 (0.42) | +1.41 (0.22), 1.59/1.22 | -0.64 (0.25) |
| lags 0+1 | 4 | 77.3 | 62.4 | 48.2 | +0.35 | 295, +23.7 (4.5) | 7, +57 (34) | +3.13 (0.37) | +0.31 (0.08), 0.43/0.20 | +0.19 (0.08) |
| seen + staleness, lags 0+1 | 4 | 79.5 | 61.3 | 48.7 | +0.90 | 306, +15.0 (4.9) | 70, -11.4 (9.8) | +2.30 (0.36) | -0.51 (0.19) | -0.39 (0.19) |
| current mode 4 | 3 | 77.7 | 60.2 | 46.8 | - | 625, +20.6 (4.1) | - | +3.03 (0.32) | - | - |
| RICH | 3 | 70.7 | 60.9 | 43.0 | -3.77 (0.28) | 457, +21.7 (4.6) | 175, -3.4 (7.4) | +3.95 (0.33) | +0.92 (0.18), 1.02/0.82 | -0.85 (0.19) |
| lags 0+1 | 3 | 77.3 | 60.3 | 46.6 | -0.16 | 611, +21.0 (3.7) | 34, +8.8 (12.2) | +3.13 (0.32) | +0.11 (0.05), 0.15/0.06 | +0.04 (0.05) |
| seen + staleness, lags 0+1 | 3 | 81.2 | 58.9 | 47.8 | +1.04 | 652, +10.9 (3.7) | 261, **-18.0 (5.7)** | +2.02 (0.27) | -1.00 (0.18) | -0.73 (0.16) |
How to read the two dEST-vs-M columns: the calibrated estimate values a policy's off-slate picks with ITS OWN model
(x c = 0.92, measured as in bestresp/est.py), so a model that picks more off-slate items (RICH: 69 % on-slate vs 77 %)
grades its own homework: +1.4 / +0.9. Valued with mode 4's model instead it is -0.6 / -0.9 (biased the other way,
since mode 4 picks its own argmax). The only model-free number is the head-to-head, and it is zero within noise.
Delta 0.05 / 0.15 / 0.20 do not change the picture (fit4.0.log, fit3.0.log).

## 4. The 17:00 hints, tested (diag.py, exact online state before each round-1 pooled clicked event)
- Click rate vs times already seen is steep: never clicked 14.5 % (first exposure) -> 9.6 / 8.2 / 6.4 / 4.8 / 2.8 %
  at 1 / 2 / 3 / 4-5 / 10+ earlier shows; clicked once 33.9 % at 1 show -> 9.5 % at 10+; clicked twice 54 % -> 22 %;
  clicked 3x 73 % -> 33 %. By shows since the item's last click: 46.6 % (0) / 37.2 / 30.1 / 25.7 / 16.6 / 10.1 % (10+).
- Last-clicked item, when on the slate, wins 58 % within 3 h, 52 % at 3-8 h, 49 % at 8-24 h, 45 % after a day
  (by its click count: 31-45 % at 1 click, 71-76 % at 5+). Time since the user's previous event: flat (66-73 %).
- Daypart (same 6-hour slot share minus overall share): no consistent lift.
- As model features (ln shows-since-last-click + bins, ln times seen, is-last x hours, and per-row staleness: expected
  extra exposures f x k, with k = the user's earlier rows in the round, trained with 1-2-day-stale states): held-out LL
  -5 SE at T=2, head-to-head vs mode 4 -18 (SE 5.7) at T=3. Likely reason (not proven): these counts are only informative when fresh; mode 4
  already carries their stable part (ln non-clicks, ln losses, smoothed user CTR). They would matter only if the state
  could be refreshed inside the round, which predict() cannot do.

## 5. Delivered module
`bestresp.py` in this folder: drop-in, same `pick()` signature and return, numpy + pandas only.
- `pick(..., feats=BASE, lags=(0,))` reproduces current mode 4 pick-for-pick (0.00 % different on the emulation at T=4
  and T=3 and on all 61,610 warm rows of the real round-2 input).
- Default = current 20 features + training lags (0, 1) (also trains on 1-day-stale states): differs from mode 4 on
  1.6 % / 1.2 % of emulated rows and 2.85 % of real round-2 rows; dLB vs mode 4 +0.28 (0.11) at T=4, -0.20 (0.07) at
  T=3. A wash - not a reason to swap.
- `feats=RICH` available, not recommended (13.1 % of round-2 picks change, mostly to items rivals did not offer).
- Runtime on the real round-2 input (175k events, 75k rows, laptop, single thread): 11.1 s default, 11.6 s RICH
  (original 10.6 s).

## Scripts
core2.py (features, multi-lag training, clogit), emu2.py (tables per T), fit2.py (LL / top-1 / policy tables; logs
fit4.0.log, fit3.0.log, fit2.0.log - the T=2 policy table failed on duplicate row ids, LL table is complete),
lgb2.py / lgb3.py (LightGBM with / without the leaking features), diag.py (hint diagnostics), val2.py (module
end-to-end on the emulation and the real round-2 input), orig/bestresp_orig.py (copy of current mode 4).
