# Issue #90 results: re-offer the user's own past click (rank-controlled)

14 Nov 2026, Adarsh's Claude executor. Plan and bars: `PREREG.md` (written before any 8 Jan outcome was computed).
Data: round-1 feedback (6–8 Jan, 3-item slates), round-1 x_pred (75,000 rows, 9–13 Jan).

## Verdict: DEAD (the held-out test A2 fails every bar). Phase B not implemented.
The rank-controlled multiplier is about as large as the raw one (rank was not the confound), but it is measured on
only 38 re-click impressions, its bootstrap SE is huge, and on 8 Jan it does not change slate accuracy at all (n = 30
slates with a past click). The simulation (A5) is weakly positive at M − 1 SE only because the threshold policy then
hardly ever switches. The real test is round-1 pooled feedback at 1–5 day gaps (see the last section).

## A1. Rank-controlled multiplier (fit on 6–7 Jan clicked slates)
n = 19,904 clicked slates, 59,600 impressions, 4,849 users; **only 38 re-click impressions** and 132 skip impressions.
Conditional logit, u = (b + c_bin)·log CTR + d·rc + e·sk; CTR leave-one-out, smoothed (prior 20). SEs: user bootstrap
(200 reps); in brackets the robust bootstrap SE (IQR/1.349) and the model-based SE.

| model | d (re-click) | M = exp(d) | M 1-SE range (bootstrap) | e (skip) | S = exp(e) |
|---|---|---|---|---|---|
| with rank × log CTR | 1.312 ± 0.849 (0.328; 0.357) | **3.71** | 1.59 – 8.68 | −0.567 ± 0.204 (0.171; 0.215) | **0.57** |
| without rank terms | 1.331 ± 0.956 (0.331; 0.353) | 3.78 | 1.45 – 9.85 | −0.568 ± 0.198 | 0.57 |

- Rank barely moves M (3.78 → 3.71): the #91 confound is not what makes M ≈ 3. Rank does change the CTR slope a lot:
  b + c = 0.246 (rank 0–1), 0.666 (2–4), 0.993 (5–9), 1.403 (10+), each ± 0.04–0.08.
- On the CTR scale at rank 10+ (where warm x_pred users are), the multiplier is exp(d / 1.403) = **2.55** (1.39 at
  d − 1 SE).
- The bootstrap SE (0.85) is more than twice the model SE (0.36): with 38 events, some resamples nearly separate.
- Deviation from PREREG: 6–7 Jan has no event at user rank 20+, so the 10–19 and 20+ bins were merged into 10+
  (the first run, `a1.out`, shows the 20+ coefficient unidentified).

## A2. Held-out 8 Jan clicked slates, model frozen from A1
| subset | n slates (users) | slate_acc base | with M, S | gain ± SE (user bootstrap, 2000) |
|---|---|---|---|---|
| all clicked slates | 4,982 (2,997) | 0.511 | 0.511 | −0.0005 ± 0.0010 |
| **repeat slates (rc or sk)** | **126 (124)** | 0.567 | 0.548 | **−0.020 ± 0.041** |
| with a past click | 30 (30) | 0.633 | 0.633 | +0.000 ± 0.118 |
| past skip only | 96 (95) | 0.547 | 0.521 | −0.026 ± 0.038 |
| control (user ids shuffled), repeat | 132 (131) | 0.462 | 0.432 | −0.030 ± 0.036 |
| control, all | 4,982 | 0.511 | 0.510 | −0.0008 ± 0.0009 |

Bars: +0.15 on repeat slates **FAIL**; ≥ 2 SE **FAIL**; overall ≥ 0 **FAIL** (−0.0005, within noise); control
vanishes PASS. n is very small: 30 slates with a past click, so the SE is ±0.12 and this test cannot tell 0 from
+0.15 with confidence. The raw effect does replicate (the past-clicked item is chosen 0.633 vs 0.333 chance), but the
rank-aware CTR score already picks it in 14 of 30 slates; in the 15 slates where the multiplier changes the pick, the new pick
is right in 6 and the old pick was right in 6. The skip multiplier slightly hurts on 8 Jan.

## A3. M by hours since the user last saw the item (all 3 days, rank-controlled, descriptive)
| gap | re-click imps | d ± SE (bootstrap, 100) | M (1-SE range) |
|---|---|---|---|
| 0–6 h | 16 | 1.55 ± 1.12 | 4.7 (1.5 – 14.4) |
| 6–24 h | 24 | 1.27 ± 0.51 | 3.5 (2.1 – 5.9) |
| 24–48 h | 21 | 0.99 ± 0.37 | 2.7 (1.9 – 3.9) |
| 48 h + | 7 | 0.85 ± 1.67 | 2.3 (0.4 – 12.4) |

The point estimates fall with the gap; nothing past 72 h exists in the data. x_pred gaps are 1–5 days, so the honest
extrapolation is M ≈ 2–2.5 on the utility scale (≈ 1.8–2.0 on the CTR scale at rank 10+), at or below the break-even
of about 2 found in the issue's simulation.

## A4. Lane A (venue-v2) today
Model built with `venue/solution/build_zip.sh` on all round-1 feedback, run through `solution.predict` on the full
round-1 x_pred (32 s, 75,000 rows, all model-scored).
- Offers that are an own past click: **9.07 %** of all rows (6,805); 11.2 % of warm rows; 11.3 % of rows that have a
  valid past click. Own past skips: 0.72 % (541). So lane A mostly does not re-offer (< 30 % bar in the issue).
- x_pred rows with ≥ 1 own past click valid at the row's time: **80.1 %** (60,084; 4.90 such items on average),
  matching the probe.

## A5. Pooled-slate simulation (h1_sim2 setup: 8,000 x_pred rows, 14 rivals, MNL listener)
Listener w = CTR^s · exp(d·rc + e·sk). Policy: re-offer the best valid past click when d + s·log CTR(past) > s·log
CTR(top). Gain over the top-CTR valid item, ± simulation SE (user bootstrap):

| scenario | rows switched | clones | popular | random | spread50 | half re-click |
|---|---|---|---|---|---|---|
| point, d = 1.31, s = 1.40 | 0.71 | +0.017 | +0.054 | +0.091 | +0.048 | +0.099 |
| **d − 1 SE (boot) = 0.46, s = 1.40** | 0.12 | −0.009 | +0.001 | +0.003 | +0.002 | +0.006 |
| d − 1 SE (model) = 0.96, s = 1.40 | 0.54 | −0.018 | +0.019 | +0.039 | +0.019 | +0.047 |
| point, CTR scale (s = 1, M = 2.55) | 0.71 | −0.007 | +0.032 | +0.052 | +0.029 | +0.067 |
| d − 1 SE, CTR scale (s = 1, M = 1.39) | 0.12 | −0.009 | +0.000 | +0.002 | +0.001 | +0.004 |

All SEs ≤ 0.0014. At M − 1 SE the gain is > 0 under 4 of 5 rival assumptions, but only +0.001 to +0.006: the threshold
policy protects itself by switching just 12 % of rows. Against lane A's actual offers the policy gains +0.02 to
+0.11, but that comparison mostly measures "top-CTR item vs lane A" under a listener built from CTR, so it is not
evidence for this issue (lane A vs CTR is marsellus's claim). The simulation's SEs do not include the uncertainty in M,
in the gap, or in the rival mix.

## What should happen for round 2
Don't ship the multiplier (venue-v2 stays as it is). When the round-1 pooled feedback lands, re-measure the chosen
rate of own past clicks at 1–5 day gaps with this script's rank-controlled model (`a123_rank_controlled.py`). Revisit
only if d ≥ 1.0 at those gaps on at least ~50 re-click impressions.

## Files (all new, in `phase2/reoffer/`; no existing file changed)
- `PREREG.md`: the plan and bars, written before the test.
- `a123_rank_controlled.py` → `a123.out`, `a1_fit.json`, `a123_results.json` (A1–A3); `a1.out` is the first run, with
  the empty 20+ bin.
- `a4_laneA_share.py` → `a4.out` (A4). The offers file (`offers.csv`, 75k rows) and the built model are in the
  session scratchpad, not committed.
- `a5_sim.py` → `a5.out`, `a5_results.json` (A5).
- Run: `python phase2/reoffer/a123_rank_controlled.py`; `python phase2/reoffer/a4_laneA_share.py OFFERS_CSV`;
  `python phase2/reoffer/a5_sim.py OFFERS_CSV --rows 8000`. Each needs under 1 GB and under 4 minutes on one core.
