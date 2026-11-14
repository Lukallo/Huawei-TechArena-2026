# Switching rule and coverage - wave 2 (14 Nov)

Folder: C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/switch/
Same harness and tables as the bestresp agent (te_T*.pkl, alpha 1, candidates "all"); warm clicked rows 6,065 (T=4),
12,121 (T=3), 18,241 (T=2). SEs = user bootstrap (300). EST = on-slate picks exact, off-slate picks c x p with
c = 0.92 for past clicks, 0.80 never-shown, 0.60 shown-never-clicked (sensitivity column: c_past = 0.80).

## Verdict (plain)
**Nothing here beats current mode 4 robustly. Keep alpha 1, delta 0.10, warm rows only.**
The delta curve is flat between 0.05 and 0.125; no segment delta or per-candidate calibration moves the estimate
outside its SE; an "exposures since last click" feature adds nothing when history is frozen at the round start;
rotating items across a warm user's rows is not supported by the data.
The `bestresp.py` in this folder is the current module plus one switch (`BAN_SHOWN = True`: never switch to an item
the user was shown but never clicked). It is harmless but worth ~nothing in the module: end-to-end (validate.py,
own_prev passed) LB 48.00 vs 47.96 at T=4 and 46.96 vs 46.96 at T=3, head-to-head identical (+20.7 SE 4.7, n=294;
+20.5 SE 3.9, n=634). In the wider-candidate harness it is +0.06 EST (SE 0.02-0.04) and +0.10..+0.15 LB at T=4/3/2.
Swapping it in or not is a coin flip; there is no reason to rebuild for it.

## (a) Delta curve (vs mode 2 = shipped) - ev.py / cmp.py, full grid in curve.pkl
| delta | switched % T4/T3/T2 | dLB T4/T3/T2 | dEST (SE) T4 / T3 / T2 | dEST half0,half1 at T4 ; T3 | dEST if c_past=0.80 | h2h n, d (SE) at T4 |
|---|---|---|---|---|---|---|
| 0    | 33.9/33.8/32.9 | -9.8/-9.0/-8.9 | 2.33 (.46) / 2.61 (.39) / 2.30 (.35) | 1.95,2.72 ; 3.67,1.55 | 0.79/1.14/0.87 | 513 +8.2 (3.8) |
| 0.05 | 27.1/26.3/25.0 | -7.9/-6.7/-6.7 | 2.66 (.41) / 2.87 (.35) / 2.47 (.31) | 2.63,2.70 ; 3.43,2.30 | 1.32/1.65/1.29 | 370 +17.3 (4.6) |
| 0.075| 23.9/23.2/21.8 | -6.8/-6.0/-6.0 | 2.76 (.38) / 2.77 (.32) / 2.26 (.28) | 2.83,2.70 ; 3.31,2.23 | 1.55/1.66/1.21 | 323 +18.9 (4.4) |
| **0.10** | 21.3/20.3/18.8 | -5.8/-4.8/-5.2 | **2.76 (.37) / 2.86 (.30) / 2.02 (.25)** | 2.68,2.84 ; 3.28,2.43 | 1.66/1.88/1.10 | 290 +20.7 (4.8) |
| 0.125| 18.8/17.3/15.9 | -4.9/-4.3/-4.3 | 2.75 (.34) / 2.51 (.28) / 1.99 (.23) | 2.60,2.90 ; 2.60,2.41 | 1.77/1.63/1.19 | 263 +20.9 (4.9) |
| 0.15 | 15.9/14.4/13.4 | -4.3/-3.7/-3.5 | 2.43 (.31) / 2.19 (.26) / 1.88 (.23) | 2.26,2.60 ; 2.42,1.95 | 1.57/1.43/1.19 | 214 +20.6 (5.3) |
| 0.20 | 11.2/9.8/8.9   | -2.8/-2.2/-2.2 | 2.09 (.26) / 1.95 (.22) / 1.55 (.17) | 2.15,2.04 ; 2.24,1.65 | 1.46/1.41/1.07 | 150 +30.0 (5.5) |
| 0.30 | 4.7/3.9/3.3    | -0.9/-0.9/-0.9 | 1.21 (.18) / 0.83 (.14) / 0.64 (.11) | 1.03,1.39 ; 0.97,0.70 | 0.93/0.61/0.44 | 73 +34.3 (8.8) |

Bounded-LB reading: each point of LB given up buys about 0.5 EST down to delta 0.10; below 0.10 more LB loss buys
nothing. For half the LB exposure and ~75 % of the estimate use delta = 0.20 (dLB -2.8, dEST +2.1).
Segment deltas tried, all within +-0.15 of the 0.10 row at every T: stricter delta when the shipped item has >= 5
clicks (0.15 / 0.2 / 0.3 / never switch), delta 0 or 0.05 for never-shown targets, targets restricted to past clicks
rivals rarely offer + never-shown items.

## (b) Per-candidate calibration (cal.py, pair.py, seg.py) - won / predicted p, T=4 / T=3 / T=2
| candidate type (rows with exact outcome) | c | note |
|---|---|---|
| shipped pick when on slate | 1.05 / 1.03 / 0.98 | slightly under-predicted |
| past click ADDED by our lane A, rivals never offered (n 4.6k / 9.3k / 13.9k) | 0.93 / 0.93 / 0.88 | flat over p-bins |
| same, model argmax | 0.91 / 0.92 / 0.86 | but ~99 % of these are argmax == shipped pick |
| same, argmax that DIFFERS from the shipped pick (the real switch case) | n=0 / 0.82 (n=20) / 0.41 (n=39, 8 users) | essentially unmeasured |
| switch target = past click rivals offer on <= 50 % of slates, on the slate anyway (n 137 / 299 / 508) | 1.03 / 0.97 / 0.82 | best available proxy for an added switch target |
| switch target = past click rivals offer on > 50 % of slates (always exact; n 339 / 751 / 1207) | 0.71 / 0.82 / 0.77 | winner's curse: exact h2h -7.7 / +0.9 / +1.4 against a predicted +13 |
| never-shown item on the slate (someone else added it): all / when it is the argmax | 0.93, 0.79, 0.82 / 1.25, 1.48, 1.05 (n 41, 19, 8) | under-predicted when chosen; tiny n |
| shown-never-clicked, rival frequency <= .5, p in .25-.5 | 0.73 / 0.64 / 0.53 (n 107 / 151 / 133) | over-predicted |

What follows:
1. All of mode 4's exact head-to-head gain comes from two target types: past clicks rivals rarely offer
   (h2h +39 / +32 / +16, n 138 / 305 / 541) and never-shown hit items (+36 / +68 / +25, n 39 / 19 / 8).
   Switches to items rivals already offer are worth about zero (exact), so they neither help nor hurt.
2. Deciding on calibrated scores (shipped 1.07, past-rare 0.95, past-frequent 0.78, never 0.9, shown 0.6) gives
   dEST 2.93 / 2.70 / 2.13 at delta 0.03 and 2.83 / 2.54 / 1.89 at 0.05 - not different from current.
3. The caveat on mode 4 stands and is a little sharper: the factor c ~0.9 for an added switch target is measured on
   proxies (rival-added targets; lane-A-added items that were also the shipped pick), not on the case itself.
   At c = 0.80 the estimate is +1.1 .. +1.9 instead of +2.0 .. +2.9.

## (c) Coverage: cold rows - do not use warm_only=False
The emulation has only 18 / 60 / 142 clicked cold rows at T=4/3/2 (round-1 users all had history by then), so the
model's cold picks cannot be scored here. On the real round-2 input (cold_r2.py) warm_only=False returns:
brand-new users (10,020 rows) -> itm_ec1704e0 on days 0-3 while it is valid, then itm_80aaf0d0;
users with feedback but no valid click (3,370 rows) -> itm_80aaf0d0 56 %, itm_ec1704e0 42 %.
Those are the two hit items the nohist agent measured, but the model offers the SAME item on up to 12 consecutive
rows of a user, and a never-clicked item's win share falls 14.5 -> 9.6 -> 8.2 -> 6.4 -> 4.8 % with each exposure
(table in (d)). For cold rows the nohist agent's row-rank rule (consensus item on rows 1-3, then the two hits in turn)
is the better-founded option; that is the one place where rotating by row is supported.

## (d) One item or rotate? Keep one item for warm users (expo.py, byk.py, addk.py, recent.py)
Real-time curves on round-1 pooled slates (win share = share of clicked slates that the item won):
- Never clicked, by prior exposures 0 / 1 / 2 / 3 / 4-5 / 6-8 / 9-12 / 13-20:
  CTR 5.8 / 4.2 / 3.6 / 2.7 / 1.9 / 1.5 / 1.2 / 0.9 %; win share 14.5 / 9.6 / 8.2 / 6.4 / 4.8 / 3.9 / 3.0 / 2.5 %.
- Previously clicked, by exposures SINCE ITS LAST CLICK 0 / 1 / 2 / 3 / 4-5 / 6-8 / 9-12 / 13+:
  CTR 27.9 / 19.4 / 14.4 / 12.4 / 9.6 / 6.8 / 4.8 / 4.0 %; win share 46.6 / 37.2 / 30.1 / 27.2 / 22.0 / 16.1 / 11.1 / 9.0 %.
  By TOTAL prior exposures it is flat (win share 34 -> 30 %): the counter that matters resets on every click.
- Click count x exposures since last click (win share, 0 -> 9+): 1 click 33 -> 9 %; 2 clicks 42 -> 17 %;
  3 clicks 52 -> 24 %; 5+ clicks 74 -> 42 %.
- Hours since the item's last click < 0.5 / 0.5-2 / 2-6 / 6-12 / 12-24 / 24-48 / 48-96 / 96+:
  win share 59 / 57 / 53 / 45 / 42 / 33 / 21 / 13 %.
- The user's last-clicked item: 52 % win share right after the click and still 40-48 % after 6+ unclicked exposures,
  but the slate click rate falls from 59 % to 16 %. Slate click rate by hours since the user's last click:
  ~48 % up to 24 h, 40 % at 1-2 d, 28 % at 2-4 d, 17 % beyond (so late rows of dormant users count less in the score).

These effects are large, but they depend on in-round outcomes that predict() never sees. With history FROZEN at the
round start (the real round-2 situation), nothing is left to exploit:
- The shipped pick does not decay over the round. On-slate win rate by the user's clicked-row index 1..7+:
  50 / 52 / 52 / 56 / 54 / 56 / 59 % (T=2), 52 / 56 / 55 / 59 / 61 / 60 / 69 % (T=3); by day 53 / 52 / 54 % (T=2).
  Model calibration for it is flat (0.91-1.00).
- Items we add repeatedly (lane A's offers that rivals never made) keep the same calibration on our 1st .. 6th+ offer:
  0.87 / 0.87 / 0.90 / 0.87 / 0.91 / 0.87 (T=2), 0.91 / 0.93 / 0.96 / 0.93 / 0.91 / 1.00 (T=3). No fatigue discount.
- Most-clicked beats most-recent in every "hours since the user's last click" bucket, including the freshest with
  usable n (both on slate, 2-6 h: 41 vs 15 % T=4, 39 vs 18 % T=3, 41 vs 11 % T=2; under 2 h n <= 6).
- Adding ln(1+exposures since last click), a just-clicked flag and their interaction with ln(1+clicks) to the choice
  model: weight -0.16 / -0.19, but held-out log-loss unchanged (-0.9613 vs -0.9599 T=4; -1.0066 vs -1.0062 T=3) and
  dEST 2.55 / 2.75 vs 2.76 / 2.86. No gain (emu.py with the modified core.py; tables in v2/, original in core_orig.py).
- The model's switch target weakens a little late in the window at T=2 (c 0.82 on day 0, 0.74-0.77 after; h2h
  +10.9 -> +3.3 / +3.6) but not at T=3 (+11.4 / +10.4). Not enough for a "switch only on early rows" rule.
Why: the user's own clicks keep resetting the favourite's counter, so averaged over the unseen in-round paths its
value stays level. Not tested and not testable here: what our own repeated offer of a NEW item does to later rows
(lane A never rotated), which is the cold-user case in (c).

## Files
bestresp.py (drop-in, = current + BAN_SHOWN), bestresp_orig.py (current, untouched copy), prep.py -> base/d_T*.pkl,
pair.py -> base/pair_T*.pkl, cal.py, seg.py, ev.py (policy evaluator + curve), cmp.py, final.py (paired vs current),
expo.py (exposure curves, expo.pkl), byk.py, addk.py, recent.py, cold_r2.py, validate.py (end-to-end, new vs current).
