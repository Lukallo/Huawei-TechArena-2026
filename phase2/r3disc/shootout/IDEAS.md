# Warm-rule shootout, including #147 (analyst: shootout)

Scope: rows whose user has at least one past click that is valid at the row time ("warm"), clicked slates only. Every policy
is scored on ONE harness (harness.py -> score.py) against plain mode 2 (most-clicked valid past item, tie -> most recent click).
- **LB** = exact: pick == clicked item; an off-slate pick counts as a loss. Gains are in pp of warm clicked rows
  (warm rows were 86.3 % of clicked rows in round 2, so x0.86 gives total-score points).
- **paired** = the same gain with every row where either pick is off the slate set to 0, so it is exact on the rows it keeps.
- **SE** = user-clustered. **h0/h1** = md5(user) % 2 halves.
- **differ %** = rows where the policy's pick differs from mode 2. **alt on %** = the share of those rows where the policy's pick was on the realised slate.

Test beds:
- **b1:** realised round 2. History = round-2 input feedback.
- **b2_T:** round-3 emulation. History = feedback + round-2 events before day T; test = round-2 rows from day T on.
- **b3_T:** round-2 emulation one round earlier. History = pre-round + round-1 events before day T; test = round-1 rows from day T on. b3_T0 is realised round 1.

Warm row counts match the comp and gaps analysts' (29,269 on b1; 24,546 / 18,304 / 12,074 / 5,955 on b2).

## Main table (final_table.out)

| policy | b1 | b2_T1 | b2_T2 | b2_T3 | b2_T4 | b3_T0 | b3_T1 | b3_T2 | b3_T3 | b3_T4 |
|---|---|---|---|---|---|---|---|---|---|---|
| mode 2 level, % warm (n) | 47.04 (29269) | 58.40 (24546) | 64.11 (18304) | 66.66 (12074) | 67.66 (5955) | 34.96 (27509) | 47.18 (24455) | 49.30 (18241) | 51.68 (12121) | 53.69 (6065) |
| **B(0.1,0.1)** LB ± SE [h0/h1] | **+4.81±0.43** [+5.2/+4.4] | **+2.22±0.40** [+2.1/+2.3] | **+0.90±0.33** [+1.1/+0.7] | **+0.64±0.33** [+0.3/+0.9] | **+1.13±0.39** [+1.0/+1.2] | +0.03±0.06 | -6.30±0.33 [-6.2/-6.4] | -3.56±0.26 | -3.51±0.27 | -4.19±0.34 |
| B(0.1,0.1) paired; differ / alt on % | +4.85±0.43; 22.6/99 | +2.97±0.38; 15.8/88 | +1.69±0.31; 11.7/85 | +1.41±0.31; 9.5/83 | +2.05±0.36; 8.2/80 | +0.04; 0.6/70 | +0.52±0.09; 19.3/11 | +0.36±0.07; 12.0/9 | +0.43±0.11; 11.8/11 | +0.35±0.13; 12.8/10 |
| Bg(.1,.1) margin 0.5, LB [h0/h1] | +3.61±0.35 [+4.1/+3.1] | +1.88±0.33 [+1.8/+2.0] | +1.11±0.26 [+0.9/+1.3] | +0.75±0.25 [+0.7/+0.8] | +0.96±0.30 [+0.7/+1.2] | 0.00 | -1.04±0.12 | -1.70±0.17 | -1.23±0.15 | -1.76±0.22 |
| Bg margin 0.5, paired; differ / alt on % | +3.62±0.35; 13.9/100 | +2.18±0.33; 9.7/91 | +1.42±0.26; 7.0/89 | +1.07±0.25; 5.6/86 | +1.38±0.29; 4.9/83 | 0 | +0.08±0.03; 2.9/8 | +0.17±0.04; 5.3/7 | +0.24±0.06; 5.0/9 | +0.26±0.07; 5.4/7 |
| A(1,14) LB [h0/h1] | +4.79±0.44 [+5.2/+4.4] | +2.45±0.44 [+2.3/+2.6] | +0.83±0.39 [+0.9/+0.8] | +0.02±0.42 [-0.7/+0.8] | +0.89±0.50 [+0.3/+1.4] | +0.03±0.06 | -6.33±0.33 | -3.89±0.28 | -4.97±0.32 | -5.11±0.39 |
| A(1,14) paired; differ / alt on % | +4.81±0.44; 22.9/99 | +3.41±0.42; 20.4/88 | +1.81±0.38; 16.6/87 | +1.14±0.39; 14.7/85 | +1.96±0.46; 12.8/83 | +0.04; 0.6/70 | +0.52±0.10; 19.7/13 | +0.38±0.11; 13.2/15 | +0.26±0.16; 15.8/14 | +0.45±0.17; 16.1/12 |
| Ag(1,14) margin 0.02, LB [h0/h1] | +4.65±0.40 [+4.9/+4.4] | +2.40±0.38 [+2.1/+2.7] | +0.92±0.32 [+1.0/+0.8] | +0.58±0.33 [-0.2/+1.4] | +1.04±0.42 [+0.5/+1.6] | 0.00 | -2.44±0.19 | -2.42±0.22 | -1.96±0.20 | -2.89±0.29 |
| Ag margin 0.02, paired; differ / alt on % | +4.66±0.40; 19.0/99 | +2.85±0.38; 14.5/92 | +1.52±0.31; 11.4/89 | +1.20±0.32; 9.7/86 | +1.85±0.38; 8.6/83 | 0 | +0.21±0.05; 6.6/9 | +0.27±0.06; 8.0/9 | +0.24±0.07; 7.0/9 | +0.38±0.09; 8.7/8 |
| C: n + head-to-head vs mode, LB [h0/h1] | +2.11±0.28 [+2.3/+1.9] | +2.11±0.34 [+1.8/+2.4] | +0.72±0.29 [+0.7/+0.8] | +0.71±0.31 [+0.1/+1.3] | +1.14±0.37 [+0.6/+1.7] | +0.01 | -0.80±0.13 | -1.73±0.21 | -2.29±0.25 | -1.81±0.29 |
| C paired; differ / alt on % | +2.13±0.27; 9.2/99 | +2.38±0.33; 11.5/95 | +1.03±0.28; 8.9/92 | +1.12±0.30; 8.0/92 | +1.48±0.37; 7.2/92 | +0.01 | -0.03±0.06; 2.1/31 | +0.11±0.10; 5.7/30 | +0.00±0.15; 7.5/27 | +0.35±0.18; 7.2/24 |
| **D: #147 consensus tie-break (f_pool > 0.7)**, LB [h0/h1] | **-1.83±0.23** [-1.8/-1.8] | -2.07±0.28 [-1.6/-2.6] | -1.23±0.25 [-1.3/-1.1] | -0.30±0.20 | +0.05±0.20 | 0.00 | +0.82±0.21 [+0.8/+0.8] | +1.25±0.24 | +0.98±0.24 | +0.86±0.24 |
| D paired; differ / alt on % | -0.24±0.13; 6.6/**43** | -1.49±0.25; 8.0/82 | -1.13±0.25; 5.4/93 | -0.27±0.19; 3.1/99 | +0.00±0.20; 2.4/99 | 0 | -0.02±0.17; 6.2/96 | +0.04±0.19; 7.8/97 | +0.12±0.21; 7.0/98 | -0.07±0.18; 5.8/98 |
| E: tie_decay 0.95 per event, LB [h0/h1] | -0.15±0.12 [-0.2/-0.2] | +0.12±0.15 | -0.16±0.16 | -0.17±0.15 | +0.25±0.18 | 0.00 | +0.26±0.17 | +0.68±0.19 | +0.54±0.21 | +0.21±0.19 |

Policy definitions (pol.py). c = clicks, s = shows (all feedback events that displayed the item, including no-click rows), miss = s - c, since = shows after the last click.
- **A(a,b):** argmax (c+a)/(s+b); tie -> more clicks -> most recent.
- **B(wm,ws):** base = c - wm·miss; score = base/(1+ws·since) if base > 0, else base; tie -> most recent.
- **C:** c + (times the item was clicked with the mode displayed - times the mode was clicked with the item displayed). The mode itself scores c. Tie -> most recent.
- **D (#147):** order by (c, f_pool > 0.7, tie_decay, last click). f_pool is computed as in bestresp: pooled shows (ts >= round-1 start) excluding our own offer / the user's pooled events. Our offers come from r1sf and r2ad.
- **E:** order by (c, Σ 0.95^(events since each click), last click).
- **Guard g:** pick the A or B argmax only if score(alt) - score(mode 2 pick) > margin; otherwise keep mode 2.

## Constant selection (b2 half 0 only; average LB gain over T = 1..4; 37 policies)
The grids: A over (a,b) in {(0.5,10), (1,6), (1,10), (1,14), (1,20), (1,30), (2,14), (2,20), (2,30), (3,30)}; B over wm in {0.05,0.1,0.2} × ws in {0,0.1,0.2}; guard margins A {0.01..0.15}, B {0.25..3}; D thresholds {0.5,0.7,0.9}.

Results on b2 half 0, then confirmed on b2 half 1 and the b3 average (tab.py output):
- **B(0.1,0.1) is the best of 37 on b2 h0: +1.14.** On h1 it scores +1.30, and it is positive on every T in both halves (T3 h0 +0.3 is the lowest).
- The next three on h0 are within noise: B(0.05,0.1) +1.13 (h1 +1.12), Bg margin 0.25 +1.11 (h1 +1.24), Bg margin 0.5 +1.04 (h1 +1.32).
- A(1,14) scores +0.71 on h0 and +1.39 on h1. Its best guard, margin 0.02, scores +0.84 / +1.63. A(1,20) +0.89 / +1.37. C +0.81 / +1.54.
- A guard does not help B on b2 (+1.14 -> +1.11 -> +1.04 as the margin rises). It helps A a little.
- Losers on b2:
  - A(1,6): -3.1 / -1.9.
  - D at every threshold: -0.27 to -1.21. A higher threshold gives a smaller loss, because the rule fires less.
  - E: +0.11 / -0.09, i.e. no effect.

## Findings
1. **B(0.1,0.1) (the gaps analyst's "rule D") is the most robust warm rule.** In LB terms it is positive on b1 and on every b2 split and half. It is positive in paired terms in all ten beds.
   - It equals A(1,14) on b1 (+4.81 vs +4.79).
   - It beats A(1,14) at b2 T3/T4 (+0.64 / +1.13 vs +0.02 / +0.89), where A goes negative in h0.
   - When it differs from the mode and both picks are on the slate, its pick wins 41-55 % vs the mode's 19-30 % (b1, b2). In b3 the pick wins 47-56 % vs 20-23 %.
2. **The transfer check (b3) has the right sign in paired terms but a large negative LB, for every rule that moves away from the mode.** B: -3.5 to -6.3; A: -3.9 to -6.3; C: -0.8 to -2.3.
   - The cause is slate presence, not preference. In round 1, the A/B pick was on the realised slate on only 9-15 % of the rows where it differs: round-1 rivals only had pre-round history, and almost every pre-round count was 1. On b1 that share is 99 %.
   - Off-slate calibration (breakeven.py): in b3 the rule breaks even if an off-slate pick, once added to the slate, wins at 0.6-0.8 × its on-slate win rate.
   - Round 3 resembles b1, not b3: the field will have the same history as we do. The comp analyst found at least one rival already playing this family at 99.3 % on-slate in round 2.
   - So b3's LB is the pessimistic case of "nobody else offers our pick". The guard is the hedge against it.
3. **#147 (rival-consensus tie-break) fails its own decision checks on round 2. Keep `tie_consensus` = 0** (this confirms Adarsh's 18:58 OFF decision).
   - On b1 rows where it fires (6.6 % of warm rows), the consensus item was on the slate only **42.5 %** of the time. The tie_decay pick was on it 100 % (#147's skip threshold: > 85 %).
   - Head-to-head with both on the slate: consensus 23.9 % vs mode 32.3 % (-8.4; #147's drop line is -10).
   - Gain: LB **-1.83 ± 0.23** (both halves -1.8); b2 -2.07 / -1.23 / -0.30 / +0.05.
   - The f_pool > 0.7 items are the round-1 blockbusters that every round-1 slate carried; rivals stopped offering them to warm users in round 2.
   - On b3 it reproduces the claimed gain (LB +0.8 to +1.25, close to the +0.44 claimed on round-1 emulation), but paired is about 0 (-0.07..+0.12). The whole gain is slate presence in a regime that no longer exists.
4. **tie_decay 0.95 (E) is neutral:** -0.15 ± 0.12 on b1, -0.17..+0.25 on b2. No reason to change it either way.
5. **The rule matters less once round-2 events are in the history.** The mode 2 level rises from 47 % (b1) to 58-68 % (b2), and B's LB gain falls from +4.8 to +0.6..+2.2 pp of warm rows. Realistic round-3 expectation: **about +0.8 to +1.5 pp of warm rows**, i.e. about +0.7 to +1.3 total points, more if the field again offers our pick.

## RECOMMENDATION
Ship **B(0.1,0.1)** for warm rows, no guard and no consensus tie-break:

    score = (c - 0.1*(s - c)) / (1 + 0.1*since)   if c - 0.1*(s - c) > 0   else   c - 0.1*(s - c)
    pick argmax over valid past-clicked items, tie -> most recent click

Hedge if the team wants insurance against "no rival offers our alternative" (the b3 world): use the same rule with a guard. Switch from mode 2 only if score(alt) - score(mode) > 0.5.
- Cost: -1.2 pp on b1 and the same on b2 (h0 +1.04 vs +1.14).
- Benefit: the b3 worst case improves from -3.5..-6.3 to -1.0..-1.8 LB.
- I do not recommend the hedge, because round 3 is b1-like. But it is the one to pick if in doubt, not A or C.

Python (rule.py; self-checked: 0 mismatches vs the harness on b1, b2_T2 and b3_T2):

```python
def warm_pick(stats, w_miss=0.1, w_since=0.1):
    """stats: {item: (clicks, shows, last_click_event_index, exposures_since_last_click)} for the user's past-clicked
    items VALID at the row time. shows counts every feedback event of the user that displayed the item, incl. no-click
    events. Returns the item to offer (None if empty). Tie -> most recent click."""
    best, bkey = None, None
    for it, (c, s, last, since) in stats.items():
        if c <= 0: continue
        base = c - w_miss * (s - c)
        score = base / (1.0 + w_since * since) if base > 0 else base
        key = (round(score, 10), last)
        if bkey is None or key > bkey: best, bkey = it, key
    return best
```

## Caveats
- The b2 splits overlap (T=1 contains T=2..4), as do the b3 splits. Halves are the only independent confirmation inside a bed.
- B(0.1,0.1) and A(1,14) were first proposed by the gaps and comp analysts after seeing all of b1. My selection used only b2 h0, but the candidate list was not blind.
- b3 off-slate rows are unknown outcomes. The break-even numbers assume the on-slate win rate is representative of off-slate rows, which is unverified.
- D was tested on top of mode 2 + tie_decay, not on top of the rival switch. #147 says the switch runs on top unchanged, so the rows that change are the same.

## Files (this folder)
- load.py -> ev.pkl: all 249,998 events from the round-2 labels, plus catalogues and our r1/r2 offers.
- harness.py -> rows.pkl: per-bed warm-row candidate stats.
- pol.py: policies.
- score.py -> scores.pkl.
- tab.py: full grid, halves.
- paired.py: paired and on-slate figures.
- breakeven.py / breakeven.out: off-slate calibration.
- final_table.py / final_table.out.
- rule.py: the recommended function and its self-check.
