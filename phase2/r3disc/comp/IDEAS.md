# DECODE THE COMPETITION - round-3 ideas (analyst: comp)

All numbers: round-2 labels, clicked slates only, exact when the pick is on the realised slate; LB = off-slate pick counted
as a loss; SE = user bootstrap. "State" = round-2 input feedback (pre-round + round 1) unless stated.
User types (rows / clicked rows): warm = has a valid past click (61,610 / 29,269); new = no feedback at all (10,020 / 3,899);
cold = known, no valid past click (3,370 / 764).

## Headline: two rules, both exact on round-2 slates, +8.4 pp over what we submitted

| policy (round 2, all 33,932 clicked rows)                   | score (LB)      | vs ours      | half 0 / half 1 |
|--------------------------------------------------------------|-----------------|--------------|-----------------|
| ours (model_r2ad)                                            | 42.40           |              |                 |
| plain mode 2                                                 | 43.02           | +0.62 ± 0.18 | +0.65 / +0.60   |
| R1: warm rows -> argmax (c+1)/(s+14)                         | 47.15           | +4.75 ± 0.40 | +5.07 / +4.43   |
| R2: new rows -> most-clicked item of last round, valid now   | 46.68 (with m2) | +4.29 ± 0.39 | +4.74 / +3.84   |
| R1 + R2                                                      | 50.81           | +8.42 ± 0.50 | +9.16 / +7.67   |
| variants: (c+1)/(s+10) + R2 51.26 ; (c+2)/(s+20) + R2 51.23  |                 | +8.9 ± 0.55  |                 |

On-slate share of the picks: R1 99.84 %, (1,10) 98.8 %, R2 100 % -> these are essentially exact, not lower bounds.
By user type: warm 46.32 (ours) / 47.04 (m2) / 51.83 (R1); new 16.82 (ours) / 48.70 (R2); cold 22.64 (unchanged).
By day the gain is stable (R1+R2 minus ours: +6.4, +8.0, +9.2, +9.6, +9.6). Script: final.py.

### R1. Rank the user's valid past clicks by clicks per impression, not by click count
c = user's clicks on the item, s = number of the user's feedback events in which the item was displayed (cumulative).
Pick argmax (c+1)/(s+14) over valid past clicks (tie: more clicks, then more recent). Equivalent family: c - 0.1..0.15 s.
- Why: in round 1 the most-clicked item was offered on ~every row by several teams, so its count is inflated by exposure.
  Among users with exactly 2 valid past clicks (we offered P1, n = 7,061 rows): when the 2nd item has the HIGHER raw c/s
  (50 % of rows) it is on the slate 75 % of the time and wins 45.1 % vs P1 27.4 %; when lower it wins 13 % vs 55 % (a6.py).
- This is the answer to "which other past clicks win": the ones with a better click-per-show rate - typically clicked 1 of
  1-2 shows, vs a P1 clicked 1-3 times out of ~15 round-1 shows. P1 with <= 2 round-1 clicks loses to an on-slate
  pre-round-only click by 7-12 pp (a3.py). Recency, "clicked in the last event", or 2nd-most-clicked as such are NOT the
  signal (most-recent rule: LB -4.9 pp).
- Exact evidence (warm clicked rows; rules.py / rules2.py / emu3.py): (1,14) differs from mode 2 on 23 % of rows, 99.3 % of
  those on slate, pick wins 41.8 % vs mode 2 20.6 % on the same rows; LB +4.79 ± 0.46 (half 0 +5.15, half 1 +4.42).
  Plateau: (1,10) +5.31, (2,20) +5.27, c-0.15s +5.29, (1,20) +4.71, (1,6) +3.56; raw c/s is bad (-12: off-slate + noise).
- At least one rival already plays exactly this family: on ALL warm rows where (c+1)/(s+14..30) or c-0.1s differs from P1
  (11-12.5k rows), the pick is on the slate 99.3 % of the time (random non-P1 past click: 27.8 %) (rival.py). Very likely
  this is what the top teams did (+4.8 pp on 86 % of clicked rows is about the +3.6 gap to "What?!").
- Round-3 emulation (history = r2 input + r2 events before day T, test = clicked rows after T; emu3.py / emu4.py). Rivals'
  slates did not have the in-round data, so LB is pessimistic; "paired" = rows where both picks are on the slate (exact):

  | T  | mode 2 LB | (1,14) LB gain | paired gain (pp of warm rows) | rows that differ, both on slate: pick vs m2 |
  |----|-----------|----------------|-------------------------------|----------------------------------------------|
  | d2 | 64.11     | +0.83 ± 0.37   | +1.81 ± 0.37                  | 45.3 vs 32.8 (n 2,653)                       |
  | d3 | 66.66     | +0.02 ± 0.42   | +1.14 ± 0.39                  | 45.3 vs 36.1 (n 1,507)                       |
  | d4 | 67.66     | +0.89 ± 0.50   | +1.96 ± 0.45                  | 50.7 vs 32.2 (n 631)                         |

  (2,20) is the same within noise; (1,10) has the same paired gain but more off-slate picks; (1,20) is slightly safer.
  So expect a smaller edge in round 3 (+1 to +2 pp on warm rows vs mode 2): round-2 clicks were made on small, stable
  slates and already point at the favourite, and mode 2 itself jumps to ~65 % with fresh data. Never worse than m2 in
  paired terms in any split. Per-user MNL (MM) utilities, period-weighted clicks/shows, lost-only or no-click-only
  penalties did not beat the plain rule (emu2.py, emu3.py, emu4.py). Seen in emulation only: doubling the latest round's
  clicks in mode 2 gives +0.6..1.0 paired vs m2; not additive with R1 in my tests, skip.

### R2. Users with no feedback: offer the most-clicked item of the last round that is valid at the row time
- Round 2, ranking computed from round-1 events only (what we had at the time): picks 87e0d5 until it expires (day 1.13),
  then 78e6cd. On slate 100 % -> exact: 48.70 % vs our 16.82 % on 3,899 clicked new-user rows: +31.9 ± 2.3 pp there
  = +3.66 pp of all clicked rows (hits2.py). Ranking by "wins among last round's new users" or "win rate with presence
  >= 30 %" gives the same picks.
- 78e6cd was on 99.7 % of new-user slates (so rivals do this) and took 27 % (day 0) then 48 / 56 / 63 / 71 % (days 1-4)
  of new-user clicks; our rotation items took 17-22 %. Low-exposure round-1 "high CTR" items did not transfer
  (b34042: 64 % win when on in r1 at 5 % presence -> 17 % in r2; 46987b: 45/68 clicks in r1 -> 12 %): trust only items
  with mass exposure. No rotation.
- Round-3 candidates from round-2 labels (new-user clicked slates): 78e6cd 48.1 % (3,674 r2 clicks, most-clicked overall),
  3e94ad 21.7 % (2,313), 46987b 12.2 % (1,764); 87e0d5 and b34042 expired. Rule: first valid item in the round-2 click
  ranking.
- Do NOT apply to cold users (they were shown these items and never clicked; the rule's item was on 0 % of their slates)
  nor to warm users (a never-clicked hit on a warm slate wins 11-13 % vs P1 32-37 %). Cold rows: keep current (22.6 %;
  best single alternative 3e94ad 25.3 %, n = 764: not worth it).

## Q1. Portfolio of rival strategies (pooled slates)
Round 1 (4.74 items/slate): two constant items (87e0d5, 78e6cd; shown 74,982 / 75,000 times) on 99.5 % of ALL slates;
~3 non-personal items per slate (71 distinct, top-10 = 90 %); P1 on 89 % of warm slates, P2 44 %, lower past clicks
0.79/row; ties (counts were mostly 1) broken by global CTR/popularity ("max global ctr among past clicks" is on the slate
78-82 % where it differs from P1); most-recent as such not played.
Round 2 (3.04 items/slate; size 1: 19.5 %, 2: 18.4 %, 3: 22.3 %, 4: 24.7 %, 5+: 15 %):
- Count mode (P1): on 100 % of warm slates incl. the 2,924 rows where we did not offer it -> at least one rival, probably
  many: 23-27 % of warm slates hold ONE item (all ~15 teams on P1).
- Impression-discounted count / smoothed CTR: at least one team (99.3 % match, differs from P1 on 18-20 % of warm rows);
  looser variants ((1,4): 81 %, raw c/s: 62 %) suggest 1-2 more teams with weaker smoothing.
- Weak-history gate to a global hit: 46987b on 38 % of warm slates (69 % when P1 has <= 2 clicks, 98 % when P1 c/s < 0.1,
  ~0 % when P1 >= 6 clicks), 3e94ad 27 %, b34042 17 % -> 2-3 teams fall back to a "best CTR" hit when the user signal
  is weak. These hits win 11-13 % on warm slates: a mistake not to copy.
- Most-recent click: on slate 54 % where it differs from P1 (baseline 28 %) -> at most one or two recency-weighted teams.
- Residual 15 % of warm entries: lower-ranked past clicks (83 %) and shown-never-clicked (16 %): model/CF-type teams.
- New users: exactly 4 items per slate over ~15 teams: most-clicked-last-round (87e0d5 -> 78e6cd), 3e94ad and b34042
  (top round-1 CTR with volume; ours), 46987b (top smoothed CTR, phased in over days 1-3). Offers are deterministic per
  user (a user-item pair is on all or none of the user's slates for ~95 % of pairs; a5.py).
Greedy coverage of warm slate entries by the named rules: 84 % (port.py).
Round-3 forecast: everyone reads the labels -> new-user slates collapse to 78e6cd (plus stragglers); warm slates = count
mode + CTR-rule pick (+ round-2 favourite, mostly the same item), ~2-2.5 items; hit fallbacks for weak-history users
fade. The CTR pick then is also a consensus pick (full credit), and where part of the field stays on count mode it wins
about 45 vs 33.

## Q3. Recommended round-3 rule (inputs: cumulative feedback, catalogue validity, row time)
1. User has >= 1 valid past click: argmax (c+1)/(s+14) [or (c+2)/(s+20)]; tie -> more clicks -> most recent. No rival switch.
2. User has no feedback at all: most-clicked item of round 2 (fallback: of all feedback) valid at the row time. No rotation.
3. Known user without valid past click: unchanged.
Expected vs plain mode 2: on the realised round-2 scale +4.1 (R1) and +3.7 (R2); in the round-3 emulation +1 to +2 pp on
warm rows (paired), plus R2 on however many no-feedback rows round 3 has (13 % of rows in r2, 19 % in r1).
Caveats: (i) R2 needs 78e6cd (or the next in the ranking) to be in the round-3 catalogue; (ii) the 5 % of rows where we
deviated from P1 in round 2 are the only direct evidence that rivals offer P1 (it was on 100 % of them); (iii) the gap
between official 48.53 and realised 42.40 is not explained here; (iv) the emulation LB penalises picks rivals could not
have made; (v) R1 was tuned and confirmed on round 2 (halves) - round 1 -> round 2 transfer of (a,b) could not be tested
because pre-round counts are nearly all 1.

## Scripts (this folder)
prep.py (base.pkl) -> feat.py, a1.py (slate-entry classes, r1 vs r2) -> a2.py (hits by user type/day) -> a3.py (alt vs P1
on the same slate) -> feat2.py (candidate tables) -> a4.py, a5.py, a6.py (which past clicks rivals offer; 2-item users)
-> rules.py, rules2.py (exact rule scoring, halves) -> rival.py (rule -> on-slate match, r1 and r2) -> port.py (coverage,
hit gate) -> hits.py, hits2.py (no-history rule) -> emu.py, emu2.py (MNL), emu3.py, emu4.py (round-3 emulation) ->
final.py (combined tally). m1.py, m2.py: LightGBM ranker on slate entries (knowing the slate: 52.3 vs 43.0; not
implementable, used for discovery only).
