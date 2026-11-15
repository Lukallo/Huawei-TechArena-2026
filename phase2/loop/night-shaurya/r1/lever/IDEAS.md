# Lever finder r1: which favourite among several on-slate favourites (choice-modelling angles)

Split: round-2 labels, **days 1-3 only (SELECT)**, via the validated scorer `r0/analyst/score_warm.py` (`sw.compare`
on select rows; days 4-5 never computed). 18,521 warm rows; missdecay LB 50.79 (reproduced, self-diff 0).
Segments: `all`; `cand>=3` = user has >= 3 distinct valid past-click items at row time (pre-row computable,
15,745 rows, missdecay 49.46); `slate>=3(diag)` = >= 3 of them on the realised slate (uses the label slate, diagnostic
only, 7,676 rows, missdecay 30.64). SE = user bootstrap 1,000. h2h = rows where both picks are on the slate and differ.
Scripts: `probe.py` (H1, H2, H3, control) -> `probe_out.txt`; `probe2.py` (H3b grid) -> `probe2_out.txt`;
`probe3.py` (H3b controls, m sweep) -> `probe3_out.txt`.

Control: random multiplier U(0.9, 1.1) on missdecay: dLB -2.29 ± 0.38, h2h -2.2 ± 3.0 (changing 16 % of picks
costs ~2 points through the off-slate tax alone).

## Ranked

### 1. Miss weight: a no-click/outside-item miss is evidence AGAINST a favourite (from H3, inverted). Probe bar PASS, but it is a missdecay parameter (m), not a new feature.
- **Started as H3 (Luce / Bradley-Terry choice among familiar options):** count a miss only when ANOTHER favourite
  won (the score conditions on a click, so no-click events looked irrelevant). That was badly wrong: dLB -2.5 to
  -3.8 (all), h2h -13 to -22 ± 2. Dropping no-click misses destroys the signal.
- **Inverted (H3b):** split misses into L = "another favourite won" (weight lam) and O = "no click or an outside
  item" (weight out). lam=0.1/out=0.2: **+0.50 ± 0.25** (all), +0.48 ± 0.29 (cand>=3), h2h +12.5 ± 3.8; out=0.25:
  +0.72 ± 0.27 / +0.76 ± 0.31, h2h +13.3 ± 3.2. out = 0.1-0.15 is negative (-0.2 to -0.6).
- **Control that explains it:** plain missdecay with a heavier miss weight m does as well or better, with no split:
  | rule | all dLB ± SE | cand>=3 dLB ± SE | slate>=3 (diag) | on-slate (vs 99.72) | h2h ± SE (n) |
  |---|---|---|---|---|---|
  | missdecay m=0.15 | **+0.74 ± 0.23 (3.3 SE)** | +0.79 ± 0.26 | +0.72 ± 0.38 | 99.25 | +19.2 ± 4.3 (887) |
  | missdecay m=0.20 | **+0.90 ± 0.31 (2.9 SE)** | +0.90 ± 0.34 | +0.94 ± 0.49 | 98.75 | +13.2 ± 2.9 (1,818) |
  | H3b lam=0.1 out=0.25 | +0.72 ± 0.27 | +0.76 ± 0.31 | +0.99 ± 0.43 | 99.04 | +13.3 ± 3.2 (1,433) |
  So the split adds nothing over m; the lever is "m = 0.1 under-weights misses on round 2". Positive in LB AND in
  the h2h (not an off-slate artefact), and the gain does come in the target segment.
- **Caveats:** m was tuned on the emulation (which ranks warm rules backwards); this is a select-split parameter
  sweep (3 m values here, 9 H3b variants). Confirm on days 4-5 by an executor with m pre-registered (suggest
  m = 0.15 as primary, 0.2 secondary), plus a d sweep at fixed m. Check DEAD lists of other loops for an m sweep on
  round 2 before running (Luka's "delta curve 0.05-0.125 flat" was on the emulation, a different metric).
- **Code:** `_r3_rules` missdecay `m` (currently 0.1) -> SETTINGS param; no new rule needed.

### 2. Inertia vs variety-seeking per user (first-order "stay" propensity from own click sequence; Givon 1984, McAlister & Pessemier 1982). FAIL
- p_stay = P(click_k == click_{k-1}) shrunk to the population 0.266 (k=5). Inertial (p_stay >= hi): re-pick the
  last clicked item; variety seeker (p_stay <= lo) and missdecay's top is the last click: take the 2nd best.
- Inertia gate only (hi 0.4-0.6): -0.11 ± 0.05 to -0.75 ± 0.18; h2h negative. Variety gate (lo 0.15 / 0.25):
  -2.12 ± 0.36 / -5.63 ± 0.53 (all), -2.48 / -6.49 (cand>=3); h2h +3.3 ± 3.0 / +2.1 ± 2.3 (within noise of the
  random control's h2h). Switching away from the last pick is roughly a random move.

### 3. Loyalty concentration (normalised entropy of the user's click distribution). FAIL
- Concentrated users (Hn < 1-thr): raw-count top; spread users (Hn > thr): rotate, either the largest
  long-run-share minus last-5-share deficit, or the best missdecay item not among the last 5 clicks.
- thr 0.7-0.9: -7.3 ± 0.6 to -21.3 ± 0.8 (all), -8.6 to -24.8 (cand>=3); on-slate falls to 62-83 %. h2h +2 to +6
  ± 2 (best +6.0 ± 2.1 on slate>=3, thr 0.8 notrecent) but at 50-75 % changed picks; rotation sends the pick
  off-slate. Not usable for LB.

Not probed (time): discovery order (primacy is already dead: "tie -> oldest first click" -3.5); attraction /
compromise effects need item attributes the history doesn't give for a slate we can't see.

## Count
Variants tried: 6 (H1) + 6 (H2) + 9 (H3) + 9 (H3b incl. 2 m values and 1 since-variant) + 1 control = 31. With
~31 variants, discount the best select gain by ~25 % (about +0.55-0.65 expected for m = 0.15-0.2).

## Leak note
Every feature (c, s, since, the L / O miss split, click sequence, entropy, stay rate) is computed from
`r2in/feedback_long` only, frozen before round 2 starts, so it is available at x_pred time. The realised slate is
used only for scoring and the diagnostic `slate>=3` segment, never in a rule. Days 4-5 were not computed.
