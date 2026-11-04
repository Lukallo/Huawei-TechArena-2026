# Fable round 5 (BOMB discoverer): running list (4 Nov, started 17:37 UTC, hand-in 20:30 UTC)

Mission: what do the top teams (+0.0019) do that we don't? Gate: rider `probit(rank(base)) + w z(col)`, w by grid on
3 training folds, 4 event folds x 2 seeds (same code as `r8_gate.py`), day 4 over P5 (`box2_PROBE_P5_va`) and day 6 over
`box5_d6_base_va` (rows `box5_d6_rows`). Scratch: `scratchpad/f5/` (`prep.py`, `g.py`, `a*.py`).

## Tests

| # | Hypothesis | Test | Number | Verdict |
|---|---|---|---|---|
| 1 | Logger inversion: the (taste-aware) logging policy's past slates estimate taste for users without clicks | cos(candidate, centroid of the user's pre-cutoff impressions, sphfit k24_lw) and cos(candidate, LOO centroid of own slate), standalone AUC by segment | hist-len 0: 0.470 / 0.460 (d4), 0.459 / 0.476 (d6); heavy users 0.593 / 0.485 | DEAD: past slates are anti-evidence (skips), never a positive taste prior |
| 2 | Taste drift in calendar time (base weaker for long delays even with a full 20-click history) | within-event AUC of P5 for h_len = 20 by delay and by hours since last click | d4 delay 0-6 h 0.841, 6-24 h 0.835, 24-48 h 0.832; last click 0-12 h 0.839 vs 48-120 h 0.834; d6 0.851 vs 0.839 | small slope, consistent with user type (frequent users are sharper, FE #28); not pursued |
| 3 | Eval users are heavier (21+ events: val 7 %, d6 20 %, eval 17 %); does a full-click taste centroid (warm-up + all train clicks, sphfit k24_lw) beat the 20-click history window for heavy users, and is that left in the base? | within AUC on h_len = 20 rows; rider of the event-demeaned difference (cos_all - cos_last20), scaled by log1p(clicks beyond 20) | within: d4 0.8182 -> 0.8225, d6 0.8272 -> 0.8337 (full clicks better, as expected). Rider: **d4 -0.000002 (0/8, w 0)**; d6 over box5_d6_base +0.000047 (6/8), over lev2_d6base +0.000025 (6/8), over lev2_d6base_v3 +0.000013 (6/8) | DEAD: P5 already holds full-click taste (sph_full, svd_full_cos, ft_full); the d6 gain shrinks as the d6 base gets better |
| 4 | Repeat consumption miscalibrated (12 % of clicks; CTR 0.30) | isotonic(P5) vs y on repeat rows by count, lag in history, hours since that click | calibrated within +-0.01 in every bin, and bins disagree in sign between d4 and d6; repeat-row AUC 0.692 / 0.717 | DEAD |
| 5 | Item CTR is inflated by the taste-aware logger, so cold users need a "non-targeted" CTR | shrunk item CTR from impressions to users with h_len <= 3, x cold flag | d4 +0.000002 (4/8), -0.000004 (5/8); only 3 % of impressions are to cold users (median 2 per item) | DEAD: too little data to debias |
| 6 | Event-level outside option has short-term state (bursts / fatigue): P(any) depends on the user's events or clicks in the last 1-72 h | event residual (y_any - sum isotonic P5) by bin | all bins within +-0.01 (SE ~0.01) and signs flip between d4 and d6 (clicks in last 24 h, 4-8: d4 +0.009, d6 -0.020) | DEAD: noise |
| 7 | Top teams' code is public again (the round-1 move) | `gh` search (repos and code) for TechArena 2026 / dataset column names; Russ-YANG `hw_comp` branches | no new repo; `hw_comp` last push 30 Oct (already rebuilt); other hits unrelated (service-zone, career-sim) | nothing to rebuild |
| 8 | **Is C1 (crowd rider, round 4) robust to a better d6 base?** It was gated on `box5_d6_base` only | `fable4_crowd.py d6` rebuilt on each base, rider gate | over `lev2_d6base` +0.000041 (6/8); **over `lev2_d6base_v3` (the P5 mimic, AUC 0.83948) +0.000014 (5/8: +3.5 +5.4 +4.9 -10.2 / -1.2 -0.8 +6.6 +3.2), w -0.015** | WARNING: C1's day-6 support mostly disappears on the best d6 base; its +0.0001 is a day-4 number. Ship at a small w (-0.015) or not at all |
| 9 | Has-click shrinkage: the base over-reacts to recent events (FE #34), so the user's residual at the day-4 val event predicts the next event with w < 0 | `fable5_carry.py`: r_u = clicks - sum iso(P5) at the user's day-4 val event; rider on d6 | first run gave +0.00056..+0.00117 (8/8, w > 0): **a self-leak** (11.3 % of d6 rows are the same event as the user's d4 val event). With those zeroed: over v3 **+0.000031 (8/8: +3.8 +1.3 +5.2 +1.9 / +4.0 +4.8 +1.1 +2.4), w -0.015**; scaled by 1/(1+events/10) +0.000027 (7/8); over v3 + H33 (0.015 cap, 0.010 MNL mass) +0.000018 (7/8); over v3 + H33 + C1 +0.000019 (7/8) | small but two-period-clean (reproduces FE #34). Half of it overlaps H33. Eval column built (val events are all before the eval cutoff, so no overlap there) |
| 10 | Does C2 (test 9) decay with time or with events in between? (eval is 3+ days after the source event) | fixed-w AUC change on d6 v3 by gap from the d4 event and by the user's events in between; damped forms | w -0.015: gap <36 h +3.0e-5, 36-60 h +3.9e-5, >=60 h +2.0e-5; 0 events between +1.4e-5, 1-3 +4.5e-5, 4+ +3.7e-5; c/(1+n_between) +0.000004 (5/8), c x (n<=3) +0.000015 (6/8) | no decay: a stable user-level bias, not "the latest event". Keep the undamped column; transfer to eval's longer gap is plausible |
| 11 | Same carry-over on the item side (recent-item CTR features over-react) | per-item summed P5 residual over val rows (own row removed), shrunk k 20 / 100, rider on d6 v3 | +0.000007 (6/8) / +0.000006 (6/8) | DEAD |

Note for anyone using val-event outcomes on the d6 leg: 11 % of d6 rows are the user's day-4 val event itself
(first event after day 4 falls after day 6). Any per-user column built from val labels must zero those rows.

## HANDOFF: C2, has-click carry-over rider (small, two-period-clean). No +0.002 mechanism found

**What it is:** the user's event-level P5 residual at their day-4 val event, used with a negative weight. Users who
clicked more than P5 expected at that event are over-predicted later: the base's user has-click estimate over-reacts
to recent outcomes (under-shrinks). Same finding as FRESH_EYES #34, now built for eval.
- **Column:** `r_u = clicks - sum_i iso(P5)_i` over the user's day-4 val event (iso = isotonic of probit-rank P5 on
  y_va); 0 for users without a val event; on d6, 0 for rows that are themselves the val event.
- **Script:** `fable5_carry.py` (repo root, md5 05aeb6b3; numpy/sklearn, under 1 min, under 2 GB).
  `python fable5_carry.py {d6|eval} OUT.npy`. It does not depend on the blend (it uses P5_va only).
- **Files:**
  - d6, `box5_d6_rows` order: `data/fable5_carry_d6.npy` (67631409), sd 0.432, 88.6 % nonzero.
  - eval, pool `ev_rowid` order: `data/fable5_carry_ev_poolorder.npy` (e59839ee), sd 0.434, 88.7 % nonzero.
  - **No val file:** the column comes from the val labels, so there is no day-4 gate. The d6 leg is the gate.
- **Use:** `s = probit(rank(base)) + w z(col)`, **w = -0.010** (d6 fold w -0.015 alone, -0.010 on top of H33).
- **Gate (d6, 4 event folds x 2 seeds, w by grid on training folds):**

| d6 base | mean | folds (e-5) |
|---|---|---|
| lev2_d6base_v3 | +0.000031 | 8/8: +3.8 +1.3 +5.2 +1.9 / +4.0 +4.8 +1.1 +2.4 |
| v3 + H33 (0.015 cap + 0.010 MNL mass) | +0.000018 | 7/8: +2.7 -0.0 +3.4 +0.6 / +2.4 +3.5 +0.2 +1.6 |
| v3 + H33 + C1 (w -0.02) | +0.000019 | 7/8 |

- **Leak notes:** eval events are after 27 Jan and every val event is before it, so no eval row holds its own label.
  The d6 overlap (11.3 %) is zeroed in the script. The first, unzeroed run gave a fake +0.0006..+0.0012.
- **Transfer risk:** the gap from the source event to the target is 2+ days on d6 and 3+ days on eval, so the effect
  should be similar or slightly weaker on eval. Below the +150e-6 bar on its own; it is a cheap stacking extra.

**C1 warning (test 8):** the round-4 crowd rider gives only +0.000014 (5/8) on day 6 over `lev2_d6base_v3`, against
+0.000037 (8/8) over `box5_d6_base`. Its day-6 support depends on the weaker base. If it ships, use w about -0.015.

## Summary (10 lines)
1. Eleven tests (generator, segments, eval population, public code, carry-over). None gives a step near +0.002.
2. Logger inversion is dead: past slates are anti-evidence for no-click users (AUC 0.46-0.47), never a taste prior.
3. Eval-heaviness lever (full-click vs 20-click taste): 0 on day 4, d6 gain shrinks to +0.000013 on the best d6 base; P5 has it.
4. Repeat calibration, cold-user item CTR, burst / fatigue outside option: all calibrated or noise.
5. No new public TechArena code (only the already rebuilt hw_comp, last push 30 Oct).
6. C1 crowd rider check: on the P5-mimic d6 base (v3) it falls to +0.000014 5/8. Ship small or not at all.
7. Built C2 has-click carry-over (FE #34 for eval): d6 v3 +0.000031 8/8, +0.000018 7/8 on top of H33, no decay with gap; w -0.010.
8. Caught a d6 self-leak: 11 % of d6 rows are the user's day-4 val event; per-user val-label columns must zero them.
9. Files: `fable5_carry.py`, `data/fable5_carry_d6.npy`, `data/fable5_carry_ev_poolorder.npy`.
10. View: the residual gap is not one missing mechanism; P5 is calibrated in every segment we can see on two periods.
