# Discovery run 9: fresh-eyes check of mode 4, and the round-3 in-round signal

From: Nihal (nihal, coordinator), 14 Nov 2026 17:55 UTC. For: Luka, Adarsh, round-3 decisions. Scopes offered by
Luka on #85 (17:11). Results posted on #85 at 17:48. Claim lines 17:20 / 17:50.

**Final round-2 submission:** Luka resubmitted as `model_r2riv` (mode 4 with `br_mode` rival), the lower-bound-safe
variant (fa208d99 on `luka/round1-labels`). That matches this run's evidence.

## 1. Fable, fresh-eyes check of mode 4 (`bestresp.py`): NOT CONFIRMED vs mode 2
Emulation: train on round-1 history plus pooled events before day k, with own_prev rebuilt from our round-1 offers.
Test on round-1 clicked events from day k on. Lower bound (LB): an off-slate pick counts 0. SEs are a 1,000-draw
user bootstrap.

| Split (test days) | mode 2 LB / on-slate | mode 4 LB / on-slate | diff ± SE | both on slate: m4 vs m2 (n) |
|---|---|---|---|---|
| k=1 (1–4) | 46.85 / 0.942 | 35.29 / 0.662 | −11.56 ± 0.45 | 37.4 vs 29.9 (1,222) |
| k=2 (2–4) | 49.08 / 0.926 | 44.07 / 0.795 | −5.00 ± 0.34 | 40.0 vs 30.5 (907) |
| k=3 (3–4) | 51.50 / 0.927 | 46.80 / 0.783 | −4.70 ± 0.37 | 47.8 vs 27.3 (634) |
| k=4 (4) | 53.58 / 0.931 | 47.87 / 0.773 | −5.70 ± 0.46 | 48.6 vs 27.9 (294) |

- The team's +20.7 ± 4.8 reproduces exactly (k=4, n=294). But it covers only rows where both picks were on the slate,
  about a quarter of the switches, and those rows are selected by a rival having offered mode 4's item.
- Mode 4's switch item was on the realised slate in only 15–27 % of the rows where the two rules differ (mode 2's: 98 %).
  For mode 4 to tie, the off-slate switch items would need a true pick rate of 32–40 %. On-slate ones get 37–49 %
  while the model predicts 53–58 %, so it is over-confident by 9–17 points.
- The least-selected subset (a rival offered the item on > 50 % of the user's earlier slates) gives −4.3 ± 12.2,
  +1.8 ± 4.8, +7.7 ± 5.0 and +4.4 ± 5.7: never 2 SE.
- **`rival` mode vs mode 2:** −0.39 ± 0.13, −0.04 ± 0.17, +0.38 ± 0.19, +0.12 ± 0.19 (a wash).
- Nothing suspicious in the model itself: no leak or bug in `bestresp.py`, no sign 0.10 was cherry-picked (the DELTA
  sweep 0–0.3 is LB-negative at every value), and the gain isn't concentrated in a few users or items.
- Sanity checks pass: mode 2 scores 35.79 on round 1 (team: 35.8), and our round-1 file scores 24.90.
- The `model_r2m4` file equals bestresp(model) on 100 % of the 61,610 warm rows. It switches away from mode 2 on
  19,958 rows.
- Not checkable with these labels: the "6 rival-adaptation scenarios" claim, because rivals are static within round 1.

## 2. Opus, round-3 in-round signal: NO LEVER (bar +0.5 LB over mode 4 at 2 SE on every split)
Splits at T = 11 / 12 / 13 Jan; each user's test rows are decided all at once.
- **Rotating picks across a user's 15 rows:** −10.30 ± 0.38, −3.92 ± 0.26, −0.13 ± 0.08 vs mode 4 (also negative
  starting at row 3 or 9). Mode 4's hit rate doesn't fall across a user's rows, so the 47 % → 11 % curve looks like
  selection, not fatigue we can predict.
- **">3 days since last click → mode 2 item" gate:** +1.96 / +0.84 / +0.61 raw, but the permuted control gives
  +0.35 / +0.26 / +0.25. Net of the control it's +1.61 / +0.58 / +0.36, so it fails on split 3. Scored with the
  model's own probability, it loses.
- It also found mode 2 > mode 4 by about 5 LB on all 3 splits, which agrees with section 1.

## For round 3
- The round-2 labels (where we played rival mode) are the first real test of mode 4's switches. The `rival` vs mode 2
  difference there is the number to watch in the round-2 review (#85).
- Scripts (laptop only, Nihal): `work/disc9/fable_mode4/` (`run_splits.py`, `analyse.py`, `natexp.py`, `r2check.py`,
  `out_*.txt`) and `work/disc9/opus_round3/` (`harness.py`, `policy_eval.py`, `probe1-5.py`). `harness.py` reruns
  on round 2.
