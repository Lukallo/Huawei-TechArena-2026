# Zoro r5 PREREG (Q2: does the best missdecay miss penalty depend on miss age?) — written before any run

Baseline ("shipped"): #151 + warm_early_h 36 = missdecay m 0.1 d 0.1, rows in the first 36 h of the (pseudo-)round use m 0.2 d 0.1.
Re-implementation of `_r3_rules` missdecay (C:/ta/r3early/venue/solution/solution.py): score = (c - m*miss)/(1 + d*since) if num>0 else num,
tie -> most recent click; miss = displays - clicks of the item before the row time. Sanity: baseline must equal Robin's p_e36 on warm rows.
Warm rows only change; every other row keeps p_e36. warm_early_h 36 stays ON in every variant: early rows keep m 0.2 uniform; the variant
changes the m of the non-early rows only. Best variant is also reported with early off (all rows use the variant).

## Frames (history -> rows)
- A real round-2 start: history = round-2 input feedback (pre-round + round 1), rows = all 75,000 round-2 rows (Robin replay_r2.pkl, q weights),
  official + realised, user halves. Early = first 36 h after min x_pred time.
- B pseudo-rounds (Strange): history + round-2 labels before day 2 (rows days 2-4) and before day 3 (rows days 3-5). Early = 36 h after the cut.
- C stale control: history cut at day 0, rows days 3-5 (no early rows).
## Eras
"recent" = events of the most recent round in the history (A, C: round 1 = [1736380800, 1736812800); B: round 2 before the cut);
"older" = everything before it. This is the round-3 analogue (recent = round 2, older = round 1 + pre-round).

## Variants (10, plus baseline)
- uniform m: 0.05, 0.075, 0.15  (0.1 = baseline)
- era-split (older m / recent m): 0.05/0.1, 0.1/0.2, 0.1/0.05, 0.2/0.1
- age decay of a miss weight w = 0.5^(age_days / H), age = row time - event time: H 3 with m 0.1, H 7 with m 0.1, H 3 with m 0.2
## Metric
Paired official dScore vs baseline (mean q over the frame's rows x100), user-bootstrap SE (300), halves (Robin's md5 half) with per-half SE,
realised d, rows changed.
## Bar (Q2)
CHANGE only if: d_off > 2.5 SE in frame A on BOTH halves (each half's d > 2.5 x its SE), and no sign flip (no negative point estimate) in
either frame-B pseudo-round. 10 variants tried: a nominal 2.5 SE winner among 10 is expected by chance ~6 % of the time; noted, not corrected.
Otherwise KEEP 0.1 and give the round-3 risk band (frame range of the best alternative, in points per round).
The first confirm run is the result; no re-tuning after it.
