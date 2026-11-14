# Capped appeal blend (#100): not a bet for round 2 (draft note to the team, 14 Nov 2026)

**Short answer: keep alpha 0 for round 2. The capped blend fails the bar we set in #100, at every cap.** The +0.020
from the earlier check came from one split. Most of it came from two items, and the error bar ignored item noise.

## What we ran (pre-registered in cap/PREREG.md before the run)
- Three splits, each fitted only on data before its cut: 6 -> 7 Jan, 6-7 -> 8 Jan, 6 -> 8 Jan.
- Settings: alpha 0; alpha 1 with decayed CTR, uncapped and with caps of 5/10/15/20/30%; plain CTR and alpha 0.5 as
  checks.
- Metric: the realised test-day CTR of the offered items, compared with alpha 0 on the same rows. The SE comes from a
  two-way bootstrap that resamples both users and items.

## What we found
- **No setting beats alpha 0 on all three splits.** The issue's 10% cap gives -0.022 on 6 -> 7, +0.019 on 6-7 -> 8 and
  +0.020 on 6 -> 8. Pooled, that is +0.006 +- 0.014 (z 0.4).
- Our fixed rule picks the 30% cap (best average). It gives +0.020 +- 0.025 pooled (P(dV>0) 0.76; worst plausible
  -0.031), but it is -0.023 on 6 -> 8. That cap was chosen on the same data, so even that number is flattering.
- **Item noise is the main error.** On 6 -> 8 the two-way SE is about 1.8x the user-only SE (0.030 vs 0.016).
- **Two items drive the 10% result.** On 6 -> 8, two items given 10% of rows each add +0.035. Removing the top one
  leaves +0.013; removing the top two leaves +0.008.
- The best cap changes from split to split (loose caps win on 6 -> 7, tight caps on 6 -> 8). That is noise, not a
  setting we can tune.
- The one split fitted on two days (6-7 -> 8) is positive at every cap. The round-2 fit will have more data, so the
  prior may become useful later. One split is not enough to bet on.

## What would change this
The round-1 label check (`phase2/appeal/decide_r2.py`, labels at ~15:30) is new, independent evidence. Only a clear,
positive result there should reopen this. If it does, re-run `cap/eval_cap.py` with the 9 Jan labels as a 4th split
before writing any solution.py change.

Files: cap/PREREG.md, cap/eval_cap.py, cap/RESULT.txt, cap/RESULTS.md.
