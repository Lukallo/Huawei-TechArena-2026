# RESULTS (executor E): is the off-slate valuation q valid?

Scripts: E/proxy.py, calib.py, e1.py..e5.py (python from BRIEF; run e1 -> e2 -> e3, e4, e5). Outputs: calib_r2.csv, calib_r1.csv.

## 1. Proxy for "on the slate only because we offered it"
- Rejected proxy: item rare in the pooled slates. Unsubmitted r2m4 picks (not offered by us) with 0-2 other slate appearances
  were still on the slate 60-62 % of the time: rivals offer the user's niche past clicks, so global rarity does not mean "ours only".
- Used proxy (per user): our pick X at row r counts as ours-only if X is absent from the slate on EVERY other row of the same user
  where X was valid and we did not offer it (>= 2 such rows). Reason: rivals submit once per round, so their offer to a user varies only with the row time.
- Check against items we did NOT offer (unsubmitted picks that differ from the submitted one):
  - R2 r2m4: P(on slate | absent on the user's other rows) = 0.043 (n 255); P(on | present on them) = 1.000 (n 18,258).
  - R1 venue-v2.1 vs submitted r1sf: 0.019 (n 17,013) vs 1.000 (n 14,826).
  - So about 2-4 % of the rows the proxy keeps are really rival-offered.
- Rows kept by the proxy:
  - R2: 3,138 rows of our picks (1,527 clicked); 1,483 clicked rows have our pick among q's candidates (the user's past clicks).
  - R1: 338 rows, but only 1 clicked row with a past-click candidate (r1sf's ours-only picks were not past clicks). So round 1 checks the proxy but gives no calibration sample.

## 2. Calibration of q on R2 ours-only picks (q trained out-of-fold by user half, test events removed from training)
| sample | n | mean q | mean y | y-q (SE) | slope (SE) | intercept (SE) | intercept with slope fixed at 1 (SE) |
|---|---|---|---|---|---|---|---|
| ours-only picks | 1483 | 0.240 | 0.286 | +0.046 (0.018) | **0.95 (0.11)** | +0.23 (0.17) | +0.29 (0.11) |
| half 0 / half 1 | 802/681 | .242/.238 | .294/.276 | +.052/+.038 | 0.92 (0.13) / 1.01 (0.17) | | +0.34 / +0.23 |
| control: our picks rivals also offered | 1860 | 0.436 | 0.483 | +0.046 (0.022) | 0.74 (0.13) | +0.14 (0.11) | +0.23 (0.11) |
| training domain (all on-slate candidates) | 65417 | 0.386 | 0.384 | -0.002 | 0.86 (0.02) | | -0.01 |
- Quintiles (q -> y): .085->.094, .127->.172, .181->.286, .273->.311, .535->.566.
- Verdict: the slope is within 1 SE of 1, so calibration holds. q under-states P(chosen) for our picks by +0.046 abs (about 2.6 SE).
  The rival-offered control shows the same +0.046, so the cause is that we picked these items, not that rivals left them out.
  The feared bias (rivals not offering an item means it is worse) is 0.000 (about 0.03): no sign of it.
- Limit: the calibration rows sit on days 1-4 (mean hour 79, k 9.3; only 12 day-0 rows). The rule changes only day-0 picks.
  So calibration at day 0 is extrapolated, not tested.

## 3. Pre-registered rule (E/PREREG.md, written before scoring): game clicks x0.5, m0.15, first 24 h vs HYB36
| valuation | diff (SE, z) | half 0 | half 1 | days 0-1 | days 2-4 |
|---|---|---|---|---|---|
| realised (off-slate = 0) | -0.00 (0.09) | -0.04 | +0.04 | -0.01 | 0.00 |
| **q (primary)** | **+0.28 (0.08), z 3.5** | +0.26 (0.11) | +0.31 (0.12) | +0.63 (0.18) | 0.00 |
| q shifted +0.29 logit (sensitivity) | +0.34 (0.08) | +0.32 | +0.36 | +0.75 | 0.00 |
- 1,045 clicked rows change. 70 % of the changed picks are on the slate. 313 are off the slate, with mean q 0.325, worth 0.30 pts in total.
  Those 313 rows carry the whole gain: on rows already on the slate the rule is net 0.
- Decision against the pre-registered bar (>= +0.2 at >= 2 SE, both halves > 0): **met. Candidate for the round-3 labels test at 13:00.**
  Not a lever PASS: it was selected on round 2 (15 variants), and on the realised scale it is 0.00.
- What round 3 can show: the realised replay will again count the off-slate picks as 0. Only the official score, or a real submission that puts the items
  on the slate, shows the gain. Expected size if q holds: about +0.3 realised-equivalent (about +0.2 official). That is small; round-to-round noise is larger.
