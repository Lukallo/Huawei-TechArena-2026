# #91 on round 3: results (PREREG.md pushed at 10:26 UTC before the run; raw output RESULT_r3.txt)

**Verdict: FAIL.** Rank-weighting doesn't improve item CTR on round 3. The selectivity fact itself replicates in
the click rate. Nothing for W3 or W2 to switch on from #91.

## 1. Selectivity by impression count (descriptive)
Every one of the 20,000 users has exactly **100 slates** (ranks 0–99) over 6–8 Jan, so all x_pred users enter the
round at **rank 100+**.

| rank | P(click per slate) | cross-fit item-CTR within-slate accuracy (chance 0.333) |
|---|---|---|
| 0 | 0.574 | 0.406 ± 0.005 |
| 1 | 0.512 | 0.402 ± 0.005 |
| 2–3 | 0.395 | 0.418 ± 0.004 |
| 4–9 | 0.183 | 0.464 ± 0.003 |
| 10–19 | 0.060 | **0.516 ± 0.005** |
| 20–49 | 0.027 | 0.444 ± 0.004 |
| 50–99 | 0.021 | 0.416 ± 0.003 |

- The click rate collapses with rank, as in rounds 1–2, and more steeply: 57 % → 2 %.
- **Unlike rounds 1–2, selectivity is not monotonic.** Clicks are already item-driven at rank 0 (0.406, vs 0.365 in
  round 1). Accuracy peaks at ranks 10–19 and falls again by ranks 50–99. Down-weighting early clicks has much less
  to correct here.

## 2. Estimator test (fit days 0–1, test day-2 clicked 3-item slates: 13,616 slates, 8,839 users)
Paired accuracy differences in points, with user-bootstrap SE.

| comparison | half 0 (select) | half 1 (confirm) | all |
|---|---|---|---|
| Rw6 − R | +0.36 ± 0.35 | −0.20 ± 0.35 | +0.09 ± 0.25 |
| **Rw20 − R (selected)** | +0.65 ± 0.42 | **+0.23 ± 0.43 (z 0.5)** | +0.44 ± 0.30 |
| Rw50 − R | −0.09 ± 0.51 | −0.03 ± 0.51 | −0.06 ± 0.36 |
| control Rw20_perm − R | +0.16 ± 0.20 | −0.14 ± 0.18 | +0.02 ± 0.13 (clean) |
| Rd (#89 decayed) − R | +0.67 ± 0.31 | −0.06 ± 0.28 | +0.32 ± 0.21 |
| Rsq (#105 sqrt index) − R | +0.59 ± 0.38 | −0.02 ± 0.38 | +0.29 ± 0.27 |
| Rw20 − Rd | −0.03 ± 0.35 | +0.29 ± 0.37 | +0.12 ± 0.26 |
| Rw20 − Rsq | +0.06 ± 0.26 | +0.24 ± 0.25 | +0.15 ± 0.19 |

- No weighting clears 2.5 SE on the confirm half.
- **Log-loss gets worse with rank weights:** R 1.085, Rd 1.084, Rsq 1.106, Rw20 1.117. The weights cut the effective
  counts, so the softmax over CTR is less calibrated. If item CTR feeds a model (lane A, W2), the plain or decayed
  counts are the better-calibrated input.
- **Cold-like users** (0 clicks on days 0–1) are only 104 test slates: almost everyone clicks early (57 % at
  rank 0). W3's real cold segment, the x_pred users absent from the feedback, can't be measured on this split.

## What this means for round 3 / 4
- No #91 switch. Item CTR choices (plain / decayed / rank-weighted / sqrt-index) are within noise on day 2. If one
  has to be picked, decayed (#89) has the best log-loss and no worse accuracy.
- Expect x_pred rows to sit in the most selective regime (rank 100+, about 2 % click per slate). The score is
  conditional on a click, so this changes no pick. It matters only for anyone reasoning about absolute click
  counts.
