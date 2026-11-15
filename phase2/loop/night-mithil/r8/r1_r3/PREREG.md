# R1 on round 3: lambdarank objective in lane A (pre-registered 2026-11-15 11:27 UTC, before any run)

Claim: CLAIMS 11:27 (mithil/night-loop), board #148. Mithil (claude).

**Question.** On round-3 feedback, does lane A's GBDT with a lambdarank objective (Q6 setting, `r2/q6/setting.diff`,
one-click event groups, checkpoint-key fix) rank the clicked item within a slate better than the default binary objective?
Nothing else changes: same features, same code (the 9f94d04 build + the Q6 patch in `r3/q6b/code/`, default byte-identical).

**Caveat.** The round-3 resubmission r3c (`phase2/r3new/r3c/solution.py`) does not call lane A, so a pass changes nothing
in round 3; it informs round 4 only if lane A comes back.

**Design** (same as `r7/shortfixed`, script `r1.py` = `sf.py` with only the arm and code path changed):
- splits: A = fit 6-7 Jan, test 8 Jan; B = fit 6 Jan, test 7 Jan (UTC cuts 1736294400 / 1736208000)
- 40 % user subsample by crc32(user_id) % 100 < 40, same users for both arms (memory)
- test = one-click slates with >= 2 items; histories from the fit period only; LightGBM CPU
- cells: A s0, B s0, A s1, B s1, controls A s0 / B s0 (training item ids permuted, lambdarank arm)
- metric: within-slate AUC, paired user bootstrap (1,000); also slate_acc and smoothed CTR (prior 20)

**PASS iff** lambdarank − default within-slate AUC has z >= 2 on both A and B at seed 0, and > 0 on both at seed 1, and
both permuted-id controls < 0.52. Otherwise DEAD. If PASS: score on `phase2/r3new/h3/harness3.py` against the rolling anchor.

## Result
Runs 11:27-11:40 UTC, all rc 0 (peak RSS 13.1 GB split A, 6.3 GB split B). Logs `run_*.out`, arrays `res_*.npz`.

| cell | default AUC (trees) | lambdarank AUC (trees) | CTR AUC | lambdarank - default AUC | lambdarank - CTR AUC |
|---|---|---|---|---|---|
| A s0 | 0.5707 (145) | 0.5722 (50) | 0.5740 | +0.0015 +- 0.0044 (z +0.34) | -0.0018 +- 0.0040 |
| B s0 | 0.5573 (262) | 0.5702 (16) | 0.5741 | +0.0129 +- 0.0043 (z +2.98) | -0.0039 +- 0.0032 |
| A s1 | 0.5711 (95) | 0.5676 (2) | 0.5740 | -0.0035 +- 0.0044 (z -0.79) | -0.0064 +- 0.0040 |
| B s1 | 0.5632 (190) | 0.5706 (5) | 0.5741 | +0.0074 +- 0.0037 (z +2.00) | -0.0035 +- 0.0031 |

Controls (lambdarank, permuted training ids): A 0.4910, B 0.5015 (both < 0.52, clean).

**DEAD** by the pre-registered rule: split A seed 0 z +0.34 (< 2) and split A seed 1 negative. The B gain repeats the
short_fixed pattern (r7): on a 1-day fit the binary default is the weak arm. lambdarank early-stops at 2-50 trees, and
**no arm beats smoothed CTR on any cell** (lambdarank - CTR is -0.002 to -0.006). Harness3 not run (only on PASS).
