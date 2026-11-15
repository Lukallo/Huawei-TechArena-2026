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
(filled after the runs)
