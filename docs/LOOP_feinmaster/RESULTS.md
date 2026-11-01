# loop-feinmaster results

Banners (newest first): BOARD lines, `CANDIDATE CSV` lines, `CANDIDATE BOMB` lines. Then one section per tested idea,
newest last: id, script, standalone AUC, Spearman vs blend / rglgb, held-out delta + folds, cohort breakdown, peak RAM,
leak argument, verdict.

> **START (1 Nov 22:40):** base = r6_rg pool, board 0.830878, val full-val 0.81747 (fixed weights). Gap to 15th +0.0006.

## F4 (1 Nov ~23:00, fm-discoverer round 1, `diag/fm_d1_between.py`, `diag/fm_d1_hasclick.py`): pool-level between-event recombination. DEAD by diagnostic
- Within/between scale of the r6_rg blend: g 0.9 → 0.81711, **1.0 → 0.81747**, 1.1 → 0.81736. The blend is at the optimum.
- Event-level P(any) estimators (sum p of the MNL nets: has-click AUC 0.67488; rglgb 0.66622; log-sum-exp blend 0.67308;
  family disagreement) as cross-fit probit(rank) residuals: all −0.00000; fine-grid best +0.00002.
- Explicit two-component greedy (separate event and within weights): −0.00401.
- Pair accounting: same-event pairs 0.002% of all pos/neg pairs; pos vs no-click-event negs 39.6% (AUC 0.812); pos vs
  other click-event negs 60.4% (0.821). Oracles: has-click +0.0746, within +0.1341.
- Leak: pool scores and val labels only; cross-fit by event. Reading: only better row utilities can move has-click.

## F2 (1 Nov 23:15, fm-executor, `fm_f2_stake.py` + `fm_cohorts.py`, log `logs_feinmaster/fm_f2_stake.log`): cohort stake table. DONE (diagnostic)
Blend global 0.81747, within-event 0.80516. Cohort counts match the R5 Q0 table (2,860 / 552 / 5,894 / 3,973 events).
Global deltas when only that cohort is improved (all rows scored, labels from val; nothing fitted):

| cohort | events (%) | pair share | coh AUC | within | (b) within oracle | (c1) no-click ev to bottom | (d1) within -> 0.805 | (d2) coh AUC -> 0.817 | eval ev% (ratio) | d1 eval-wt |
|---|---|---|---|---|---|---|---|---|---|---|
| new user | 2,860 (5.97) | 11.65% | 0.7494 | 0.7309 | +0.00834 | +0.00490 | **+0.00233** | +0.00301 | 2.74 (0.46) | +0.00107 |
| empty | 552 (1.15) | 1.97% | 0.5778 | 0.5592 | +0.00053 | +0.00110 | **+0.00039** | +0.00048 | 1.26 (1.09) | +0.00042 |
| h 1-4 | 5,894 (12.30) | 22.69% | 0.7487 | 0.7377 | +0.01850 | +0.01012 | **+0.00560** | +0.00640 | 12.21 (0.99) | +0.00556 |
| delay >= 48 h | 3,973 (8.29) | 15.88% | 0.7919 | 0.7773 | +0.01135 | +0.00658 | **+0.00166** | +0.00189 | 16.82 (2.03) | +0.00337 |
| cold (new or empty) | 3,087 (6.44) | 12.36% | 0.7456 | 0.7257 | +0.00852 | +0.00533 | +0.00236 | +0.00323 | 3.45 (0.53) | +0.00126 |

(c2) (cohort click events also to the top) is negative everywhere (their negatives jump above everything): -0.01034 new user.
(d1) = probit(blend) + a(y - 0.1) inside the cohort's click events, a set so the cohort's within AUC reaches 0.80516
(within-only, event means fixed); (d2) = probit(blend) + a·y on cohort rows until the cohort row AUC is 0.81747.
Eval differs from val: new users are 2.74% of eval events (vs 5.97%), delay >= 48 h is 16.82% (eval delays run to
168 h, val to 72 h), so delay-cohort work is worth about 2x on eval and new-user work about 0.5x.
- **Decision rule:** every cohort's ceiling is >= +0.00010 (none closed). F3 condition (empty/new-user ceiling >= +0.00020):
  new user d1 +0.00233, empty alone +0.00039 -> **F3 runs**. These are ceilings (closing the whole cohort gap to the
  population level); a specialist realistically gets a small fraction.
- Peak RAM 0.39 GB (getrusage wrapper `fm_peak.py`; `/usr/bin/time` is not installed in this container), 10 s.
- Leak: val labels used only to evaluate oracles; cohort variables are label-free (impressions < cutoff, own history length, event time).
