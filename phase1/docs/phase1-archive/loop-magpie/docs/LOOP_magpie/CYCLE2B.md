# CYCLE 2b (magpie-pretester, 3 Nov 2026): H0 twin check, H1 share-only path, H2 clicker-agreement kappa

Spec: CYCLE2_FABLE.md (H0-H3). Base: calibrated combo6 (control 0.81885); arms within +0.00005 of the bar re-run on combo8 (0.81892)
and combo9 (0.81897, the current base). H0 ran on the laptop (4 min; command below). H3 not run (its value was the projected path).

Scripts: `tools/loop/mg_c2_pretest.py` (extended: J29 cc columns, H2 kappa columns, share-only projection, pool share mix,
env `ARMS`, `BASE=combo6|combo8`, `SEED`, `FSALT` = random event-fold split; defaults reproduce cycle 2), 147 s for 9 arms,
< 3 GB. `tools/loop/mg_error_audit.py` (env `TWIN_PIPE=<valpred npz>`: twin-pipeline cohort table + eval shares, then exit).
Logs: `work_c2/pretest_c2b.log`, `pretest_c2b_ablate.log`, `pretest_c2b_combo8.log`, `pretest_c2b_robust.log`,
`pretest_c2b_robust2.log`, `work_c2/h0/twin_pipe.log`, `work_c2/h0/twin_audit.log`.

**Leak rule** (asserted): click log = deduped (user, item) cells with ts < C4 = 1737676800 (train clicks of events < C4 +
history clicks h_ts < C4 of pre-C4 events and of the scored val events' own histories); impressions = rows of events < C4;
the C4 K24 sphfit item vectors (J29's lineage, fitted < C4); repeat flag = the row's own event history; pool val scores are
the pool's own leak-free val predictions. LOO: the scored user is removed from every clicker aggregate of its candidate. Val
labels enter only through the training folds of the harness (folds hash(ev) % 4, or a seeded random event split).

Harness as CYCLE2: per-fold logistic calibration of the base = init_score, LightGBM residual (lr 0.01, 7 leaves, min_data
2000, L2 10), R250/R500. light = h_len <= 4 (3,803 clicked events), rare = clicked item with <= 5 pre-C4 click cells
(1,870). Within = pos-anchored within-slate AUC on clicked events (SE ~0.0014 light, ~0.006 rare).

## H0. Our light pipeline on the twin vs real (run: 3 min pipeline + 1 min audit)

`DATA_DIR=data_twin_real VAL_DAY=4 K_SVD=14 FT=1 SPH=1 KAPPA=1 POST=1 POST_ITEM=1 POST_FIT=1 PSKIP=1 UCU=1 RATES=1 NOCAL=1 OE=1
EV=1 BAG=0 pipeline.py` (run dir `work_c2/h0`, nothing written to the twin dir): twin val AUC 0.77899 (130 iters). All
479,090 pool rows present; labels match the twin's r_click (asserted). Real reference = combo6 (the spec's 1.16-1.34 /
1.13-1.35 numbers); there is no same-recipe real run, so the twin side is a WEAKER model (0.779 vs 0.819).

| cohort bin | rows real / twin | loss/pair ratio: real combo6 / twin pipeline / twin true p | in-cohort AUC real / twin pipe |
|---|---|---|---|
| h_len 0 | 0.012 / 0.009 | **1.342 / 1.292** / 0.807 | 0.581 / 0.545 |
| h_len 1-4 | 0.123 / 0.117 | **1.163 / 1.114** / 0.919 | 0.750 / 0.723 |
| h_len 5-9 | 0.208 / 0.206 | 1.061 / 1.049 / 1.002 | 0.796 / 0.757 |
| h_len 10-20 | 0.658 / 0.667 | 0.947 / 0.961 / 1.016 | 0.837 / 0.796 |
| item clk 0 | 0.001 / 0.000 | 1.354 / 1.243 / 1.262 | 0.694 / 0.534 |
| item clk 1-2 | 0.008 / 0.003 | **1.222 / 1.184** / 0.935 | 0.702 / 0.687 |
| item clk 3-5 | 0.054 / 0.029 | **1.131 / 1.122** / 1.018 | 0.758 / 0.719 |
| item clk 6-10 | 0.176 / 0.157 | 1.066 / 1.061 / 1.000 | 0.792 / 0.751 |
| item clk 11+ | 0.761 / 0.811 | 0.975 / 0.983 / 1.000 | 0.827 / 0.786 |
| user pre-imp 0 | 0.060 / 0.060 | 1.162 / 1.161 / 0.942 | 0.750 / 0.695 |

Rare-pos x popular-neg cell (item 3-5 pos vs 11+ neg): real combo6 0.735, twin pipeline 0.743, twin true p 0.881.

H0c eval shares: eval rows with h_len <= 4 = 0.1346 (val 0.1345, carry x1.0, not x0.46); eval candidates with <= 5 pre-C7
clicks = 0.0334 (val 0.0629, carry x0.53).

**Verdict H0: the cohort excess is estimator variance.** Twin-pipeline ratios are within 0.05 of real on both cohorts
(light 0.049-0.050, rare 0.009-0.038; only the 0.1%-of-rows item-0 bin differs by 0.11), and our pipeline's rare-pos x
popular-neg cell on the twin (0.743) is at the real value (0.735), far from the twin ceiling (0.881). Under the generator's
own 8-D MNL the same recipe shows the same light/rare penalties, so no column can be expected to remove them. Per the
spec's reading: close the cohort program (light-user / rare-item fixes). Caveat: weaker twin-side model (0.779), no
same-recipe real run; it would only make the twin ratios look closer to 1 if anything, and they are not.

## H1. Share-only (event-sum-preserving) projection, p = S_e * p1 / sum_event p1

Global delta vs the calibrated control (projected control == control, asserted); within-slate is identical for plain and
projected by construction (same within-event order), so it is listed once.

| arm (combo6) | R250 plain | R250 proj | R500 plain | R500 proj | within all / light / rare (R250; R500) | light-row / rare-row global (R250 proj) |
|---|---|---|---|---|---|---|
| cc (J29, 4 cols) | -0.00000 (2/4) | +0.00000 (2/4) | -0.00009 (1/4) | -0.00008 (1/4) | +0.0001 / -0.0006 / **+0.0032**; +0.0002 / +0.0003 / **+0.0052** | +0.00007 / +0.00001 |
| N (2-hop) | +0.00001 (3/4) | +0.00002 (3/4) | -0.00003 (1/4) | -0.00001 (1/4) | +0.0003 / +0.0005 / +0.0010 | -0.00002 / +0.00021 |
| NB (blend) | +0.00005 (3/4) | +0.00007 (4/4) | +0.00002 (2/4) | +0.00006 (3/4) | +0.0004 / +0.0004 / +0.0003 | +0.00003 / +0.00001 |
| P (popularity) | -0.00007 (0/4) | -0.00005 (1/4) | -0.00014 (0/4) | -0.00011 (0/4) | +0.0001 / +0.0009 / +0.0018 | -0.00015 / -0.00008 |
| S (skip share) | -0.00000 (3/4) | +0.00002 (3/4) | -0.00004 (1/4) | +0.00000 (3/4) | +0.0002 / +0.0005 / -0.0010 | +0.00006 / -0.00007 |
| cc+N | +0.00006 (4/4) | +0.00006 (4/4) | +0.00002 (3/4) | +0.00003 (2/4) | +0.0001 / 0.0000 / +0.0006 | -0.00001 / +0.00022 |
| NB+cc | +0.00009 (4/4) | +0.00009 (4/4) | +0.00005 (2/4) | +0.00007 (3/4) | +0.0003 / +0.0006 / +0.0005 | +0.00001 / +0.00007 |
| NB+cc+N | +0.00008 (4/4) | +0.00007 (4/4) | +0.00002 (1/4) | +0.00002 (3/4) | +0.0003 / +0.0003 / +0.0001 | +0.00004 / +0.00018 |

Share-only pool mix (no new columns; pool within-shares, combo6 event sums), best per segment: repeat w0.25 -0.00000 (2/4),
off-top-group w0.25 -0.00012 (0/4), repeat|off-top w0.25 -0.00012 (0/4), all rows w0.25 -0.00015 (0/4); w0.5/1.0 worse
(down to -0.00150). Pool's calibrated within (0.80516) is below combo6's (0.80640) on every segment large enough to matter.

**Verdict H1 (the projection mechanism): DEAD.** Projection moves global by -0.00002..+0.00004 vs plain (mean ~+0.00002)
and never turns a cohort column into a pass: cc keeps its rare within +0.003..+0.005 and stays at 0 / -0.00008 global,
P stays 0/4. The cohort within gains are too small a share of pairs (rare 6%, light 13%) to show globally even when the
between-event scale is frozen, which matches H0. The share-only pool mix is dead on every segment.

### NB+cc, the only arm near the bar (re-run on combo8 as instructed, plus seeds and fold splits)

| base, split, LGB seed | R250 plain | R250 proj | R500 plain | R500 proj |
|---|---|---|---|---|
| combo6, hash, s0 | +0.00009 (4/4) | +0.00009 (4/4) | +0.00005 (2/4) | +0.00007 (3/4) |
| **combo8, hash, s0** | **+0.00011 (4/4)** [19 13 4 10] | **+0.00011 (4/4)** [16 16 7 6] | +0.00007 (4/4) | +0.00009 (3/4) |
| combo8, hash, s1 | +0.00011 (4/4) | +0.00010 (4/4) | +0.00008 (3/4) | +0.00009 (3/4) |
| combo8, hash, s2 | +0.00009 (4/4) | +0.00009 (4/4) | +0.00005 (3/4) | +0.00007 (3/4) |
| combo8, random split 7 | +0.00013 (3/4) | +0.00013 (4/4) | +0.00014 (3/4) | +0.00014 (3/4) |
| combo8, random split 13 | +0.00018 (4/4) | +0.00015 (4/4) | +0.00017 (3/4) | +0.00015 (3/4) |
| combo6, hash, s1 / s2 | +0.00010 / +0.00008 (4/4) | +0.00010 / +0.00008 (4/4) | +0.00008 / +0.00004 | +0.00009 / +0.00006 |
| combo6, random 7 / 13 | +0.00013 (3/4) / +0.00017 (4/4) | +0.00013 / +0.00014 (4/4) | +0.00014 / +0.00016 (3/4) | +0.00014 / +0.00015 (3/4) |

Other near-bar arms on combo8 (hash, s0, R250): NB +0.00006 plain (2/4) / +0.00008 proj (4/4); cc+N +0.00007 / +0.00007
(4/4); NB+cc+N +0.00008 / +0.00007 (4/4). Calibrated combo8 control: 0.81892, within all 0.80665 / light 0.72685 / rare
0.72103.

**combo9 re-run** (coordinator update; calibrated combo9 control 0.81897, within all 0.80669 / light 0.72674 / rare
0.72092; `work_c2/pretest_c2b_combo9.log`):

| arm vs calibrated combo9 | R250 plain | R250 proj | R500 plain | R500 proj |
|---|---|---|---|---|
| NB+cc, hash folds | +0.00008 (4/4) [15 9 2 7] | +0.00007 (4/4) | +0.00003 (3/4) | +0.00004 (3/4) |
| NB+cc, random split 7 | +0.00011 (3/4) | +0.00010 (3/4) | +0.00011 (3/4) | +0.00011 (3/4) |
| NB+cc, random split 13 | +0.00015 (4/4) | +0.00012 (4/4) | +0.00015 (3/4) | +0.00013 (3/4) |
| NB+cc+N, hash | +0.00007 (3/4) | +0.00006 (4/4) | -0.00000 (1/4) | -0.00000 (2/4) |
| NB, hash | +0.00004 (2/4) | +0.00006 (4/4) | +0.00000 (2/4) | +0.00004 (2/4) |
| cc+N, hash | +0.00004 (3/4) | +0.00003 (4/4) | -0.00000 (2/4) | -0.00000 (1/4) |

No arm of this cycle is anywhere near the coordinator's structural flag (+0.0003); the best is +0.00015 on one split.

**Verdict NB+cc: BORDERLINE, below the bar on the current base (combo9 hash folds +0.00008 / +0.00007, 4/4), and not a
cohort fix.** Across combo6 -> combo8 -> combo9 the hash-fold gain is +0.00009 / +0.00011 / +0.00008, i.e. fold-noise
sized around +0.0001.
- It met ">= +0.00010 with 4/4" only on combo8 at R250 under the gate's hash folds (2/3 LGB seeds), and is
  +0.00010..+0.00018 on two random event splits on every base. On combo6 it sits at +0.00008..+0.00010.
- It is round-sensitive: R500 is +0.00005..+0.00009 on the hash folds (3/4 typical).
- Its in-cohort gains are small and inconsistent (light within -0.0002..+0.0009, rare -0.0007..+0.0021); the spec's H1
  cohort condition (rare >= +0.002 or light >= +0.001) is NOT met. The gain is a general within-slate gain
  (+0.0001..+0.0004 within all) plus rare-row global -0.00009..+0.00049 (mostly +0.0001..+0.0004). Plain and projected are equal, so the share-only
  path is not needed.
- It is post-hoc: the two best single arms (NB from cycle 2, cc from J29) combined after looking at the combo6 table.
  The random splits reuse the same rows, so they test fold noise, not selection. Treat it as a box confirmation job with
  the production head as the real test, not as a build.

## H2. Clicker-agreement concentration kappa_i

Columns (C4 K24 sphfit vectors; U = unit mean of a user's clicked item vectors; LOO on the scored user): `i_R`, `i_Rc`
(bias-corrected resultant, rho^2 = (nR^2-1)/(n-1); without it every 1-clicker item has R = 1 and the largest kappa),
`i_kap` = rc(8-rc^2)/(1-rc^2) x n/(n+3), `i_A` = I4/I3(kappa), `ft_cos`, `ft_cos_A`, `ft_cos_Aicl` (production A8(2 x icl)),
`i_rep_frac`, `i_nl`; user side `pp_icl` / `pp_kap` (beta 6.7 Rocchio over the user's history weighted by A8(2 x icl) or
A_i, predictive log-ratio, plus within-event ranks), `pp_diff`, `u_res_*`. kappa median (n >= 2) 4.9, A median 0.49.

Standalone within (all / light / rare): ft_cos 0.7927 / 0.7095 / 0.7337; ft_cos_A (kappa) 0.7906 / 0.7090 / 0.6934;
ft_cos_Aicl (count) 0.7942 / 0.7100 / 0.6914; pp_icl 0.7895 / 0.6918 / 0.6418; pp_kap 0.7832 / 0.6834 / 0.6624.

| arm (combo6) | R250 plain / proj | R500 plain / proj | within all / light / rare (R250; R500) |
|---|---|---|---|
| K (item, 9 cols) | -0.00006 (0/4) / -0.00005 (0/4) | -0.00013 (0/4) / -0.00011 (0/4) | +0.0003 / +0.0005 / **+0.0046**; +0.0003 / +0.0002 / **+0.0057** |
| Kk (kappa only, 5) | -0.00004 (0/4) / -0.00003 (1/4) | -0.00009 (0/4) / -0.00008 (0/4) | +0.0004 / +0.0005 / **+0.0048**; +0.0004 / +0.0010 / **+0.0065** |
| K0 (count/cos only, 4) | -0.00006 (1/4) / -0.00005 (1/4) | -0.00014 (0/4) / -0.00013 (0/4) | +0.0001 / +0.0000 / +0.0024; +0.0001 / +0.0001 / +0.0041 |
| U (user side, 7) | -0.00007 (1/4) / -0.00006 (1/4) | -0.00013 (0/4) / -0.00011 (1/4) | +0.0002 / -0.0001 / +0.0015 |
| KU (K + U) | -0.00006 (0/4) / -0.00004 (1/4) | -0.00011 (0/4) / -0.00008 (1/4) | +0.0002 / +0.0004 / +0.0043 |
| K+cc | -0.00001 (2/4) / -0.00002 (1/4) | -0.00008 (1/4) / -0.00007 (1/4) | +0.0002 / +0.0002 / +0.0037 |

**Verdict H2: DEAD.** kappa carries real rare-item information beyond the count (Kk rare within +0.0048..+0.0065 vs K0
+0.0024..+0.0041, the best rare-item gain of any column so far), but global is -0.00003..-0.00013 with 0-1/4 folds on both
paths. The user-side kappa weighting (KU, U) does nothing for light users (light within -0.0001..+0.0005). Same pattern as
J29 and H0: rare items are 3.3% of eval candidates, and the rare-item ranking gain does not reach the global metric.

## Summary

| test | best global vs control | folds | verdict |
|---|---|---|---|
| H0 twin-pipeline cohort ratios | light 1.114-1.292 vs real 1.163-1.342; rare 1.122-1.184 vs 1.131-1.222 | n/a | variance, not structure: close the cohort program |
| H1 projection (all cohort column sets) | +0.00007 (NB, R250) | 4/4 | DEAD as a mechanism (proj - plain ~+0.00002) |
| H1 pool share mix | -0.00000 (repeat w0.25) | 2/4 | DEAD |
| NB+cc (post-hoc combination) | +0.00008 combo9 R250 (+0.00011 combo8, +0.00009 combo6; random splits +0.00010..+0.00018) | 4/4 | BORDERLINE, below bar on combo9; optional box confirm (spec below) |
| H2 kappa (K, Kk, KU, U) | -0.00003 | 1/4 | DEAD |
| H3 oo_gap | not run | | skipped (its value was the projected path, which is dead) |

## J-job spec (NB+cc confirmation, for box/QUEUE.md; no clean PASS, written because combo8 met the bar)

```
## J<NN> [OPEN, LOW (P 0.15), < 45 min box; below bar on combo9, run only if a box is idle] NB+cc: co-clicker group-profile blend + clicker-centroid columns as an all-rows rider on combo9
Why (docs/LOOP_magpie/CYCLE2B.md, laptop pre-test on combo6/8/9 val sides):
- The 2-hop group-profile blend (NB, CYCLE2) and J29's clicker-centroid columns (cc) are each dead alone (+0.00005 /
  -0.00000). Together, as a shallow residual: combo9 +0.00008 (4/4), combo8 +0.00011 (4/4) at R250 on the gate hash folds,
  combo8 +0.00009..+0.00011 over 3 LightGBM seeds, +0.00010..+0.00018 on 2 random event splits (all bases); R500 weaker.
- Not a cohort fix (light/rare within gains are not consistent). It is a small general within-slate gain
  (+0.0001..+0.0004) plus rare-row global (mostly +0.0001..+0.0004). The share-only projection is not needed (plain = projected).
- The combination was chosen post hoc, so this job is the confirmation, not the build.
Build:
- Columns at every cutoff c (val C4, final C7), from information < c plus the row's own event history:
  - NB: the exposure groups K10/20/40/80 (degree-normalised SVD k24 on the impressions < c, k-means on dims 1-19 of the
    8,000 most-shown items, seed 0); the user's deduped click cells < c; the 2-hop LOO profile B_u (mean over the
    user's clicked items j with >= 2 clickers of the mean normalised group profile of j's other clickers); and
    blend = (n_ug + 5 B_ug) / (n_u + 5), with share / log-lift vs prior / within-event pct rank / gap to the event max,
    plus n_clk_u and nj. 18 cols, `tools/loop/mg_c2_pretest.py` (ARM["NB"]).
  - cc: J29's 4 columns (cc_cos, cc_n, cc_gap, cc_rk) from the K24 sphfit vectors at c (box/box3_j29.py recipe).
  - Copy the code from tools/loop/mg_c2_pretest.py (laptop, branch loop-magpie); run it as `BASE=combo9 ARMS=NB+cc`
    first to reproduce the +0.00008 on the box before building the eval side.
- Arms (A) the calibrated combo9 control; (B) NB+cc residual R250 (and R500). Seeds 0-2, gate folds, and the
  random-split check (FSALT=7,13).
- Route 1 (preferred): append the 22 columns to the J18 all-blocks column set (J25 route) and gate replacing box2_j18g6x
  in the combo9 set, with the same-recipe control.
- Route 2: a residual rider on the combo9 blend itself (val residual model applied to combo9 eval side with the C7
  columns). This needs the honest nested check because the residual is fitted on val.
PASS: Route 1 gate >= +0.00010 with 4/4 vs combo9 with the same-recipe control, or Route 2 nested >= +0.00010 with 4/4.
FAIL: close the user-side profile line over combo9 for good (CYCLE2 + CYCLE2B).
Leak: clicks and impressions < c, the scored user LOO in every clicker aggregate, own-event history only; no val labels
in the columns.
Budget: columns ~2 min per cutoff (sparse products, k-means), J18 head as in J25; RAM < 6 GB.
```
