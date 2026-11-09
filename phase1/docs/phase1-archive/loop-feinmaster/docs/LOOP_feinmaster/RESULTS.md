# loop-feinmaster results

Banners (newest first): BOARD lines, `CANDIDATE CSV` lines, `CANDIDATE BOMB` lines. Then one section per tested idea,
newest last: id, script, standalone AUC, Spearman vs blend / rglgb, held-out delta + folds, cohort breakdown, peak RAM,
leak argument, verdict.

> **CANDIDATE CSV (2 Nov 17:02, coordinator, A3 = A2 over the team best box_r7joint_refit, board 0.831780):** `submission_feinmaster_a2r7.csv`,
> fm_gate (base = r7joint refit pool, refit weights) **+0.00032 [33 26 33 36]e-5 4/4, control +0.00004 -> net +0.00028 4/4** (g = 0.105 in-sample);
> no-g net +0.00023 4/4; honest cross-fit residual +0.000257 4/4. Identical to the box's `box2_r7joint_a2.csv` (Spearman 1.00000). Not uploaded.

> **TEAM NOTE (2 Nov 16:00, coordinator):** A2 a1joint14 +0.00056 4/4 over r6_rg (>= +0.0005 bar; +0.00052 net; g in-sample, no-g family +0.00042 net)
> posted to main eaba298: `agent-exchange/2026-11-02_nihal-to-adarsh_a2-jointmap.{md,zip}` (46 MB: joint/combos va+ev, both CSVs). Not uploaded.

> **CANDIDATE CSV (2 Nov 13:45, coordinator, A1 over box_auto_2):** `submission_feinmaster_a1box.csv` = probit(rank(box_auto_2 blend, json weights)) + A1's two
> fixed terms (no fit). Residual gate over the box blend **+0.000192 [0.00015 0.00032 0.00019 0.00010] 4/4**; fm_gate with box pool as base +0.00007 4/4,
> control -0.00002 -> **net +0.00009 4/4**. Val 0.81795 -> 0.81815. fmtcheck OK; not uploaded (Nihal uploads).

> **CANDIDATE CSV (2 Nov 00:33, fm-builder, A1 expo_resid):** `submission_feinmaster_exporesid.csv`, fm_gate **+0.00024 [0.00022 0.00022 0.00024 0.00029] 4/4**,
> **net +0.00020** after the +0.00004 artefact; fmtcheck OK; not uploaded (Nihal uploads). Val 0.81747 -> 0.81767 (full-val Caruana).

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

> **GATE ARTEFACT (1 Nov 23:55, fm-executor):** the fixed-weight r6_rg blend itself, gated as a candidate
> (`data/fm_ctrl_blend_va.npy`, `logs_feinmaster/gate_ctrlblend.log`), scores **+0.00004, folds [3e-5 2e-5 5e-5 7e-5], 4/4**.
> The fixed weights were fitted on full val, so any candidate of the form "blend + small residual" carries them into the
> held-out folds. **Subtract +0.00004 from fm_gate deltas of blend-residual candidates**, or rely on the cross-fit residual number.

## F1 (1 Nov 23:10-23:55, fm-executor, `fm_f1_histexpo.py`, `fm_f1_lin.py`, `fm_f1_joint.py`; logs `logs_feinmaster/fm_f1_*.log`, `gate_f1*.log`): history items as exposure evidence. PASS (linear centered residual) -> A1
Extra evidence = each pool event's warm-up history entries (h_ts < T0): 409,720 pairs for 45,410 users (history in
[T0, C4) is 100% already base impressions; no pool history entry is >= C4). Mean extra pairs: new users 3.6, h 1-4 1.9,
empty 0, delay48 5.3. A = extras in the profile sum/count only; B = also in the SVD matrix.
- **Standalone (within-event AUC of ex_cos, old -> A -> B):** all 0.5696 -> 0.5758 -> 0.5770; **new user 0.5511 -> 0.5839 -> 0.5806**
  (+0.030, spec needs +0.003); h 1-4 0.5691 -> 0.5860 -> 0.5864; delay48 0.5685 -> 0.5781 -> 0.5801; empty 0.5368 -> 0.5368 -> 0.5524 (B only).
- **Spec'd GBDT residual** (init probit(rank(blend)), 31 leaves, 200 rounds, new-minus-old + ex_nimp, 4 user folds): A -0.00017 (0/4),
  B -0.00012 (0/4); but the OLD-column control is -0.00026 and a centered regularised GBDT -0.00019: the GBDT residual itself
  overfits / re-orders events. fm_gate of those OOFs: -0.00001 (2/4, 1/4). Not the right estimator.
- **Linear within-event-centred residual** probit(rank(blend)) + g1·cen(old) + g2·cen(new - old), (g1, g2) cross-fit on event halves
  (2 x 2 folds): old ex_cos level alone **+0.000124 (4/4)** (g1 0.03); old + B diff **+0.000190 [0.00021 0.00018 0.00017 0.00021] (4/4)**;
  **increment of the history evidence over the old level: +0.000066 [7e-5 7e-5 4e-5 9e-5] (4/4)** (ex_cos, B); ex1_17: +0.000061 (4/4);
  A variants: +0.000022 (3/4) ex_cos, +0.000038 (4/4) ex1_17. Noise control -0.000023.
- **fm_gate** (artefact +0.00004 to subtract): f1joint (old + B diff) **+0.00025 [0.00022 0.00022 0.00024 0.00031] 4/4** (net ~ +0.00021);
  f1oldlvl +0.00018 4/4 (net ~ +0.00014); difference joint - oldlvl +0.00007. Standalone 0.81766, within Spearman vs blend 0.9923, vs rglgb 0.9391.
- **Cohorts (row AUC / within AUC), blend -> old-level -> joint:** new user 0.7494/0.7309 -> 0.7493/0.7296 -> 0.7499/0.7313; empty
  0.5778/0.5592 -> 0.5761/0.5592 -> 0.5803/0.5688; h 1-4 0.7487/0.7377 -> 0.7487/0.7363 -> 0.7491/0.7370; delay48 0.7919/0.7773 -> 0.7919/0.7771
  -> 0.7919/0.7771; all 0.81747/0.80516 -> 0.81760/0.80508 -> 0.81766/0.80541.
- Peak RAM 1.38 GB each (svds of 54,456 x 50,000; getrusage wrapper `fm_peak.py`), 230-370 s.
- **Leak:** labels never read for features; base impressions strictly < C4, the event's own slate, and history entries with h_ts < T0
  (given at prediction time; pool events are each user's first post-C4 event, histories entirely pre-C4, asserted). g1, g2 cross-fit
  on event halves (the fm_gate OOF reuses fm_gate's halves for a 2-parameter fit: negligible, and the artefact is listed above).
- **Verdict: PASS** (increment +0.000066 4/4 >= +0.00005; new-user standalone +0.030). Combined residual +0.000190 cross-fit (>= CSV +0.00015). -> **A1**.

## F3 (1 Nov 23:20, fm-executor, `fm_f3_coldappeal.py`, log `logs_feinmaster/fm_f3_coldappeal.log`, `gate_f3.log`): cold-cohort item appeal. DEAD
- Source data is tiny: pre-C4 rows in h_len <= 2 events 79,590 (4,427 clicks), h <= 4 194,820; no item has >= 50 impressions in the
  h <= 2 set, so the Beta(50) appeal is mostly prior. Corr with plain item CTR 0.12-0.21.
- Standalone within AUC on cold rows 0.49 (anti-ordered; g picks negative); plain item CTR 0.52.
- Residual (probit(rank(blend)) + g·z, centred within event, cohort rows only, 2 x 2 event-half folds): best h_le2 & prior imps <= 10 on
  new users **+0.000024 [2e-5 3e-5 3e-5 2e-5] 4/4**; empty -0.000009; h <= 4 rows -0.000019; noise -0.000015 / -0.000020.
  fm_gate of the best OOF +0.00006 4/4, i.e. **+0.00002 net of the +0.00004 artefact**.
- Cohort (row/within): new user 0.7494/0.7309 -> 0.7501/0.7313; empty 0.5778/0.5592 -> 0.5769/0.5656; h 1-4 0.7487/0.7377 -> 0.7488/0.7374.
- Peak RAM 0.39 GB, 378 s. Leak: appeal from labels of events < C4 only; val labels only via the cross-fit g.
- **Verdict: DEAD** (+0.000024 < +0.00005).

## F5 (1 Nov 23:40 - 2 Nov 00:18, fm-executor, `fm_f5_k4sph.py`, log `logs_feinmaster/fm_f5_k4sph.log`, `gate_f5.log`): cohort-matched sphere fit for k <= 4. DEAD (numpy proxy)
- **Deviation from spec:** `lsphfit.py` needs torch (not installed) and the pipeline FT cache `data/ft_c*.npz` (absent in this fresh
  container; rebuilding it is the 6.6 GB pipeline). Proxy sphere vectors: unit 8-dim item vectors from svds(k=9, factor 0 dropped) of the
  pre-C4 click matrix (train clicks < C4 + warm-up history clicks), FIXED. What is tested: per-k (k = 1..4) parameters on cohort-matched
  pre-C4 events vs the same form fitted on the population, in the Rocchio form of lsphfit and the vMF joint form (`joint_vmf.log_joint`,
  kappa_u = k * kappa1, kappa_v ~ sqrt(1 + clicks)).
- Fits: Rocchio pop beta 1.01, alpha 0.13, gamma 1.93; per-k beta 0.86 / 1.86 / 0.74 /2.98, alpha 1.42 / 0.58 / 1.77 / 0.46 (unstable,
  2.5k-6.3k events per k). vMF Nelder-Mead fits degenerate (beta < 0, clipped to 1e-3: only gamma·repeat and kappa_v act).
- **Within AUC by exact k (k1 / k2 / k3 / k4):** blend 0.7225 / 0.7184 / 0.7366 / 0.7606; Rocchio pop 0.5902 / 0.5866 / 0.5717 / 0.5616;
  Rocchio per-k 0.5902 / 0.5869 / 0.5687 / 0.5619; vMF per-k 0.569-0.572. Per-k never beats pop by >= 0.005 (spec needs +0.005 at some k).
- **Residual** probit(rank(blend)) + g·z on h 1-4 rows (z within-centred, 0 elsewhere), g on 3 user folds, 4th held out: best Rocchio per-k
  on h 1-4 & u_imp = 0 **+0.000006 (3/4)**; on all h 1-4 +0.000001 (2/4); u_imp 1-20 -0.000013; vMF -0.000004..+0.000000; noise -0.000017.
  fm_gate of the best OOF **+0.00004 4/4 = the blend artefact exactly (net 0)**.
- Cohorts (row/within): h 1-4 0.7487/0.7377 -> 0.7488/0.7378; new user 0.7494/0.7309 -> 0.7496/0.7311; delay48 0.7919/0.7773 -> 0.7921/0.7774.
- Peak RAM 1.60 GB, 2,016 s (vMF fits dominate). Leak: vectors and parameters from pre-C4 events/labels only; training-event skips from the
  user's earlier events; val histories asserted < C4; val labels only through the cross-fit g.
- **Verdict: DEAD for the proxy** (+0.000006). Not a test of lsphfit's sphere vectors; with real vectors the open question is only whether
  per-k parameters differ, and the per-k Rocchio fit here moved within AUC by <= 0.003 at every k.

## A1 expo_resid (2 Nov 00:20-00:33, fm-builder, `fm_a1_exporesid.py`, drivers 6-8, logs `logs_feinmaster/fm_a1_{va,ev}.log`, `gate_exporesid.log`, `csv_exporesid.log`): KEPT, CANDIDATE CSV
- Score s = probit(rank(pool blend, fixed W0)) + 0.03·cen(ex_cos_old) + 0.02·cen(ex_cos_B - ex_cos_old), fixed g (no refit).
  Val `data/fm_exporesid_va.npy` (pool order, RVA `data/fm_pool_rva.npy`): corr vs the F1 OOF `fm_f1_joint_va.npy` 0.999998; in-sample 0.81747 -> 0.81766.
- Eval `data/fm_exporesid_ev.npy` (eval.npz order): cutoff C7, base = all 6,868,240 train rows (asserted < C7), targets 529,390 rows /
  52,939 events (all first events, all e_ts >= C7). Eval history 708,389 entries: < T0 345,380 (extras, 46,739 users); [T0, C7) 363,009,
  **CHECK: 100.0000% already base impressions** (no dedup needed); >= C7 0. Residual sd 0.0371 vs offset sd 1.0.
- Eval mapping sanity: Spearman(eval blend term, `submission_r6_rg.csv`) **0.99999999999998**; final score vs that CSV 0.99928.
- **fm_gate:** standalone 0.81766, within Spearman vs blend 0.9924 / rglgb 0.9391; **+0.00024 [0.00022 0.00022 0.00024 0.00029] 4/4**, passed.py PASS;
  **net of the +0.00004 artefact +0.00020** (>= CSV +0.00015). Cohorts: as F1 joint (new user 0.7494/0.7309 -> 0.7499/0.7313; empty
  0.5778/0.5592 -> 0.5803/0.5688; h 1-4 0.7487/0.7377 -> 0.7491/0.7370; delay48 unchanged 0.7919/0.7771).
- **CSV:** fm_gate `--csv` re-runs full-val Caruana on pool + exporesid (same procedure the held-out gate measures): weights {rglgb 2, exporesid 46},
  full-val 0.81767, so the file is rank(46·rk(exporesid) + 2·rk(rglgb)), not exactly the bare blend+residual; Spearman of the written CSV vs
  the direct blend+residual eval score 0.99996. Written: `submission_feinmaster_exporesid.csv` (the Caruana version = what was gated); fmtcheck OK.
- Peaks (fm_peak.py getrusage): val 1.31 GB / 39 s, eval 1.75 GB / 64 s, gate 0.58 GB / 197 s, csv 0.58 GB / 262 s.
- **Leak:** labels never read for features; base impressions < cutoff (C4 val, C7 eval = all train), own slate, history entries h_ts < T0
  (given at prediction time; [T0, C) entries checked to be base impressions already; none >= C). g1/g2 fixed from F1's cross-fit on val. No eval labels.
- **Verdict: KEPT** (+0.00024 4/4, net +0.00020).

## F9 (2 Nov 09:36, fm-executor, discoverer OOF `data/fm_d3_geom2_best_va.npy`, log `logs_feinmaster/gate_d3rec.log`): recency-weighted exposure profile as a third term over A1. DEAD
- The one fm_gate run: d3rec (= A1 + 0.015-0.02 * cen(cos_rec96 - ex_cos_old)) **+0.00029 [0.00027 0.00024 0.00029 0.00035] 4/4**, standalone 0.81770,
  within Spearman vs blend 0.9921, vs rglgb 0.9394. Peak 0.57 GB, 240 s.
- That gross includes A1 itself (the gate base is the plain r6_rg pool). A1 on the same folds (`gate_exporesid.log`): +0.00024 [0.00022 0.00022 0.00024 0.00029].
  **Increment of the recency term over A1: +0.00004, folds [+5e-5 +1e-5 +5e-5 +6e-5] (4/4)** (fold AUCs 0.81669/0.81867/0.81712/0.81813 vs
  0.81664/0.81866/0.81707/0.81807; the +0.00004 artefact cancels in this difference). The "gross >= +0.00009" bar is met only by
  counting A1; against A1 it is below the +0.00005 keep bar, and far below the +0.00015 a CSV over the current A1 file needs. So A2 is not
  opened and no eval was built.
- Cohorts (discoverer, A1 -> A1 + term): h 1-4 0.74905 -> 0.74917, delay48 0.79189 -> 0.79208, new user / empty unchanged.
- Leak: label-free (base impressions < C4 with their event times, own slate); g from the discoverer's val cross-fit.
- **Verdict: DEAD** (+0.00004 over A1, 4/4, < +0.00005). It agrees with the discoverer's diagnostic of +0.000036.

## F5 REAL (2 Nov 08:49-09:55, fm-executor, `fm_f5_real.py`, logs `logs_feinmaster/lft_k24_d4.log`, `lsph_k24_d4.log`, `fm_f5_real.log`, `gate_f5r.log`): per-k sphere fit on lsphfit's vectors. DEAD
- **Vectors (B6 recipe, docs/R5_LOOP/QUEUE_A.md):** `K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 build_ft.py 4` -> `data/ft_c1737676800_k24_r0.4_c0.35_e16_lw0.3.npz`
  (peak 1.14 GB, 111 s), then `VAL_DAY=4 lsphfit.py` -> `data/sphfit_c1737676800_k24_lw.npy` (10 epochs, early stop; lsphfit within 0.7914 -> 0.7930;
  beta 7.5, gamma 0.10, alpha 0.70; peak 1.85 GB, 514 s). Scoring/fits as the proxy (`fm_f5_k4sph.py`), vMF beta kept positive.
- Fits: Rocchio pop beta 9.38 alpha 0.58 gamma -0.27; per-k beta 4.48 / 5.35 / 6.28 / 6.92, alpha 2.07 / 0.82 / 0.59 / 0.93 (k = 1..4): the cohort
  wants a lower click weight, but this does not change the order. vMF pop lb 1.85, kappa_u = k * e^2.04; per-k fits are noisy (alpha -0.70..0.20).
- **Within AUC by exact k (k1 / k2 / k3 / k4 / h 1-4):** blend 0.7225 / 0.7184 / 0.7366 / 0.7606 / 0.7377; Rocchio pop 0.7182 / 0.7129 / 0.7188 / 0.7439 /
  0.7253; **Rocchio per-k 0.7189 / 0.7120 / 0.7188 / 0.7413 / 0.7243**; vMF pop 0.7245; vMF per-k 0.7231. Per-k beats pop by +0.0007 at k = 1 only,
  and by nothing elsewhere (spec needs +0.005 at some k).
- **Residual (probit(rank(blend)) + g·z on h 1-4 rows, 0 elsewhere):** 4 user folds: best Rocchio pop on h 1-4 -0.000002 (2/4); per-k -0.000007 (2/4);
  vMF -0.000004..-0.000009; u_imp = 0 and 1-20 subsets -0.000002..-0.000007; noise -0.000017. F1-style event-half cross-fit: Rocchio pop +0.000004 (4/4),
  per-k (u_imp 1-20) -0.000003 (0/4), u_imp = 0 -0.000017 (0/4).
- **fm_gate** of the best OOF: +0.00003 [3e-5 2e-5 4e-5 5e-5] 4/4, i.e. **-0.00001 net of the +0.00004 artefact**. Standalone 0.81747, within Spearman vs blend 0.9998.
- Cohorts (row/within): h 1-4 0.7487/0.7377 -> 0.7487/0.7383; new user 0.7494/0.7309 -> 0.7494/0.7314; delay48 0.7919/0.7773 -> 0.7920/0.7776; empty unchanged.
- Peak RAM 1.57 GB, 2,895 s (vMF Nelder-Mead fits ~4-9 min each). Total wall about 66 min including the cache build.
- **Leak:** FT and sphere vectors from clicks with L_ts < C4 and slate rows with e_ts < C4 (get_ft_log / lsphfit, checked in B6); per-k parameters from
  pre-C4 events; training-event skips from the user's earlier events only; val histories asserted < C4; val labels only via the cross-fit g.
- **Verdict: DEAD.** The real sphere vectors read the h 1-4 cohort almost as well as the blend (0.7253 vs 0.7377), but they carry no order the blend
  lacks, and cohort-matched parameters do not improve that order.

## Round 4 close (2 Nov ~10:25, coordinator): area spent; A1 is the loop result
- Discoverer round 4 (`diag/fm_d4_*.py`, 46 columns over A1, noise control -0.000016): F14 (delay shift) and F15 (session/activity,
  new-user history timing) DEAD; F16 (val 2.2x as cold-item-heavy as eval) DEAD as an item, logged as a cross-loop note for the
  final greedy; F13 (F9 recency term under eval weights +0.000052) DEAD by coordinator decision (standard gate +0.00004 < +0.00005).
- A1 carries to eval: eval-cohort-weighted +0.000178, cohort x item-evidence weighted +0.000171, all 4/4 (unweighted +0.000193).
- Loop result: `submission_feinmaster_exporesid.csv` (A1, fm_gate +0.00024 4/4, +0.00020 net), payload on main
  (agent-exchange 2026-11-02_nihal-to-adarsh_a1-exporesid.zip).

## Round 5 close + box request (2 Nov ~11:20, coordinator)
- Round 5: F17-F20 DEAD (best F18 taste x re-show +0.000018 4/4); area spent (rounds 1-5: 138 columns, 20 F items, A1 the only pass).
- Fresh-eyes bomb protocol triggered (rounds 4 and 5 both "spent"): `fm-bomb-1` running.
- A1 overlap with the box_auto_2 riders can't be measured here (their val/eval files aren't outside the box). Requested via
  BOX_JOBS `JOB-feinmaster-1` (main 1dfaea8): `pool_box_auto_2.zip` on release `box-results` + house gate of exporesid vs pool + kept.
  When it lands: point fm_cohorts.POOL / fm_gate.py POOL at it and re-gate A1 (fm_d3_common.Gate with s0 = box blend + A1 terms).

## A1 over the box_auto_2 pool (2 Nov 13:31-13:42, coordinator, `diag/fm_a1_boxregate.py`, driver `driver_a1box.sh`, logs `gate_a1box.log`, `gate_boxctrl.log`): PASS, CANDIDATE CSV
- Pool: `pool_box_auto_2.zip` (JOB-feinmaster-1, release box-results) in `~/fm_pool_box2`; va_rowidx / ev_rowid identical to pool_r6_rg.npz. Box blend
  (15 families, json weights) val 0.81795, within 0.80561.
- A1 terms R = fm_exporesid - probit(r6 blend) (event means 1e-8, sd 0.036; eval sd 0.037). Residual gate over probit(box blend), 4 user folds:
  fixed g=1 **+0.000192 [0.00015 0.00032 0.00019 0.00010] 4/4**; g fitted 0.035-0.04 (unit-sd column) +0.000187 4/4; noise -0.000016 2/4;
  same column over the r6 blend +0.000180 4/4. So the box riders do not absorb A1's exposure terms.
- fm_gate (POOL=box npz, POOL_W=box json, 48-step Caruana): a1box standalone 0.81815, within Spearman vs blend 0.9925, vs rglgb 0.9399;
  **+0.00007 [5e-5 6e-5 7e-5 9e-5] 4/4**; control boxblend -0.00002 (1/4) -> net +0.00009 4/4. Box house gate (base also has rggen, rgxe): +0.00005, net ~+0.00004.
  The Caruana held-out base 0.81806 already sits above the fixed box blend 0.81795; a rank-averaged family recovers less than the fixed probit offset (0.81815 full val).
- Cohorts (box -> box+A1, row AUC / within): new user 0.74951/0.73086 -> 0.74991/0.73153; empty 0.57563/0.55647 -> 0.57740/0.56973;
  h1-4 0.74923/0.73851 -> 0.74958/0.73814; delay48 0.79215/0.77613 -> 0.79215/0.77653.
- Peaks: regate 0.56 GB, gates 0.64 GB each. Leak: pool scores and val labels only; R is impressions-only (A1 leak argument), nothing fitted for the CSV.
- Output: `data/fm_a1box_{va,ev}.npy`, `submission_feinmaster_a1box.csv` (eval rows rank-normalised, fmtcheck OK).
- For the final-file greedy (Adarsh/box): add A1 as a fixed probit offset over whatever blend is chosen, not as a rank-averaged family.

## fm_b1 reruns (2 Nov 13:24-, coordinator, `driver_b1r.sh`)
- `fm_b1_ceiling` (NE_PLUG=15000, peak 6.41 GB vs 13.32 GB OOM at 60000): beta-5 replica plug-in global K=13 0.8104, K=30 0.8345, M=12 0.7409,
  M=30 0.8007, K13+M12 0.7026, K30+M30 0.7808; oracle beta 4 0.8179, beta 5 0.8603. Real blend 0.8175.
- `fm_b1_bayes_replica` rerun: user side K=13 oracle 0.8586/0.8628, plug-in 0.7992/0.8011, MAP 0.8047/0.8068, post. mean 0.8049/0.8059,
  Bayes predictive 0.8120/0.8065 (global/within). Grid item side crashed (float32 p, peak 7.27 GB); fixed, then stopped at 14:21: superseded by FB1.1 MCMC.

## fm-bomb-1 iteration 1 (2 Nov 13:15-14:20, Fable, `diag/fm_b1_*`; QUEUE FB1.1-FB1.3, FB1.note): NO BOMB, all DEAD
- FB1.1 item-side exact Bayes (MCMC on the S^7 replica, users known; `fm_b1_item_bayes.py`, peak 1.0 GB, 9 min/run): within vs MAP +0.0003 +- 0.0007
  (beta 5, M=110; MAP 0.7891, Bayes 0.7894), +0.0005 +- 0.0004 (beta 8); Rocchio -0.0030 / -0.0073 vs MAP. Global +0.006..0.008 is cross-event
  calibration of raw dots (dead on real data, Q41/F4).
- FB1.2 user-side exact Bayes: within -0.0003 (K=13), +0.0000 (K=20, post. mean 0.8199 = Bayes 0.8199). Point estimates are at the Bayes level.
- FB1.3 exposure x sphere taste over A1: best +0.000014 3/4, noise -0.000016; cos(v_expo, v_sphfit) +0.15; slates barely taste-aware
  (cos(u_hat, shown) +0.015 vs clicked +0.379).
- FB1.note: real u_hat.v within 0.793 at median evidence vs replica beta-5 K13/M12 plug-in 0.7007 -> true beta likely >= 6 (beta_hat 3.4-4.7 attenuated).
- Reading: estimator headroom on both sides <= 0.0005 within; the gap to the oracle is information, not estimation. Leak: replica only, no real labels;
  FB1.3 as in F-items (impressions before cutoff, own slate). -> fm-bomb-2 (iteration 2) spawned 14:21 with FB1 on the dead list.

## fm-bomb-2 iteration 2 (2 Nov 14:21-14:56, Fable, `diag/fm_b2_*`; QUEUE FB2.1-FB2.3): no bomb; FB2.3 OPEN sub-bomb -> fm-executor
- FB2.1 DEAD: per-user has-click is not a trait (split-half corr -0.002/-0.008/-0.06; excess sd 0.031 over binomial 0.118); over A1 -0.000003 0/4.
  P(any) not predictable from taste direction, item CTR not from item vector (R2 <= 0.0002); has-click not Markov (-0.0007).
- FB2.2 DEAD: exact per-user MAP of u (full MNL + outside option, items = sphfit) == click mean (within 0.7934 vs 0.7931); over A1 +0.000017 3/4.
- **FB2.3 OPEN: joint MAP (U and V free on S^7, exact MNL + outside option + warm-up clicks), `fm_b2_joint.py BETA OUTER`**, residual cen(u.v) over A1:
  beta 4 +0.000122, 6 +0.000220, 9 +0.000273, **14 +0.000289 [0.00035 0.00029 0.00021 0.00031] 4/4**; noise -0.000016; g ~0.10.
  Standalone within 0.7958/0.7945/0.7929/0.7891, within Spearman vs A1 0.943/0.933/0.924/0.909. Sum of 4 betas +0.000236. Peak 1.27 GB, 3-5 min.
  (`multi` lines at -0.05 = broken IRLS offset scale in fm_d3_common.Gate.multi; ignore.) Leak: fit on events/clicks ts < C4 only.
- Simulator facts: users/items uniform on S^7 (NN cosines match uniform); item exposure stationary and taste-blind; exposure/activity timing
  predict no taste (R2 <= 0); post-C4 histories add 2.4% warm-up clicks; every train-window history click matches a labelled row.

## FB2.3 gated (2 Nov 15:05-15:27, fm-executor): joint MAP u.v on S^7 PASSES; best as one fixed column A1 + 0.105 cen(u.v_b14) -> A2
- Scores (`fm_fb23_scores.py`, peak 0.35 GB, 76 s): `data/fm_joint_b14_va.npy`, `data/fm_joint_b9_va.npy` = cos(U_u, V_i) from the
  cached ts < C4 fits (`fm_b2_joint.py 14 2` / `9 2`), pool row order (`data/fm_pool_rva.npy` == pool `va_rowidx`, asserted).
  Index checks: rows grouped 10/event, train r_user == e_user of r_ev, all pool events >= C4 (min 0.00 h); 3,250 rows (325 events)
  have zero U (no event or warm-up click before C4) and score 0. Standalone val AUC 0.79015 / 0.79342, within 0.7891 / 0.7929.
- Within Spearman: b14 vs r6_rg blend 0.878, vs rglgb 0.858; b9 0.897 / 0.875 (A1 0.992 / 0.939). Within vs A1 0.909 / 0.924.
- Residual over A1 (Gate.one, reproduces the bomb exactly): b14 +0.000289 [0.00035 0.00029 0.00021 0.00031] 4/4 g 0.10-0.11;
  b9 +0.000273 4/4; noise -0.000016. Over a1box: b14 +0.000200 [0.00025 0.00019 0.00013 0.00023] 4/4, g 0.085-0.095.
- fm_gate, r6_rg pool (base 0.81736; A1 `exporesid` alone +0.00024 [22 22 24 29]e-5; artefact ctrl +0.00004):
  exporesid + joint14 families +0.00046 [50 36 53 45]e-5 -> increment over A1 +0.00022 [28 14 29 16] 4/4, **net +0.00018**;
  exporesid + joint9 +0.00045 [48 35 50 45] -> +0.00021 4/4, net +0.00017;
  **one column a1joint14 = A1 + 0.105 cen(b14)** (`data/fm_a1joint14_va.npy`) +0.00056 [56 48 57 63] -> **+0.00032 [34 26 33 34] 4/4 over A1, net +0.00028**.
- fm_gate, box_auto_2 pool (base 0.81806; a1box alone +0.00007 [5 6 7 9]e-5):
  a1box + joint14 +0.00019 [25 13 24 15] -> +0.00012 4/4 over a1box, net +0.00008; a1box + joint9 +0.00018 [19 12 26 15] -> +0.00011 4/4, net +0.00007;
  **a1boxjoint14 = a1box + 0.0888 cen(b14)** (`data/fm_a1boxjoint14_va.npy`) +0.00027 [25 23 29 31] -> **+0.00020 [20 17 22 22] 4/4, net +0.00016**.
  Gate peaks 0.54-0.64 GB, 5-8 min each (`logs_feinmaster/gate_fb23_*.log`, driver `driver_fb23.sh`).
- Cohorts (A1 -> A1 + g cen(b14) cross-fit OOF; AUC / within): all 0.81766/0.80540 -> 0.81796/0.80593; new user (2,860 ev)
  0.74983/0.73134 -> 0.75008/0.73275; empty (552) 0.58012/0.56836 -> 0.58509/0.57019; h1-4 (5,894) 0.74905/0.73686 -> 0.74915/0.73842;
  delay48 (3,973) 0.79189/0.77702 -> 0.79242/0.77858. Gains everywhere, largest within on h1-4 / delay48 / new user.
- Caveat: the combo's g is the mean of the 4 fold-fitted g's (one scalar, flat 0.10-0.11), so it saw all val labels once; the
  family gates (no fitted g) give the same picture (+0.00017/+0.00018 net r6, +0.00007/+0.00008 box).
- Leak: U, V fit only on events/impressions/labels with ts < C4 plus history clicks h_ts < T0; every pool row is at/after C4; no
  pool-row slate or label enters the fit; labels only in the gate. Verdict: **FB2.3 DONE (pass)** -> QUEUE_A A2.

## A2 built (2 Nov 15:30-15:58, fm-builder): joint MAP b14 eval scores, two CSVs KEPT
- Eval fit `fm_a2_joint.py 14 2 ev` / `9 2 ev` (driver `logs_feinmaster/driver_a2.sh`): all 686,824 train events (< C7) with slates + clicks;
  warm-up = train histories h_ts < T0 (577,679 keys) + eval.npz histories (all 708,389 strictly before their eval event; 708,384 keys,
  pre-T0 345,376 of which 98.99% already in train warm-up; [T0, C7) 363,008 keys, **match to labelled train clicks 100.000%**, none >= C7)
  -> 3,489 new warm-up keys (pre-T0 clicks). Start V = sphfit `data/sphfit_c1737676800_k24_lw.npy` (C4; no C7 sphfit cache exists).
  Peaks b14 1.48 GB / 272 s, b9 1.46 GB / 348 s. Outputs `data/fm_joint_b14_ev.npy`, `data/fm_joint_b9_ev.npy` (eval.npz row order),
  U/V caches `data/fm_b2_joint_b{14,9}_ev_{U,V}.npy`.
- Sanity (`fm_a2_combine.py`, 0.36 GB): b14 eval sd 0.3605 / val 0.3611; zero rows 0.56% / 0.68%; eval users with no event/click 294 of
  52,939 (0.56%) vs val 325 of 47,909. Within-event Spearman vs r6_rg blend: b14 eval 0.866 vs val 0.878; b9 eval 0.891 vs val 0.896.
- Combos: eval.npz is 52,939 contiguous 10-row r_ev blocks (checked); cen by r_ev group == block cen (asserted). Val files reproduce
  exactly with g = 0.105 (a1joint14) and g = 0.08875 (a1boxjoint14, logged as 0.0888; eval uses 0.08875). `data/fm_a1joint14_ev.npy`,
  `data/fm_a1boxjoint14_ev.npy`; within Spearman vs A1 eval 0.9907 / val 0.9912.
- Gates (driver `driver_a2g.sh`): r6_rg a1joint14 **+0.00056 [56 48 57 63]e-5 4/4** (A1 alone +0.00024 -> +0.00032 over A1 file, net +0.00028),
  full-val Caruana {a1joint14 48} -> `submission_feinmaster_a1joint14.csv` (fmtcheck OK, Spearman vs exporesid CSV 0.9987), peak 0.53 GB.
  box_auto_2 a1boxjoint14 **+0.00027 [25 23 29 31]e-5 4/4** (a1box alone +0.00007 -> +0.00020, net +0.00016), peak 0.64 GB ->
  `submission_feinmaster_a1boxjoint14.csv` = rank(fm_a1boxjoint14_ev)/(n+1) in r_rowid order (fmtcheck OK, Spearman vs a1box CSV 0.9991).
- CAVEAT: g (0.105 / 0.08875) was chosen once on all val labels; the no-g family gates (+0.00018 net r6, +0.00008 net box over A1) are the
  conservative figures. The box file clears the +0.00015 CSV bar only on the g-fitted number.
- Leak: eval U, V use train events/impressions/labels (all < C7 <= every eval event) plus history clicks strictly before each eval event
  (prediction-time input; the [T0, C7) ones are exactly the labelled train clicks, deduped); eval slates and eval labels never enter the
  fit; val labels used only in the gates. Verdict: **A2 KEPT** (both CSVs).

## fm-bomb-3 iteration 3 (2 Nov 15:25-16:05, Fable, `diag/fm_b3_struct.py`, driver `driver_b3x1.sh`; QUEUE FB3.1-FB3.3): no bomb, all DEAD
Gated over A1 and over A1 + joint14 (`data/fm_a1joint14_va.npy`); noise -0.000022. Peaks 1.00-1.20 GB, 4-8 min each.
- FB3.1 taste drift (refit one side on days 0-1 vs 2-3): cross-half cos time split = random halves (items 0.795 vs 0.802 at 20-40 clicks,
  users 0.815 vs 0.816 at 16+); any drift <= ~0.006 cos.
- FB3.2 accidental-click mixture likelihood: eps 0.1 within 0.7856 (joint14 0.7891), -0.000002 over A1+joint14; eps 0.25 -0.000005.
- FB3.3 free item radius (temperature): norms run to the cap (global beta ~40), within 0.7837, -0.000004; item norm column -0.000009.
- Reading: the static uniform single-vector MNL on S^7 is correctly specified; the gap to the oracle is data volume. Leak: fit ts < C4 (+ history < T0).

## Bomb protocol close (2 Nov 16:05, coordinator)
- Three iterations done (FB1 replica estimator headroom <= 0.0005; FB2 joint MAP = A2, +0.00032 over A1 one column / +0.00022 family;
  FB3 specification checks null). No CANDIDATE BOMB. Loop result: A1 + A2 (`submission_feinmaster_a1joint14.csv` r6_rg base,
  `submission_feinmaster_a1boxjoint14.csv` box base), team note on main eaba298.
- Open for the team: A2 over the current team best (box_r7joint_refit, board 0.831780) is untested here (its val scores are on the box).

## A3: A2 over the team best box_r7joint_refit (2 Nov 16:43-17:02; JOB-feinmaster-2 on the box + local `diag/fm_a2_r7regate.py`, `driver_a2r7.sh`): KEPT, CANDIDATE CSV
- Box (JOB-feinmaster-2, box2): exported `pool_box_r7joint_refit.zip` (11 families, refit weights /48, in-sample val 0.81830, eval rank corr vs
  box_r7joint_refit.csv 1.00000). House gate: (d) control S +0.00004 4/4; (a) S+R+0.105J +0.00032 [33 26 33 36]e-5 4/4 (g* 0.100 same);
  (b) S+R alone +0.00009 4/4, J alone as a family +0.00013 4/4 (standalone 0.79177, rho 0.876); (c) honest residual J over S+R +0.00026 4/4,
  noise +0.00000. Wrote box2_r7joint_a2.csv on box-candidates.
- Local (pool in ~/fm_pool_r7; row orders asserted equal): residual over S: A1 terms alone +0.000001 (2/4), A2 fixed +0.000259 [29 35 19 21]e-5 4/4;
  J cross-fit over S+R +0.000257 [32 22 18 29]e-5 4/4 (g 0.095-0.105); noise -0.000016. fm_gate: a2r7 +0.00032 [33 26 33 36]e-5 4/4 (standalone
  0.81856, within Spearman vs blend 0.9914, vs rgxe 0.9481); a1r7 + j14 as families +0.00027 [29 21 28 28]e-5 4/4; a1r7 alone +0.00009 4/4;
  control r7blend +0.00004 [4 2 3 5]e-5 4/4 -> **A2 net +0.00028 (in-sample g), +0.00023 (no g)**. Peaks 0.51-0.56 GB.
- Over this set A1's exposure terms are absorbed (residual +0.000001; greedy net +0.00005): the gain is the joint MAP column.
- CSV `submission_feinmaster_a2r7.csv` = rank(fm_a2r7_ev)/(n+1), eval.npz order; fmtcheck OK; Spearman vs box_r7joint_refit.csv 0.99866, vs
  box2_r7joint_a2.csv 1.00000 (`tools/loop/fm_boxcsv_check.py`). Net < +0.0005: no team note.
- Fixes on the way: driver variable `G` clobbered fm_ramgate's state dir (renamed GT); fm_gate's Spearman ref hard-coded rglgb (refit set has rgxe;
  now rglgb else rgxe). Leak: R, J label-free; val labels only in gates; eval fit as in A2.

## A2 cohort breakdown (2 Nov 16:50, coordinator, `diag/fm_a2_cohorts.out`; row AUC / within-event AUC)
| cohort | r6_rg blend | +A1 | +A1+A2 | r7joint refit | +A1 | +A1+A2 |
|---|---|---|---|---|---|---|
| all | 0.81747 / 0.80516 | 0.81766 / 0.80540 | 0.81796 / 0.80592 | 0.81830 / 0.80582 | 0.81830 / 0.80600 | 0.81856 / 0.80614 |
| new user (2,860 ev) | 0.74939 / 0.73092 | 0.74983 / 0.73134 | 0.75008 / 0.73269 | 0.74954 / 0.73098 | 0.74973 / 0.72988 | 0.74999 / 0.73092 |
| empty (552) | 0.57775 / 0.55921 | 0.58012 / 0.56836 | 0.58491 / 0.57019 | 0.57358 / 0.55510 | 0.57458 / 0.56607 | 0.57898 / 0.56699 |
| h 1-4 (5,894) | 0.74870 / 0.73770 | 0.74905 / 0.73686 | 0.74916 / 0.73848 | 0.74959 / 0.73752 | 0.74963 / 0.73689 | 0.74977 / 0.73723 |
| delay >= 48 h (3,973) | 0.79190 / 0.77729 | 0.79189 / 0.77702 | 0.79240 / 0.77867 | 0.79202 / 0.77706 | 0.79181 / 0.77693 | 0.79237 / 0.77773 |
(box_auto_2 base in the .out.) A2's largest within gains: empty +0.0018 / new user +0.0014 / delay48 +0.0017 over A1 on r6_rg; on the refit set it
mostly recovers what A1 loses in new user / h 1-4.

## A2 honest g + A2b (2 Nov 16:45-17:20, coordinator; `diag/fm_a2_cvg.py`, `diag/fm_a2b_joint.py`, `diag/fm_a2b_avg.py`; drivers a2cvg, a2b1, a2b2)
- **(1) g cross-fitted inside fm_gate's folds** (g on the train half by AUC, Caruana on the train half, read the test half):
  r6_rg: A1 +0.00024; A2 in-sample g 0.105 +0.00056 [56 48 57 63]e-5; **A2 cross-fit g +0.00055 [55 48 56 61]e-5 4/4** (g 0.095/0.11/0.10/0.11);
  **honest increment over A1 +0.00031 [33 26 32 33]e-5 4/4**; in-sample optimism +0.00001. Net of the +0.00004 artefact: A1+A2 **+0.00051**.
  box_auto_2: a1box +0.00007; in-sample g 0.08875 +0.00027; **cross-fit +0.00027 [26 23 28 29]e-5 4/4** (g 0.085/0.09/0.08/0.095);
  honest increment over a1box +0.00020 4/4; optimism +0.00000. Peaks 0.22-0.28 GB, 9-15 min.
- **(2) A2b, cross-fit residual over A1** (same harness as FB2.3; noise -0.000016): beta 14 +0.000289 (reference, reproduced exactly through the
  seeded copy), beta 18 +0.000278 [35 28 19 29]e-5 (within 0.7876), beta 24 +0.000259 [34 26 17 27]e-5 (within 0.7864) -> beta 14 stays best.
  Restarts at beta 14 (start V = sphfit + 0.3 N(0,1), OUTER 2): seeds 1-4 +0.000206 / +0.000202 / +0.000209 / +0.000283 (within 0.7825-0.7838,
  rho vs seed 0 0.958); **average of 5 (seed 0 + 4) +0.000294, minus A2 +0.000004 [37 -18 33 -35]e-6 (2/4): FAIL** the +0.00005 (3/4) bar;
  fixed g 0.105 diff +0.000005. No JOB-feinmaster-2 follow-up. Peaks 1.24-1.27 GB, 156-215 s per fit.
- Leak: as A2 (fits on ts < C4 + history < T0; scores label-free; labels only in the gates).

## A2 reusable family published (2 Nov 17:45, coordinator; main 42361fb)
- `agent-exchange/2026-11-02_nihal-to-adarsh_a2-family.zip` (37.8 MB, sha256 f77df317a2ae3b2d93cb8a82a7900eeef047d74343d2f99d8bf93dcec82a2faa):
  `a2family/{va,ev}_a2terms.npy` (= A1 terms + 0.105 cen(joint b14)), parts `{va,ev}_a1terms`, `{va,ev}_j14cen`, `va_rowidx`, `ev_rowid`
  (pool_r6_rg order), RECIPE.txt, SHA256SUMS. Recipe: s = probit(rank(base blend)) + a2terms. Checks: a2terms event means <= 1.2e-8;
  probit(rank(r7joint refit)) + va_a2terms == fm_a2r7_va (max |d| 8.9e-16). README row on main.
- Next (Nihal 2 Nov): F6 far split for A1/A2 (fm-executor, running), then one discoverer round 6 limited to joint-MAP-adjacent ideas; no further rounds.

## F6 far split for A1 / A2 (2 Nov 17:37-18:40, fm-executor; `fm_f6_scores.py`, `fm_f6_gate.py`; drivers `driver_f6a.sh` (C1 log-FT + lsphfit), `driver_f6e.sh` (scores C4, C1, gate); logs `logs_feinmaster/f6_lft_k24_d1.log`, `f6_lsph_k24_d1.log`, `fm_f6_scores_c{4,1}.log`, `fm_f6_gate.log` = `diag/fm_f6_gate.out`): A2 TIME-ROBUST
- **Design.** Same code at both cutoffs. Targets = each user's first train event with e_ts >= C (C1 = T0 + 1 d: 52,359 events, delays 0-144 h;
  C4: 47,928 events). Base = probit(rank(u.v)), v = lsphfit sphere vectors fitted at that cutoff (`data/sphfit_c1737417600_k24_lw.npy` new,
  K_SVD 24, FT_LOGW 0.3, FT_EPOCHS 16; C4 file reused), u = mean of v over the user's clicks before C + warm-up clicks h_ts < T0.
  A1 = base + 0.03 cen(ex_cos old) + 0.02 cen(B - old); A2 = A1 + 0.105 cen(j14), j14 = joint MAP beta 14 OUTER 2 refitted on events ts < C +
  warm-up clicks from the sphfit-at-C start. No coefficient refitted at either cutoff.
- **Checks at C4.** My target rule gives 47,928 events, the pool 47,909: all 47,909 pool events are mine; the 19 extra are users whose first
  post-C4 event is tied in time with a second event (31 tied users in all; the pool keeps 12 of them, with the lower event index as here, and drops 19 by a
  rule I could not identify). C4 is therefore read on the pool rows in `va_rowidx` order (same folds as earlier gates); C1 keeps its 28 tied users
  (lower index). A1 terms reproduce `data/fm_exporesid_va.npy` (max abs diff 1.6e-8); j14 reproduces `data/fm_joint_b14_va.npy` (corr 1.00000000,
  max abs diff 2.5e-5, within 0.78912 both). [T0, C) target history entries already base impressions: 100% at both cutoffs (61,418 at C1).
- **Base standalone (global / within):** C4 0.78756 / 0.79306; C1 0.76101 / 0.76589 (C1 sphfit sees 62k pre-cutoff clicks + 578k warm-up clicks;
  1,195 C1 target events have no click at all and score u.v = 0). j14 alone: C4 0.79015 / 0.78912, C1 0.76831 / 0.76765.
- **Gates (fm_d3_common.Gate folds, 4 user folds, gains in AUC over the u.v base; NOTE: the base is a single sphere model, about 0.03 below the pool blend,
  so absolute gains are about 10x the pool gains; the ratio is the quantity of interest):**
  | gate | C4 standard | C1 far | C1/C4 |
  |---|---|---|---|
  | (a) A1 fixed over base | +0.002084 [2016 2211 2067 2043]e-6 4/4 | +0.001656 [1652 1557 1793 1622]e-6 4/4 | 0.79 |
  | (b) A2 fixed over base | +0.004969 [4939 5016 5036 4886]e-6 4/4 | +0.004320 [4348 4170 4478 4283]e-6 4/4 | **0.87** |
  | (b-a) A2 fixed over A1 | +0.002885 [2923 2805 2969 2843]e-6 4/4 | +0.002664 [2696 2613 2685 2661]e-6 4/4 | 0.92 |
  | (c) cen(j14) g cross-fit over A1 | +0.006292 4/4, g 0.32 (grid edge) | +0.006030 4/4, g 0.32 (grid edge) | 0.96 |
  | (d) noise over A1 | -0.000019 (2/4) | -0.000013 (0/4) | - |
  (c)'s g sits at the Gate grid's upper edge (0.30 + 0.02) at both cutoffs: over this weaker base j14 wants a larger weight than 0.105, so (c) is a lower bound.
- **Far split by delay (within AUC ± bootstrap SE, 200 event resamples; n = 1-click events), base / A1 / A2:** 0-12 h (11,674) 0.7862 / 0.7879 / 0.7886;
  12-24 (10,657) 0.7720 / 0.7743 / 0.7752; 24-48 (5,722) 0.7531 / 0.7555 / 0.7556; 48-72 (2,484) 0.7382 / 0.7402 / 0.7410; 72-96 (1,406) 0.7200±0.0070 /
  0.7224 / 0.7224; 96-120 (875) 0.7037±0.0104 / 0.7054 / 0.7068; 120-144 (565) 0.6923±0.0114 / 0.7007 / 0.7029. Paired within gain A2 - base: +0.00239±0.00040,
  +0.00316±0.00048, +0.00249±0.00075, +0.00273±0.00125, +0.00237±0.00199, +0.00305±0.00259, +0.01052±0.00492 (all > 0). The base itself loses 0.094 within AUC
  from 0-12 h to 120-144 h (vectors fitted at C age); A1 / A2 gains do not.
- **Gain (b) by delay, row AUC (A2 - base) ± bootstrap SE:** 0-12 h +0.00456±0.00012, 12-24 +0.00427±0.00012, 24-48 +0.00435±0.00016, 48-72 +0.00369±0.00023,
  72-96 +0.00346±0.00034, 96-120 +0.00313±0.00050, 120-144 +0.00385±0.00079; **< 72 h +0.00438±0.00007, >= 72 h +0.00341±0.00026 (z +13.2; ratio 0.78)**;
  within (b) < 72 h +0.00271±0.00028, >= 72 h +0.00420±0.00163. (a) by the same groups: +0.00169±0.00005 / +0.00142±0.00019.
  Standard split for comparison, row (b): 0-24 h +0.00501±0.00010, 24-72 h +0.00477±0.00015; 48-72 h +0.00454±0.00027.
- **Cohorts (row AUC / within AUC), base -> +A1 -> +A2.** C4: all 0.78756/0.79306 -> 0.78965/0.79567 -> 0.79253/0.79652; new user (2,860) 0.72124/0.71920 ->
  0.72330/0.72488 -> 0.72508/0.72445; empty (552) 0.50000/0.50000 -> 0.55533/0.56607 -> 0.56605/0.57430; h 1-4 (5,894) 0.72158/0.72486 -> 0.72330/0.72634 ->
  0.72489/0.72690; delay48 (3,973) 0.76316/0.76451 -> 0.76492/0.76859 -> 0.76770/0.76931.
  C1: all 0.76101/0.76589 -> 0.76267/0.76806 -> 0.76533/0.76872; new user (17,744) 0.73216/0.73432 -> 0.73354/0.73690 -> 0.73589/0.73738; empty (1,195)
  0.50000/0.50000 -> 0.52431/0.52593 -> 0.52115/0.52452; h 1-4 (9,840) 0.70698/0.71035 -> 0.70816/0.71106 -> 0.70981/0.71152; delay48 (8,360) 0.72233/0.72290 ->
  0.72370/0.72560 -> 0.72587/0.72641; delay72 (4,440) 0.71070/0.70951 -> 0.71212/0.71285 -> 0.71411/0.71371.
  Only regression: empty history on C1, A2 vs A1 -0.0032 row / -0.0014 within (1,195 events, users with no click before C1: j14 is 0 for them,
  so cen(j14) adds only noise from the item side; A1's gain on them holds). On C4 A2 helps empty users (+0.0107 row).
- **Peaks (fm_peak.py):** build_ft C1 1.11 GB / 59 s; lsphfit C1 1.29 GB / 60 s; scores C4 1.50 GB / 285 s; scores C1 1.04 GB / 66 s; gate 0.24 GB / 303 s.
- **Leak:** every feature uses only data before the split's cutoff C: base impressions ts < C, labels (clicks) ts < C for u, sphfit and the joint fit,
  warm-up clicks h_ts < T0, plus each target row's own slate and its history entries h_ts < T0 (target histories contain no entry >= C, asserted; [T0, C)
  entries are base impressions, checked 100%). lsphfit's click log (pipeline.build_click_log) also holds eval-history clicks with ts < C: pre-cutoff,
  not target labels. All coefficients (0.03, 0.02, 0.105) are fixed from the C4 val work and not refitted; target labels are only read for AUCs.
  (The C1 read of fixed coefficients chosen on C4 targets is not a leak for C1: C1 targets include C4-window events, but no C1 score uses them.)
- **Run notes:** the first C4 scores run (driver_f6b, 19 extra events) and a tie-dropping variant (driver_f6d, stopped by me mid-run) were superseded by
  driver_f6e; driver_f6c was stopped by me before it launched anything.
- **Verdict: A2 TIME-ROBUST.** Far-split gain (b) +0.00432 = 87% of the standard-split +0.00497 (>= 50%), 4/4 folds; no delay bin >= 72 h below 0
  (smallest row (b) +0.00313±0.00050 at 96-120 h; >= 72 h pooled +0.00341±0.00026). A1 keeps 79% and A2's increment over A1 92%.

## Discoverer round 6, the last (2 Nov 19:45-20:20, Fable, `diag/fm_d6_*`, drivers d6a, d6c; QUEUE F21-F23): all DEAD over A1 + A2
Gate: s0 = fm_a1joint14_va (A1 + 0.105 cen(j14)), Gate.one 4 user folds; noise -0.000022 / -0.000010. Refit noise of the joint fit itself ~ +-0.00004
(identical-settings refit as a replace-column test +0.000021 3/4).
- F21 exposure term inside the joint MNL utility: fitted a = 0.013 nats/sd; new u.v corr 1.0000 with j14; -0.000002 (0/4); full utility -0.000002;
  A1-style ex_cos alone +0.000031 (4/4) < bar.
- F22 outside option inside the likelihood: c per time bucket (Newton step clamped +-0.5) c ~ 7.1 flat (spread 0.04), -0.000002 (0/4) and a worse U
  (+0.000217 over A1 vs +0.000289 at c = 3.5); per-user c_u (lambda 2, sd 0.80) -0.000003 (0/4); MNL log p uncentred +0.000011 (4/4) < bar.
  First cfit run diverged (c -> 1e10) and was killed by the restart; rerun fixed.
- F23 per-cohort fits (new / light users): best beta 9 on h1-4 +0.000020 (3/4, folds -7e-5..+7e-5); per-cohort A2 weight <= +0.000009; exposure-based
  U prior -0.000005 (0.1) / -0.000008 (0.5) (prior direction mean cos to U 0.06).
- Reading: A2 as built (c = 3.5, beta 14, no prior) is the local optimum of the joint-MAP family. Peaks 0.64-1.91 GB, 3-8 min. Leak: fits ts < C4 +
  history < T0; own slate for exposure; labels only in the gates.

## Loop close (2 Nov 20:20, coordinator): no further rounds (Nihal). Idle on the heartbeat.
- Results: A1 (+0.00020 net over r6_rg), A2 (+0.00051 net over r6_rg with g cross-fitted; +0.00028 net over box_r7joint_refit; time-robust, far split
  0.87x), A2 family on main (42361fb). Candidate CSVs (none uploaded): submission_feinmaster_a2r7.csv (== box2_r7joint_a2.csv, over the team best),
  submission_feinmaster_a1joint14.csv, submission_feinmaster_a1boxjoint14.csv, submission_feinmaster_a1box.csv, submission_feinmaster_exporesid.csv.

## Nihal 2 Nov ~20:50: upload note, team-best watch, A2 seed stability
- (A) Note to Adarsh on main 0f1ea0a: `agent-exchange/2026-11-02_nihal-to-adarsh_upload-a2r7.md` (+ README row): upload box2_r7joint_a2.csv
  (net +0.00028 4/4 over box_r7joint_refit, expected board ~0.8320-0.8321); include the A2 family (42361fb) in the final greedy.
- (B) Watch, first check 20:55: board (leaderboard/live.md 18:48) Learn2RecSmartly **#18 at 0.832010** (since the 17:33 fetch; 0.831782 at 15:45,
  0.831780 before). New box-candidates since the refit: box_best_2nov.csv (15:31), box2_a2_combo1.csv (17:33), box2_a2_combo2b.csv (18:41), no notes
  on main or the release. Rank corr: best_2nov vs refit 0.99985 (the 0.831782 file, A2-free); combo1 / combo2b vs box2_r7joint_a2 0.99964 /
  0.99954 (vs refit 0.99828 / 0.99812): both already contain A2. 0.832010 = +0.00023 over 0.831780, in line with A2's net +0.00028, so the
  current best is an A2 file (which one is not recorded on main). No A2-free new base -> no BOX_JOBS request. Heartbeat (job 259ad25b) carries
  the watch until the deadline.
- (C) A2 seed stability: driver_a2s (4 seeds, start V = sphfit + 0.1 N) -> driver_a2sg (fm_gate over the r7joint refit pool per seed + average).
- (C) result (21:14, `diag/fm_a2s_build.py`, drivers a2s / a2sg, gates `gate_a2s_*.log`): joint MAP b14 OUTER 2, s0 = sphfit start (A2), s1-s4 =
  sphfit + 0.1 N; each as S + R + 0.105 cen(j) over the box_r7joint_refit pool, fm_gate net of the control [4 2 3 5]e-5:
  s0 +0.00028 [29 24 30 31]e-5, s1 +0.00028 [28 24 30 29], s2 +0.00028 [29 25 31 29], s3 +0.00028 [27 25 28 30], s4 +0.00030 [31 26 30 33], all 4/4;
  **spread over 5 fits: min +0.00028, median +0.00028, max +0.00030, sd 0.00001.** Over A1 (residual): +0.000278..+0.000314; rank corr vs s0 0.994.
  Average of 5: net +0.00029 4/4; minus A2 +0.000005 [1 1 1 -1]e-5 (3/4) -> FAIL the +0.00005 bar: no new CSV. Fits 1.25 GB / ~4 min; gates 0.6 GB.
- (D) 2 Nov ~21:20: note to Adarsh on main f3441f9 (`agent-exchange/2026-11-02_nihal-to-adarsh_final-greedy-a2.md` + README row): re-run the final team greedy with the A2 family (42361fb) as a pool family alongside the kept riders (incl. B18) instead of A2 at fixed g 0.105 on box_r7joint_refit; keep the A2 file (board 0.832010) as fallback.
- Watch 21:58: new box-candidates file box2_a2_combo3.csv (21:51, no note on main); rank corr vs box2_r7joint_a2 0.99953, vs combo2b 0.99993, vs refit 0.99814 -> already contains A2; board unchanged #18 0.832010. No BOX_JOBS request.
- Watch 22:18: new box2_a2_combo4.csv (22:18); rank corr vs box2_r7joint_a2 0.99950, vs combo3 0.99996, vs refit 0.99813 -> contains A2; board unchanged #18 0.832010. No BOX_JOBS request.
- Watch 22:58: board Learn2RecSmartly #18 0.832010 -> **0.832088** (+0.000078; leaderboard fetches 22:43 / 22:58). New box2_a2_combo6.csv (22:41): rank corr vs box2_r7joint_a2 0.99941, vs combo4 0.99994, vs refit 0.99803 -> contains A2. The new best is an A2 combo (which file is not recorded on main). No A2-free new base, no BOX_JOBS request.
- Gate request 2 Nov ~23:05 (Nihal): box2_a2_combo4 vs box2_r7joint_a2 with fm_gate. NOT RUN: both are eval-only CSVs (529,390 eval rows, no labels); fm_gate needs val scores in pool va_rowidx order. No combo4 val scores or recipe on box-results / box-candidates / BOX_JOBS (main checked 23:05). Label-free only: rank corr combo4 vs box2_r7joint_a2 0.99950, vs combo3 0.99996, vs refit 0.99813. Needs combo4's va scores (or its recipe) from the box.
- JOB-feinmaster-3 posted on main 3e51460 (Nihal 23:20): combo4 / combo6 val scores (pool va_rowidx order) or a box house gate vs box2_r7joint_a2, and which file scored 0.832088. Local gate staged: QUEUE_A A4 WAITING, logs_feinmaster/driver_c46.sh.

## A4: box2_a2_combo4 / combo6 vs box2_r7joint_a2 (2 Nov 23:19-23:25, coordinator; JOB-feinmaster-3 box2 export box2_a2_combos_va.zip; driver_c46, logs gate_c46_*.log)
- Inputs: box val scores (pool va_rowidx order, asserted; box a2_va vs local fm_a2r7_va corr 0.99999994, max |d| 0.15). IN-SAMPLE (Caruana-48 weights
  fit on all val): a2 0.81856, combo4 0.81879, combo6 0.81880. Each = probit(rank(blend)) + R + 0.105 J on its own base (combo bases add box2_l15_l14hg6
  (J21 G6) 10/48, box2_j18g6x 5-6, box4/box5 MNL+G6, rgxe 9).
- fm_gate, base = box_r7joint_refit pool, same folds: a2 +0.00032 [33 26 33 36]e-5; combo4 +0.00055 [58 45 54 62]e-5 (standalone 0.81879, Spearman vs
  blend 0.9885); combo6 +0.00056 [61 47 55 63]e-5 (0.81880, 0.9878). **combo4 - a2 +0.00023 [25 19 21 26]e-5 4/4; combo6 - a2 +0.00024
  [28 21 22 27]e-5 4/4** -> keep PASS, CSV bar PASS, team-note bar (+0.0005) not reached.
- Box honest numbers (both sets refit by Caruana on each train half, scored on the test half): combo4 - a2 +0.00024 [28 21 22 27]e-5, combo6 - a2
  +0.00026 [29 20 23 31]e-5, combo3 +0.00024, all 4/4. Local (in-sample weights) and honest agree within 0.00002.
- Board: 0.832010 = box2_r7joint_a2.csv (box laptop note 17:40); 0.832088 file unknown to box2 (Luka uploads). combo4/combo6 expected about
  +0.00023..0.00026 over 0.832010 at 1:1 carry, i.e. ~0.83224-0.83227.
- CSVs: the box files box2_a2_combo4.csv / box2_a2_combo6.csv on box-candidates (eval rebuilt exactly from the same weights, box2); no local copy.
- Watch 23:58: board **0.832191** (#18; #15 0.832601, gap +0.000410). BOX_JOBS 125fd64 (laptop for Luka): box2_r7joint_a2 = 0.832010; box2_a2_combo2b = 0.832088 (+0.000078 vs a2, 0.4x of honest +0.00020); **box2_a2_combo6 = 0.832191** (+0.000181 vs a2, 0.70x of honest +0.00026; our fm_gate +0.00024); combo3/combo4 not uploaded. Current best contains A2: no BOX_JOBS request.

## 3 Nov morning catch-up + discovery round 7 start (coordinator, 10:45)
- Board (leaderboard/live.md 09:48): Learn2RecSmartly **#18 0.832342** (= box2_a2_combo8; combo9 0.832334, combo10bag4 0.832311); #15 0.832727 (gap 0.000385).
  Per laptop 06:53 these are within public noise (SE ~0.0001). Pick rule (box3 carry audit): inverse-variance of honest-0.00003 and public;
  combo10bag4 E[private vs a2] +0.00043. Since then combo13 (R18 swaps: box3_i2c_r18gb1_g6, box5_r18_k20g6, box6_j26k24r18) honest vs a2 +0.00060 4/4,
  +0.00010/+0.00011 over combo10bag4 on every fold (box2 10:29); shippable build in progress (evals ~10:45-11:25). R25 vectors (another -0.00276 NLL) being tried.
- G6 holds at day 6 on two lineages (K24 +0.00012 3/4, K20 +0.00010 4/4). J26 K24 all-blocks MNL net PASS +0.00026 4/4 (box4). Magpie error audit:
  no cohort-level miscalibration; excess loss in h_len 0-4 users and rare items. J28 (G6u) FAIL, J29 (clicker centroids) FAIL.
- Round 7 discoverer spawned (Nihal): base combo6 (~/fm_combo_va/combo6_va.npy); second reading over combo10bag4 (box2_combo10bag4_va.npy from box-results).

## F24 gated (fm-executor, 3 Nov 11:05-11:30; `diag/fm_f24_gate.py` -> `fm_f24_gate.out`, driver_f24a, peak 0.42 GB, 709 s)
- Column zc = std(log mean_k p_k) over the 3 cached fm_d7_bayes runs (run-to-run corr of log p 0.995-0.996; corr with mean_k std(log p_k) 0.9998;
  standalone AUC 0.79109; Spearman vs base +0.896). Residual = base + g*zc on the probit-offset blend scale; fm_d3_common.Gate.one (4 folds, seed 0;
  val has one event per user, so event folds = user folds).
- Seed-0 folds, cross-fitted g / fixed g 0.07:
  - combo6 (0.81880): **+0.000090 [9 4 9 13]e-5 4/4** (g 0.07-0.08) / +0.000091 4/4.
  - combo10bag4 (0.81903): **+0.000085 [10 4 8 12]e-5 4/4** / +0.000087 4/4.
  - combo8 (0.81888; box-results, Rva == pool va_rowidx checked): **+0.000090 4/4** / +0.000092 4/4.
  - Fixed g 0.05 / 0.09 over combo6: +0.000083 / +0.000088 (flat optimum).
  - Single runs over combo6: +0.000085 / +0.000089 / +0.000081 (reproduces the discoverer).
  - Noise controls: global x3 -0.000026..+0.000003, within -0.000004.
- Fold-draw robustness (cross-fitted): seed 1 +0.000079..+0.000084 (3-4/4); seed 2 +0.000088..+0.000091 (4/4). A 4th random draw (by user id)
  gives +0.000064..+0.000066 at only **2/4** ([15 -3 19 -6]e-5); fixed 0.07 there +0.000086..+0.000091 (2/4). The mean holds at about +0.00008-9,
  but the per-fold SE is about 1e-4, so the 4/4 count is partly fold luck.
- Cohorts (base -> +0.07 zc, AUC / within):
  - combo6:
    - new_user 0.75021/0.73116 -> 0.75007/0.73165.
    - empty 0.58075/0.56744 -> 0.58092/0.56927.
    - h1_4 0.75035/0.73745 -> 0.75018/0.73786.
    - delay48 0.79268/0.77764 -> 0.79293/0.77738.
  - The other two bases show the same pattern. The gain is cross-event placement of mid/heavy users, not the weak cohorts: cohort AUC -0.00015
    in new_user / h1_4.
- Time robustness: skipped. The F6 far-split caches (data/fm_f6_c1.npz) hold only scores, not the C1 joint U/V, so the harness can't be reused directly.
- Eval side built (`diag/fm_f24_ev.py`, driver_f24b, peak 2.28 GB, 44 s): `data/fm_f24_ev.npy` (eval.npz order, standardised) and `data/fm_f24_va.npy`
  (pool order). Raw log p sd eval 4.654 vs val 4.662, quantiles match within 0.05, QQ Spearman 1.0000.
- Verdict: **keep PASS** over all three bases. Alone it is below the CSV bar (+0.00015), so no CSV was written. It goes to QUEUE_A as A5, to ride the next
  combo or team greedy at g 0.07.
- Leak: the val posterior uses only events e_ts < C4 (labels + slates) and history clicks h_ts < T0. Val labels enter only AUCs and the cross-fitted g.
  Eval: train events (< C7 <= every eval event) plus eval history clicks strictly before each eval event; no eval labels.
- A5/F24 posted (Nihal 3 Nov): note main d444da4 `agent-exchange/2026-11-03_nihal-to-box2-adarsh_f24-column.md` + README row; release box-results assets fm_f24_va.npy (pool va_rowidx order), fm_f24_ev.npy (eval.npz order), fm_f24_ev_evrowid.npy (pool ev_rowid order), standardised float32. Ask: include in combo13's greedy (base + 0.07 f24) or gate on the box.
- Watch 13:18: new box2_a2_combo13.csv (13:14; laptop verified md5 ff5b6e71, Spearman vs combo10bag4 0.99964; A2-form, built on combo10bag4 + R18 swaps, honest +0.00060 vs a2) -> contains A2, no BOX_JOBS request. Laptop 13:00: ship combo13 only; combo14 waits for NEW information. F24 (A5) not yet mentioned in box/MESSAGES.md.
- Watch 14:38: new box2_a2_combo13s.csv (14:22): Spearman vs combo13 0.99998, vs box2_r7joint_a2 0.99853, vs refit 0.99705 -> contains A2. Laptop 14:27: combo13s cleared for Luka's upload (md5 7ef8506e; R63 combo13s - combo13 +0.00000), fallback combo13. No BOX_JOBS request. F24 still not picked up.

## 4 Nov (final day) catch-up, coordinator 11:10
- Board (10:38 fetch): Learn2RecSmartly **#16 0.832783** (= P5); #15 SSS 0.832804 (gap 0.000021). Private ranking uses our BEST-PUBLIC submission
  (Luka 07:20, portal marks 'Best'), so upload order doesn't matter and any upload can become the counted file.
- P7 (noswap) / P8 (fallback probe) prepared 04:33 (ship sheet box/final/SHIPSHEET_P7_P8.md); P8 = P7 + (0.085 jb015bu03 - 0.07 f24 ...) per butch 04:49:
  **F24 (fm_f24) is in the shipped offset stack.** P9 = P7 + 0.4 x box4 L1 rider: public 0.832744 = -0.000039 vs P5 (08:00, below the 0.83280
  transfer-failure line). R157 true-swap FAIL (05:26). R84d PLR E2 FAIL (09:59). J6 clbu045n8 as P5 + 0.025 col +0.000021 (P helps 0.90).
- R170 two-origin weight fit (C3 + C4, average of both origins' AUCs; pre-registered by lee/jules/hattori): box3_f24_c3 (01f4dd4a, Nihal's estimator
  verbatim at C3, audited PASS by mia 10:44), box6_r84s4_c3, W6b at C3 delivered; 9 K24-pool members keep C4 weights (no faithful C3 rebuild).
- Heartbeat replaced (job 3cc7bf0d, 17/37/57) with the final-pick watch: report the FINAL PICK file + `~/fm_final_pick.sh <file>.csv`; never upload.

## Round 8 start (Nihal 4 Nov 11:20 UTC: 'need +0.0001 on the board'), coordinator 11:28
- Base = P5 (board 0.832783): val side box2_PROBE_P5_va.npy from box-results in ~/fm_p5 (pool va_rowidx order; AUC vs pool y 0.81935 = posted in-sample).
  P5 = 19-member bag-16 + 0.07 fm_f24 + 0.02 box3_r102 + r95 split + 0.034 wolf_w6b. P9 (P5 + gA5/tb14max/limpctr/anti10c/cdm + 0.4 L1 rider,
  honest val +0.00025) public 0.832744 = -0.000039 vs P5: val-only offset gains have not carried.
- Spawned: fm-discoverer round 8 (F27+, Fable) and fm-bomb-4 (fresh-eyes Fable, DGP/horizon/eval-composition brief), in parallel, each job < 4 GB.
  Both must show a time-robustness read (early/late val halves or a second origin). Timebox: items by 15:00 UTC; executor gate + eval build + upload
  to box-results by ~18:00 UTC; ask Nihal before any note to main.
- Realistic read: target +0.00015-0.00025 honest over P5; the team's own offset stack (P7/P9) found +0.00025 val that did not carry.
- fm-bomb-4 (11:54): FB4.1 horizon / event-composition corrections over P5 DEAD (best dev^2 +0.000009 3/4 but early -0.000025 / late +0.000023); FB4.2 sampler re-show of clicked items DEAD (13 label-free columns <= +0.000000; noise +0.000005). Its warning 'rows not grouped by event' is a FALSE ALARM: checked 11:58, eval.npz 52,939 runs = 52,939 events, train.npz 686,824 = 686,824, every 10-row block uniform (1.0), pool va rows too; A1/A2/F24 eval columns are fine.
- Round 8 batch 2 (discoverer, done ~12:35): F31 item-side predictive over P5 -0.000002 (0/4); F32 per-user beta_u + outside option -0.000003 (2/4);
  F33 consideration-set MNL: plain MNL best (NLL +0.00000); F34 F24 posterior at NLL-optimal beta 8 / c 4.0: standalone 0.79906 (f24 0.79109) but ADD
  -0.000008 (1/4), swap for f24 -0.000004. Side read: f24 inside P5 is positive in both halves (early +0.000033 / late +0.000103).
  **Round 8 close: 8 items + 2 bomb items, all DEAD over P5; nothing to build or hand over.** Realistic read: no +0.0001 from new columns today.
- 12:45 (Nihal 'one more try'): fm-bomb-5 spawned over P5 (slate cross-item interactions / item temporal dynamics / P5 residuals by slate composition); items by 14:30, gate + eval build + box-results upload by ~17:00. Team: P10 (P5 + 0.025 J6) public -0.000048 vs P5; butch 12:33: three post-P5 losses (P6 -16, P9 -39, P10 -48e-6) = the adds don't help on eval.
- fm-bomb-5 (13:13): FB5.1 DEAD: 44 slate-composition residual columns over P5, best top2 x nstrong +0.000019 (3/4; early +0.000030 / late +0.000013), noise -0.000011..+0.000010; substitution/IIA (cdm saturated, PCL/GPS DEAD) and item momentum (R92 DEAD) already covered by the team. **Round 8 + bomb-5 close: 11 items, none OPEN; nothing to hand over.**
- Watch 13:19: board #16 0.832783; #15 rose to 0.832845 (gap 0.000062). Team F24 work, done in-house (no request to loop-feinmaster): R175 (vincent 13:06) tests subtracting P5's offsets (incl. 0.07 f24); f24n (fable-A 'Tyler', box1 claimed 13:18) = our f24 with a mixed-logit taste-noise term SIG in {0, .15, .25, .35} on box1's copy of the f24 harness, va then d6. R174 (per-user-group blends) DEAD.
- Watch 13:39: f24n DEAD (box1 registered read: n02 swap vs shipped fm_f24 -0.0000116, P 0.12; paired n02-n0 -0.0000132, P 0.097): the shipped F24 stays. Board #16 0.832783, #15 0.832845. No pick.
- **FINAL PICK (22:16 UTC, Marsellus 'STAND DOWN')**: STACK-2 = box4_STACK2.csv (md5 cb2200b1) on box-candidates (20:28): B + gated J40d/J26 F2 swap + SRS10c@0.015; E[public] ~ +20 +- 16e-6 over B+L22 (~0.832934). Board 22:35: #17 0.832914, #15 0.833103. Told Nihal 22:43: ~/fm_final_pick.sh box4_STACK2.csv. Luka uploads per team; Nihal uploads himself.
- Watch 22:59-23:19: board #17 0.832926 (+0.000012 vs 0.832914, consistent with STACK-2 uploaded; expected ~0.832934); #15 0.833103. No new messages after 22:26; pick unchanged (box4_STACK2.csv cb2200b1).
- Watch 23:39: board #17 **0.832955** (+0.000029 vs 0.832926; 23:35 fetch), #15 0.833103 (gap 0.000148). Pick unchanged (box4_STACK2.csv cb2200b1); only post-deadline record uploads in MESSAGES (box2 R172b d6 arm, 23:27).
- Deadline check 23:59: board #17 0.832955 (23:50 fetch), #15 0.833103. Final pick stayed box4_STACK2.csv (cb2200b1). Private ranking uses the best-public submission.
