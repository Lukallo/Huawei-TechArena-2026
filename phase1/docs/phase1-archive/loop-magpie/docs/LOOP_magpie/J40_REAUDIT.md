# J40 re-audit, magpie half (3 Nov 2026, read-only): dead ideas on magpie's L/B lists and Adarsh's Q/H/A/R lists

Scope (box/QUEUE.md J40, coordinator's split): (1) docs/LOOP_magpie/{RESULTS,QUEUE,BIGSTEP,CYCLE*}.md + magpie lines in
`origin/main:docs/LOOP_CLAIMS.md` + JOB-magpie-* lines in `origin/main:agent-exchange/BOX_JOBS.md`; (2) Adarsh's
`origin/adarsh-p-p-pushed-that:docs/R5_LOOP/{RESULTS,QUEUE,QUEUE_A}.md`. box3 covers box/RESULTS.md, gate_log, wasabi,
feinmaster (A1 `oo` e48, W5, F-items are NOT re-audited here). No compute was run; every number is quoted from the record.

Target: a residual over **combo9** (val 0.81893, honest +0.00039 vs a2, board combo8 0.832342) worth >= +0.0003 at
within-event rho <= 0.95. combo9 = a2 set + J18g6 + J21 head (l15_l14hg6xm) + G6 MNL nets + J26 all-blocks MNL nets
(K24/K16/K20) + rgxg6 (replacing rgxe) + rggen; refit /48: rgxg6 9, box5_j26k16a 8, box4_j26a 7, J21 head 6, tsfx16g 3.

**Headline.** On these two lists almost nothing with a strong prior died by a cheap proxy. The magpie L/B line was run
on the box with full families and real house gates from the start (L2-L29, B1-B3, B9, B17 are all (g)); Adarsh's Q line
died mostly by (a) GBDT/clogit residuals over the tsfx24g bag and (d) twin ceilings, but the items that died that way
mostly had weak priors as well. Five items are worth a real re-test, and only ONE (Q49, never run, Adarsh's) has a
plausible reach of +0.0003; the other four are +0.0000..+0.00012 class, honest P(>= +0.0001) 0.2-0.3 each.

**Coordination with box3's half** (`origin/claude-dev:research_notes/2026-11-03_box3_reaudit.md`, read 3 Nov): J40a
J26c over combo9 DEAD (+0.00002 4/4, rho 0.975); J40b = A1/B3 `oo` fine-tune vectors in a no-backbone family + G6
(box4); J40c = delay>=48 h / eval-delay-weighted target populations as added families (box3); J40d = J29 clicker
centroids + full 50k EASE/RP3beta (box5); box3 rank-5 riders for any rebuild = W6 k^0.5 duplicate weight, **W1
exposure-aware sphfit** (light global +0.00014), **F9 recency-exposure profile cos_rec96**. Consequences here: B3/`oo`
and J26c are not re-proposed; my Q35 exposure-offset sphfit arm IS box3's W1 rider (kept inside the rank-2 bundle only
as the arm that gives it a proper same-recipe control, drop it if J40b/J40c already attach W1); Q32/Q33 is the same
object as F9 and is demoted from a job to a rider on box3's rebuilds; NB+cc's `cc` half is inside J40d, so NB+cc rides
on J40d (NB columns added to box5's J29 arm) instead of a separate job.

## 1. Kill types

(a) linear/logistic/GBDT residual or within-AUC proxy only, never a production family; (b) laptop subsample / 30 %-user
frame; (c) single seed or <= 100-round smoke; (d) twin verdict (early twins = popularity-only sampler; v3 twin is
0.016 easier than real, R5 round 7); (e) gated vs a pool from before exposure / G6 / J26 (kept set changed a lot);
(f) correlation-only or binormal estimate; (g) full family vs a modern pool, or a diagnostic whose premise is decisive
(stays dead). RETEST = worth a real build now; DEAD = stays dead; NEVER RUN = not killed, listed in section 6.

## 2. magpie L/B items (docs/LOOP_magpie, LOOP_CLAIMS, BOX_JOBS)

| id | idea | verdict and test used | kill type | prior (alone / rho) | re-test? |
|---|---|---|---|---|---|
| L1 | signed observed-only ALS + head (mg_l1b) | KEPT then drop-one +0.00000 (L18, 40 halves) | (g) | 0.7956 / 0.854 | no (subsumed by L15/L22) |
| L2 | 11-way MNL refinement of L1 | heads 0.776-0.796, house 0/4 vs r6_rg pool + kept | (g)+(e) | 0.796 / 0.78-0.86 | DEAD: strength bar; L9 pack confirms |
| L3 | click-only iALS | heads 0.73-0.74, 0/4 | (g) | 0.74 / 0.62 | DEAD |
| L5/L21 | L1 items inside the production recipe | 0.8133-0.8156, rho 0.957-0.968, -0.00001..+0.00000 (0/4) vs pool + kept (pre-G6) | (g)+(e) | 0.8156 / 0.968 | DEAD: not decorrelated; J18/J26 now carry L14 cols |
| L6 | bag of L1 fits | 0.802, -0.00001/-0.00002 | (g) | | DEAD |
| L7 | Gibbs BPMF on L1 matrix | chains collapse (ridge prior too) | (g) | | DEAD |
| L8 | pairwise-difference factorisation | 0.726, +0.00000 | (g) | | DEAD |
| L9 | multi-factorisation pack in one head | 0.81370, FAIL vs pool + kept incl. l15_l14xm | (g) | | DEAD; closes "more factorisations in the L15 head" |
| L10/L17/L18/L19/L20/L31/L33 | selection / pricing / pick protocol | diagnostics | (g) | | n/a |
| L11 | L1 cols inside production family | PASS +0.00006 then -0.00001 after l15_l1xm keep | (g) | 0.8156 / 0.968 | DEAD (J18 = modern version) |
| L12 | observed-only HPF | raw 0.555, on hold | (g) | | DEAD |
| L13 | prod items + L1 users | 0.8058, 0/4 | (g) | | DEAD |
| L14 | L1 on the 8-sphere (b0) | KEPT w4, then drop-one +0.00003 | (g) | 0.8061 / 0.909 | subsumed by l15_l14xm |
| L15/L22/L28 | upgraded heads (l15_l1xm, l15_l14xm, l15_l14hxm) | KEPT; lineage of today's J21 head | (g) | | in combo9 |
| L23 | Procrustes-averaged item basin | collapses to the L14 anchor | (g) | | DEAD |
| L24 | cross-fitted joint head over the pool | +0.00004 (7/8) | (g) | | DEAD (stacking) |
| L25 | taste x exposure products in the head | +0.00000 (2/4) | (g) | | DEAD |
| L29 | l15 head on L14 **c0** (K8 spherical ALS, rho 0.889 vs blend) | 0.80720, +0.00001 (4/4) vs pool + kept 0.81798, head WITHOUT G6/expoB | (g)+(e) | 0.807 / 0.889 | DEAD by pricing (L17: 0.806 @ 0.91 = +0.00005); the G6 head would lift it ~+0.004, still under bar |
| B1 | OOF full-window item vectors for training frames | event-fold -0.00021, user-fold -0.00029 | (g) | | DEAD |
| B2 | between-event audit of the shipped blend | lambda* 1.0 on 8/8 halves, S_e AUC 0.6732 | (g) diagnostic | | STOP |
| B3 | `oo` fine-tune as K24 backbone swap | net +0.00004 (4/4) vs same-recipe control, arm 0.81449 rho 0.951 (pre-G6) | (g)+(e) | | DEAD; box3 re-audits A1 `oo` as a lineage |
| B5 | joint nested re-admission of ~65 gate_log candidates | DEAD (box1) | (g) | | DEAD |
| B8 | attention-weighted skips in the L14 fit (lift^+a) | raw cosf within +0.00001 (bar +0.0030), no head | (a)-like raw within | none | DEAD: no raw signal to carry |
| B9 | joint taste + exposure + repeat MAP in exact 11-way MNL | A2 reproduced, extensions +0.00000/-0.00004 | (g) | | DEAD |
| B11 | per-user exposure-hinge slope w_u | shallow residual +0.00007, per-user part +0.00002; Q38 split-half real-twin ~0 | (a) + (d) | none | DEAD: no a_u signal (two independent nulls) |
| B12 | Poisson-likelihood exposure sampler | within 0.5465 vs SVD 0.5696 alone | (g) | worse alone | DEAD |
| B13 | per-user re-click propensity | shallow residual -0.00008 (0/4) | (a) | none | DEAD (weak prior; Q5 agrees) |
| B15/B16 | J18 config pair / pruning | +0.00028 single, replacement +0.00001 (3/4) | (g) | | PARK (excluded by brief) |
| B17 | slate-MNL LightGBM objective | -0.00023..-0.00283 (0/4) | (g) | | DEAD |
| B18 | VAL_DAY=6 round multiplier | keep x1.42, order stable | (g) | | DONE |
| B20 | multi-level taste-code click share | covered by G6/J21 | (g) | | DEAD |
| C1/C2/C2b/J28/J29 | A2 block, rg cols, cohort program, G6u, clicker centroids | residual over combo6/8/9; twin H0 | (g) modern | | excluded by brief |
| **NB+cc** (CYCLE2B) | 2-hop group-profile blend + clicker-centroid cols | **+0.00008 (4/4) over combo9**, shallow residual only; +0.00011 on combo8; random splits +0.00010..+0.00018 | (a) on a MODERN base | within +0.0001..+0.0004 | **RETEST (rank 4)**: J18 route (spec written in CYCLE2B.md) |

Never run on the magpie list (not killed): L4 (user-free signed SGNS on co-clicks + within-slate loser pairs), L16
(implicit-zero WALS/eALS as FT init; moot since L5 died), L26 (exposure in L1's own item space inside the L15 head),
L27 (= J27, LOW), B4 (= Q7, see section 5), B6 (pooled 2-day validation), B7 (whole-stack re-seed), B14
(frequency-scaled regularisation in the signed ALS). B10 is RUNNING on box1.

## 3. Adarsh's Q/H/A/R items (docs/R5_LOOP)

| id | idea | verdict and test used | kill type | prior | re-test? |
|---|---|---|---|---|---|
| Q0/Q47 | ACTOR-ALCHEMIST blend / rebuild; ATU | binormal pricing <= +0.0001 (eval Spearman 0.966-0.98) | (f) | AA est. board 0.8245 | DEAD: pricing is calibrated (0.93-0.95 on 15 pairs); AA ~0.004 below us |
| Q3/Q4/Q6/Q13 | AA lineage rebuild; exposure-latent family; ARD metric; twin v2 | superseded by Q11/Q14/Q21 | (g) | | DEAD |
| Q5 | repeat-row specialist | within-repeat 0.684 vs GBDT 0.685; global +0.00000 on tsf20 AND team | (a)+(e) | none (worse than GBDT) | DEAD |
| Q7 | **heteroscedastic users: beta_u as WEIGHTS in the item fit** | never run; "premise weakened" by Q26 = beta_u as a FEATURE on the heavy segment, residual +0.00000 | (a) at the wrong level | beta_u split-half +0.10 vs +0.007 null (real) | **RETEST (rank 2, bundled)** |
| Q8 | hour-decayed history taste / repeats | standalone monotone worse for every tau < inf; residual -0.00007 | (a) but decisive standalone | none | DEAD |
| Q9 | full-slate context (mean/std/max/z of 76 cols) | residual +0.00007 (CI spans 0) over tsfx24g | (a)+(e) | none alone | DEAD: J18 frame already 40 % `_dmax/_rk/_ev` twins (AUDIT F5) |
| Q10/A6/Q17/Q24 | eval-matched / eval-volume weights and temperature | weighted greedy -0.00000; Q24 lambda +0.00005 at day 4; B18 day 6 order stable | (g) | | DEAD |
| Q11/Q23/Q28/Q31 | exposure block, two-level cols, rounds, cache | DONE, in every family | | | production |
| Q12 / **Q35** | **exposure-aware sphere fit** (exposure offset inside the sphere-fit likelihood) | **twin only**: +0.0005 val cos, +0.0003 global, light estimator (R5 round 7); Q35 OPEN, never on real data | (d) | twin +0.0003 global (light MNL, before GBDT) | **RETEST (rank 2, bundled)** |
| Q14 | **SGNS item2vec on click sequences** | residual over tsfx24g **+0.000095 [-0.00005, +0.00021], P(>0) 0.92, 4/4 quarters**; 2-fold-by-user 300-round GBDT residual | (a)+(e) | within 0.746 alone; **Spearman 0.78 vs ft_hist** (decorrelated block) | **RETEST (rank 3)** |
| Q15 | eval-strength item exposure factors | gf +0.00000; leak-rule flag (other users' post-cutoff impressions) | (a) + rule | none | DEAD (rule) |
| Q16 | pooled bilinear exposure metric e'Af | residual <= +0.00007 over the Q11 bag, clogit +-0.00002 | (a)+(e) | day-3 within +0.0054..+0.0062 standalone (strong) | DEAD-ish: the MNL exposure branch (MLP over 38 cols) and G6 user x group shares now cover the off-diagonal structure; residual expected ~0. Cheap rider only |
| Q18 | share-only recombination | has-click AUC identical control vs expo bag | (g) diagnostic | | DEAD |
| Q19 | group-matched warm companions (cleaner ft) | ft_roc within **+0.0033** standalone, but sph_roc +0.0000..+0.0009; residual on tsf20 +0.00006; K14 from-scratch swap -0.00005 (2 seeds, pre-exposure) | (a) + (e) + K14 swap | +0.0033 ft-stage; 0 at sph-stage | DEAD: the sphere fit (production's strongest column) washes it out; swap test is a real family |
| Q20 | item-group id as GBDT input | +0.00015 at best = Q23's cols (now in production) | (g) | | production |
| Q22 | latent-class EM sampler (sharp groups + Dirichlet pi_u) | twin item-side exposure ceiling +0.0019 "reached"; never run on real | (d) | day-1 pi^click(g) +0.0046 within over cos (k-means labels) | DEAD by analogy: every exposure-estimator swap on real data lost (B12 -0.023 within, box4 LDA/spectral -0.009..-0.026); G6 saturated at J21 |
| Q25 | generator-exact MNL (group-posterior share-only branch) | **strong alone 0.81474** (best single then), paired team gate -0.00000 (1/4) vs kl24-era pool | (g)+(e) | 0.81474 / ~0.99 vs mnlx | DEAD: its input E[log pi_u(g)] = Q23 `g_lpi` cols already in the 51-col MNL branch; J23/J26 G6 branch is the modern reading; rho vs mnlx ~0.99 |
| Q26 | heavy-user taste structure (2-means, kernels, last-k, beta_u feature, per-user MNL) | every arm worse than the click mean standalone; residual +-0.0001 on the 35 % segment | (a) but standalone decisive | none | DEAD |
| Q29/Q46/Q48 | logistic stack / probit blend / per-segment weights | -0.00004 / +0.00001 / -0.00006 | (g) | | DEAD |
| Q30 | TARGETS window to split end | W5 -0.00025 (box3's list) | (g) | | DEAD |
| Q32/Q33 | **click-reactive / recency-weighted exposure profile e_u(t)**, recent-click group | residual over tsfx24g: profiles -0.00001..-0.00007, Q33 +0.00006, **all together +0.00010 [-0.00003, +0.00022], P 0.91** | (a)+(e) | "click reaction in the sampler is real" (round 10) | **RETEST (rank 5), cheap EXPO_EXTRA columns** |
| Q34 | seed-averaged taste vectors as columns | +0.00004, +0.00002 net of control; twin +0.0004 | (a)+(d) | seeds agree at cos 0.997 | DEAD (seed noise ~0 on real data; J10/J37 agree) |
| Q36 | warm-up weight 1 + outside option | twin -0.0004; real column +0.00003 | (d)+(a) | within +0.0003 | DEAD |
| Q38/Q39/Q40/Q41/Q43/Q44 | per-user exposure slope; no-click drift; delay x exposure; recalibration; delay > 72 h; item trend | diagnostics, all null; real = twin | (g) | | DEAD |
| Q42 | why r6_b carried 0.48x | board SE 0.00012 | n/a | | closed |
| Q45 | independent lineage at parity (seq net, kNN, Mult-DAE) | 0.56-0.68 alone, 0/4 | (g) strength | | DEAD |
| **Q49** | **BPMF / WALS-16 / reseeded-WALS factor sibling of rglgb** | **never run** (claimed R7 1 Nov 22:50, no result line anywhere) | NEVER RUN | RY log: bpmf tau 0.01 0.8091 vs WALS 0.8079 on their split; factor-stage diversity = the H1 mechanism (+0.00139) | **RETEST (rank 1), Adarsh's item** |
| Q50 | LightGCN propagation of WALS factors | never run, LOW | NEVER RUN | | low (Q45 says thin-item smoothing is noise) |
| H1 | Russ-YANG rebuild | KEPT (rglgb -> rgxe -> rgxg6 lineage) | | | production |
| H4 | delay 72 h+ risk | shift +0.00003 | (g) | | closed |
| H5 | per-item utility scale in the sphere fit (lambda 30) | scorer within **+0.0010**; gate = logistic residual over probit(rank(r6_kw)) -0.00000 and GBDT residual -0.00008; box3 b5 item scale/temperature also dead (shallow residual) | (a) twice, never as a rebuilt backbone | +0.0010 within in the scorer | **RETEST (rank 2, bundled as the 3rd sphfit arm)** |
| A1/A1b/A4/R1/rgw8 | extra seeds, co-show cols, rg seeds, wals8b rider | +0.00000..+0.00001 | (g) | | DEAD |
| A2/A3/B1/B6/R2/R6 | warm k14 net, K20/K16, warm GBDT, lsf K24, rgxe, rggen | KEPT | | | production |
| B2 (Adarsh) | exposure branch on the warm BCE net | +0.00000 (0/4) | (g) | | DEAD |
| R3/R4/R8 | rg choice head (J14 rgch +0.00001), rg cols in our bag (J13 DEAD), --userprop --histdisp (never run, Adarsh's) | (g) / never run | | | DEAD / not ours |

## 4. Excluded because a strong modern test closed them (do not re-open)
Cohort program (CYCLE2, CYCLE2B H0-H2, J28, J29, error audit); A2 joint-MAP block as columns (C1 over combo6, 3/4
+0.00002..+0.00004); the 16 Russ-YANG columns over combo6/J13/J26c (C1, -0.00000; J26c +0.00003 on top of J26a and
**J40a over combo9 +0.00002 4/4, rho 0.975: DEAD**); B3 `oo` backbone (box3's J40b runs the no-backbone version); B5
re-admission; B9; B12; B15/B16 (PARK, excluded by brief); B17; every L-basin sibling (L2-L13, L20-L25, L29); Q25
(absorbed by the G6 MNL branch + Q23 cols); Q45 lineages; stacking (L24, Q29, Q48); between-event work (B2, Q18, Q41,
Q43); selection/weighting (Q10, A6, Q17/Q24, B18); seeds (A1, A1b, R1, Q34, J10, J37).

## 5. Ranked re-test candidates

Ranking = prior strength x decorrelation x weakness of the original test. Residual check everywhere on box1:
`python box/pretest.py --name <X> --val <X>_va.npy --val-rows <X>_Rva.npy --base box/work/combo9/combo9_va.npy`
(combo9_va = box2_combo9_va.npy from box2_combo9_repro.zip on box-results, pool va_rowidx order, 479,090 rows; prints
alone AUC, within-event Spearman vs combo9, fixed-share deltas, and the Caruana-48 house verdict on 2 x 2 event halves).
Bar for a build to continue to finals: house >= +0.00010 (4/4) over combo9 AND rho <= 0.95 for an addition, or
>= +0.00010 (4/4) as a replacement of the same-recipe member with the control rebuilt alongside (noise floor +0.00006).

### Rank 1. Q49: factor-diverse sibling of **rgxg6** (BPMF tau 0.01 and WALS rank 16 factors in the Russ-YANG LightGBM, with our exposure + G6 columns)
- Original test: none. Claimed by Adarsh (R7, 1 Nov 22:50) and never run; the only item on either list whose mechanism
  (factor-stage diversity) produced a > +0.001 step (H1) and whose target family (rgxg6, 9/48 in combo9, rho 0.955) is
  the combo's heaviest non-MNL member. R1 (rg LightGBM seeds) was +0.00001, but seeds change the learner, not the
  factors; BPMF vs WALS changes the factor estimate (their log: 0.8091 vs 0.8079 standalone on 01-26).
- Expected residual over combo9: +0.0001..+0.0003 if the sibling reaches ~0.814 alone at rho <= 0.97 vs rgxg6
  (binormal, calibrated 0.93 on H1); +0.0000..+0.0001 if BPMF tracks WALS (r >= 0.98). P(>= +0.0001) 0.25.
- Build (Adarsh's item: ask him; it is his code lane and Russ-YANG code, same licence position as rglgb/rgxe/rgxg6):
  1. Step 0 (10 min): fit `bpmf.py` (Russ-YANG repo under data/rg/repo) at the VAL cutoff 1737676800 only; within-event
     Spearman of the BPMF user.item dot vs `din_wals_1737676800.npz` dot on the pool val rows. Continue only if <= 0.95.
  2. Frames: `r7_rg_lgbx.py --extra` on the rg4 frames (3 day + 3 first frames before 24 Jan; final at 27 Jan) with the
     WALS factor files substituted by BPMF (arm b) and WALS rank 16 (arm w16) at every cutoff, PLUS the same extra
     blocks as rgxg6: our exposure columns (box1 `box/rgl1_frames.py` / `box/drivers/j24.sh` recipe) and the G6 columns
     (`box/rgg6_frames.py`). Seeds 0,1; rank average. Caches: box1 holds the rg4 frames, the rgxe/rgxg6 extras and the
     G6 column files (j24.sh, J24 DONE 3 Nov).
  3. Gate: replacing box1_rgxg6 and as an addition vs combo9 pool + live kept (box/gate.py), then the pretest line
     above. Finals only on PASS; upload `box1_rgbp_{va,Rva,ev,Rev}.npy`.
- Leak: as rglgb (factors from impressions/clicks before each frame cutoff). ~2-3 h wall on box1.

### Rank 2. Sphfit-stage bundle: three backbone changes to the production item vectors, one K24 family rebuild with a same-recipe control (Q7 beta_u weights, Q35 exposure offset, H5 per-item scale)
- Original tests and why weak: Q7 never run at the fit level (Q26 tested beta_u as a GBDT FEATURE on 35 % of events,
  residual +0.00000; the fit-level weighting is a different object). Q12/Q35: twin only, +0.0003 global in the light
  estimator, never on real data. H5: +0.0010 within in the scorer, then two residual gates (logistic over probit rank,
  GBDT residual) that re-feed a single column; never rebuilt as the backbone the GBDT's `sph_*`/`post*` columns read.
  All three are changes to the same stage (sphfit.py), so one driver covers them.
- Expected residual over combo9: as a 4th K24 family at rho ~0.97, +0.0000..+0.0001 (B3's `oo` backbone swap was
  +0.00004 net; Q19's cleaner ft was 0 because "the sphere was already clean"). The upside case is a replacement gain
  that compounds: a better sphfit lifts K16/K20/K24 families, the J18 frame and the MNL nets' main branch together.
  P(any arm >= +0.0001 as replacement) 0.2; P(>= +0.0003) 0.05.
- Build (box4 or box5; needs a K24 lineage dir from `box/drivers/fam2.sh`: box/work/k24 with ft_c{c}_k24_*.npz for
  days 1-7, train/eval/meta links; copy it to box/work/k24sf_<arm> with the ft files symlinked):
  1. `sphfit.py` (claude-dev; env SF_EPOCHS/SF_LR/SF_WARM_W, writes `$DATA_DIR/sphfit_c{c}_k{K}_lw.npy`) gets three
     opt-in knobs, default off (control must reproduce the production file bit for bit):
     `SF_BU=0.3` per-user log-temperature t_u ~ N(0, 0.3^2), utility beta*exp(t_u)*q_e.v (Q7 spec; t_u from the
     user's pre-cutoff events only); `SF_ISCALE=30` per-item log-scale ls_i with penalty 30*sum(ls^2)/n_events (port
     from `origin/adarsh-p-p-pushed-that:r6b_h5_iscale.py`, a copy of sphere_fit.py with exactly this term);
     `SF_EXPO=1` exposure offset a*E[log pi_u(g)] + b*e_u.(f_i - m_g) added to the 10 candidate utilities (share-only,
     U_0 untouched), (a, b) = (0.63, 1.78) from R5 round 6 or fitted as two scalars; groups/pi_u/e_u from impressions
     < c via `r5b_expo.exposure_feats` + the k-means groups of `box/box3_g6.py` at cutoff c (`SF_EXPO` reads the
     per-cutoff expo cache fam2.sh already builds). This arm = wasabi W1 = box3's rank-5 rider; run it here only if
     J40b/J40c do not attach W1 (box3 decides; the bu and is arms are not covered by anyone).
  2. Per arm (ctrl, bu, is, xo) and cutoff day 1-7: `VAL_DAY=$d K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=4
     python sphfit.py` into box/work/k24sf_<arm>; print the sphfit within-event AUC line and `splithalf.py` c_AB at
     day 4. **Stage gate: an arm continues only if within >= ctrl + 0.0010 or c_AB >= ctrl + 0.010 (Q7's and H5's own
     bars); ctrl must reproduce the production line (~0.7942 at K14-equivalent).**
  3. Caches: fam2.sh val + final steps on each surviving dir (SPHFIT=1, same BASE env), then
     `MODE=val DIR=box/work/k24sf_<arm> NAME=k24sf_<arm> SEEDS=1,2 python box/family.py` and MODE=final
     (box/family.py = tsfx24g recipe: exposure Q11+Q23 cols, backbone init, n* x 1.42). 2 seeds.
  4. Gate each arm vs combo9 pool + live kept as a REPLACEMENT of the K24 production family (same-recipe ctrl rebuilt
     in the same run) and as an addition; pretest line over combo9. On a replacement PASS, re-run the surviving sphfit
     into the J18 frame (box2_J18_RECIPE.md, box/work/k24 cache swap) as the compounding check.
- Leak: sphfit reads logged events and warm-up clicks before c only; the exposure offset uses impressions < c + the
  event's own slate (as production). ~3 h wall per arm, arms in parallel.

### Rank 3. Q14 (+ L4): SGNS item2vec column block (order-aware co-click embedding) into the all-blocks models
- Original test: GBDT residual over the tsfx24g bag (2-fold by user, 300 rounds, tsf20 cache + 38 exposure cols) =
  (a), against a pre-G6, pre-L14, pre-rg pool = (e). Near miss: sg16+sg32 +0.000095 [-0.00005, +0.00021], P(>0)
  0.92, 4/4 user quarters positive, within +0.00019. Standalone within 0.746 (ft_hist 0.765) with Spearman 0.78 vs
  ft_hist: a block that is NOT a matrix factorisation of the click/skip matrix (L9's "more factorisations add nothing"
  does not cover it). Counter-evidence: co-click information is now in combo9 through rglgb/rgxg6's co-click columns
  (CYCLE1 §2); Q14's own reading was "order adds little over the co-click space".
- Expected residual over combo9: +0.0000..+0.0001; P(>= +0.0001) 0.25.
- Build (any box with torch; K24 cache rows):
  1. Generalise `origin/adarsh-p-p-pushed-that:r6b_q14_sgns.py` (hard-coded C4) to a cutoff c: sequences = history
     entries with h_ts < c + logged clicks with e_ts < c (its dedupe rule), torch SGNS D=16, dynamic window 5, 8
     negatives unigram^0.75, SparseAdam lr 0.01, batch 8192, 30 epochs (its probe-chosen recipe). Arm L4: the same
     skip-gram with the within-slate SKIPPED items of each clicked event as extra negatives (signed SGNS, magpie L4,
     never run). Columns per row (10): cos to mean history, max cos, mean cos to last 3, in-out dot to mean history
     and to last click, each with in-slate `_dmax`; keyed by the cache rows (v_Rtr/v_Rva, final_Rtr/final_Rev), saved
     in the `box/box3_g5_extra.py` layout (`sg16_{val,final}.npz`, Rtr/Rte asserted).
  2. Pre-test (box1, 15 min): the 10 columns through `box/box3_resmine.py` shallow residual over combo9
     (`base = combo9_va.npy`), R250/R500, 4 event folds. Continue only at >= +0.00010 (4/4).
  3. Build on PASS, 2 seeds each: (i) `EXTRA=sg16 MODE=val DIR=box/work/k24 NAME=k24sg python box/family.py` (K24
     family, replacement gate vs the same-recipe control); (ii) `EXPO_EXTRA=<sg16 npz>` in the J18 recipe
     (box/drivers/box2_J18_RECIPE.md, mg_head.py STEP=head) replacing box2_j18g6x; (iii) `EXPO_EXTRA` in the J21 head
     (l15_l14hg6xm) replacing it. Gate each vs combo9 pool + live kept; pretest line.
- Leak: clicks < c and the row's own history only. Cost: ~10 min per cutoff per dim (7 cutoffs, parallel) + heads.

### Rank 4. NB+cc confirmation, riding on box3's J40d (J29 cc + EASE on box5) rather than a separate job
- Original test: shallow LightGBM residual (7 leaves, R250/R500) over the calibrated combo9 = (a), but on the MODERN
  base: +0.00008 (4/4) hash folds, +0.00011 on combo8, +0.00010..+0.00018 on two random event splits, stable across 3
  LightGBM seeds; post-hoc combination of two individually dead arms (NB from CYCLE2, cc from J29).
- Expected residual over combo9: +0.00005..+0.00012; P(>= +0.0001 with the production head) 0.3; cannot reach +0.0003.
- Build: J40d already builds the `cc` columns (box/box3_j29.py) on box5; add the 18 NB columns
  (`origin/loop-magpie:tools/loop/mg_c2_pretest.py` ARM["NB"]: exposure groups K10/20/40/80 at cutoff c, 2-hop LOO
  co-clicker group profile, blend (n_ug + 5 B_ug)/(n_u + 5), share / lift / within-event rank / gap, n_clk_u, nj) as a
  second arm of the same run, keyed by the same cache rows. Route = the CYCLE2B J<NN> block: append to the J18 column
  set and gate replacing box2_j18g6x with the same-recipe control; seeds 0-2; `BASE=combo9 ARMS=NB+cc` reproduction
  first. Residual check: pretest line on the new J18 va file. Leak: clicks/impressions < c, LOO of the scored user, own
  history only. If J40d's cc+EASE arm already fails over combo9, NB+cc is closed with it (NB alone was +0.00004).

### Rank 5 (demoted to a rider: = box3's F9 cos_rec96 rider). Q32/Q33: recency- and click-weighted exposure profile columns as EXPO_EXTRA in the J21 head and the J26 MNL branch
- Original test: GBDT residual over tsfx24g (a), pre-G6 (e): profiles alone -0.00001..-0.00007, Q33 recent-click
  group +0.00006, all together +0.00010 [-0.00003, +0.00022], P 0.91. The production e_u is the flat mean of ALL
  pre-cutoff impressions; round 10 showed the sampler reacts to clicks, so the current pi_u(t) differs from the mean.
  G6 (click share by group) and J28 G6u (impression prior) are neighbours but neither is a recency-weighted
  IMPRESSION profile.
- Expected residual over combo9: +0.0000..+0.0001; P(>= +0.0001) 0.2.
- Build (only as EXPO_EXTRA columns attached to a rebuild box3 runs anyway, J40b/J40c, next to F9's cos_rec96; no
  separate job): generalise `origin/adarsh-p-p-pushed-that:r6b_q32_feats.py` to cutoff c (recency-weighted e_u over the last
  3/10/30 impression slates, click-weighted e_u, grp5, Q33 recent-click group; cos/dot with f_i, `_dmax`), keyed by the
  K24 cache rows; pre-test with `box/box3_resmine.py` over combo9 (continue at >= +0.00010 4/4); then `EXPO_EXTRA` in
  the J21 head (replacement) and hstack into `box/box3_mnlx_inputs.py` for one J26 K24 arm (replacement of box4_j26a,
  2 seeds, `box/drivers/box4_j26.sh`). Leak: impressions < c + own slate.

Not promoted, with the reason: Q16 bilinear metric (covered by the MLP branch + G6; cheap rider only if a K24 frame is
rebuilt anyway); Q22 EM sampler (every exposure-estimator swap lost on real data); L29 c0 basin (pricing); Q19 cleaner
ft (sphere washes it out; swap was a real family); B14 frequency-scaled regularisation (never run, cheap 10-min raw
pre-test, but B8 says the L14 raw fit has no slack: within +0.00001 for a related weight change); Q50 LightGCN (Q45:
thin-item smoothing is noise).

## 6. Honest expectation
Summed over ranks 2-5 the expected gain is about +0.0001..+0.0002 held-out, the size of one combo step, with the real
decorrelated reach sitting only in rank 1 (Q49), which is not ours to run. After de-duplication against box3's half,
magpie's genuinely new jobs are two: Q49 (ask Adarsh) and the sphfit bu/is arms of rank 2; Q14 SGNS is the third
(no overlap, cheap resmine pre-test first); NB and Q32/Q33 ride on box3's J40d / J40b-c. Nothing on these two lists was a strong idea
killed by a weak test: the strong ideas (exposure block, L14 x exposure head, G6, all-blocks models, rg lineage) all
got built, and the proxy-killed ones were weak at the proxy stage too. If box compute is free, run rank 2's step 1-2
(sphfit arms + stage gate, ~1 h, decides the whole bundle for a few CPU-hours) and rank 3/5's resmine pre-tests
(15 min each on box1) before any family is built; ask Adarsh whether he wants Q49 run on box1's rg frames.
