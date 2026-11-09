# AUDIT (magpie-auditor, 2 Nov 2026 ~21:00): where does our SINGLE-model pipeline leave accuracy on the table?

Read-only (no Python, no compute). Code read in full: `pipeline.py` (loop-magpie), `box/family.py`, `box/xfam.py`,
`box/drivers/{fam2,fam,caches}.sh`, `box/drivers/box2_J18_RECIPE.md`, `box/drivers/box2_j18_head.sh`, `mg_head.py`
(J18's trainer), `r5b_expo.py`, `hpo.py`, `box/box3_lcurve.py`; docs: `box/QUEUE.md`, `box/RESULTS.md`, PANEL, BIGSTEP,
R5 RESULTS/QUEUE (r9_hp, r14, Q28), `research_notes/2026-11-02_box3_resmine.md` (batch 8), `fable_round3.md` (1a-1d).

**Question (PANEL point 3).** Top-8 teams ship ONE calibrated model (board log loss 0.187 vs our rank blend 0.865); to
reach 0.8347 their single model must be about +0.004 above our best single on the VAL_DAY=4 split (J18 all-blocks GBDT
0.81678; production tsfx24g bag ~0.8150; pool 0.81747, pool + kept 0.8180). Where is our single-model path weak in a
way a clean single-model team's would not be?

**Verdict first.** The single-model path is *measured* saturated on the four things a practitioner would check first
(training volume, learner, objective, round count); those are not where +0.004 hides. What a clean single-model team
would NOT have done, and we did, is ship the one all-blocks model (J18) with an untuned head: the L15-head defaults
(63 leaves, min_data 300, feature_fraction 0.8, lambda_l2 1, lr 0.03) on a 318-column frame of which about 40 % are
deterministic within-event transforms of other columns, no backbone init_score, a round count picked on a 300-step grid
on the same val rows it is reported on, and 4 seeds of one config (no config bag). Every one of those is a 10-minute
arm on box2's existing J18 inputs. Honest expectation for all of it together: +0.0001..+0.0005 single-model val
(pool gate +0.0000..+0.0001), not +0.004. The one objective never tried on a GBDT here (exact 11-way slate MNL with
an outside option, as a custom objective) is the only item with a different inductive bias left; P(pass) ~0.25.
Everything below lists evidence, expected gain, a < 60-min box pre-test, pass bar and leak status.

Constants: T0 = 1737331200, C4 = 1737676800, C7 = 1737936000. VAL_DAY=4 val rows 479,280 (47,928 first events; pool
subset 479,090 / 47,909). TARGETS=all training frames at days 1/2/3 = 111,266 / 106,877 / 97,717 events = 3,158,600
rows (box RESULTS J12, J18 recipe). Final mode: frames days 1-6, about 2.1x the rows (R5 Q28). Production cache 141
columns (`data/s4_cols.txt`); family.py frame = 141 + 38 exposure + 13 Q23 = 192; J18 frame 318.

---

## F1. Training-set size and frame choice: MEASURED SATURATED (nothing to queue)

- Frames: `pipeline.py:639-641, 860-867, 982-986`. Val mode trains on cutoffs day 1..VAL_DAY-1 (3 frames at VAL_DAY=4),
  targets = every event in [c, c+24 h) plus each user's first event in [c, split end); final = days 1-6, split end C7.
  Events on day 0 are never targets (first cutoff = day 1), and no 12-h cutoffs are used.
- Learning curve on the production exposure family (box3 batch 8, `box/box3_lcurve.py`, same recipe, fixed val rows):
  25 % / 50 % / 100 % of training events -> 0.81396 / 0.81420 / 0.81434, i.e. **+0.00024 then +0.00014 per doubling**;
  n* 290/260 -> 380/440 -> 460/410. A 7th frame (day 0.5) or 12-h cutoffs is at most +0.00005. Independent confirmation:
  6-h cutoffs = daily (PROBE §18), J17 rglgb 3 vs 5 frames +0.00004, latest-frame x3 +0.00000, drop latest -0.00007,
  first-only -0.00029, TARGETS=all window to the split end -0.00025 (W5), eval-delay reweighting +0.00000 (box C).
- The 3-frame (val) vs 6-frame (final) jump is real but is the eval-time *click* volume that lifts the board (F3 1c:
  +0.009 within per doubling of item clicks; eval has 1.75x day-4's item clicks), not a modelling lever we hold. The
  GBDT head itself is sample-saturated; the item vectors are not, and only new clicks feed them.
- Expected gain from any frame change: <= +0.0001. **Not queued.** Leak: n/a.

## F2. Hyperparameters: the J18 single model runs on an UNTUNED head config (rank 1 -> B15)

- J18 trainer = `mg_head.lgb_bag` (`mg_head.py:324-345`): `learning_rate 0.03, num_leaves 63, min_data_in_leaf 300,
  feature_fraction 0.8, bagging 0.8, lambda_l2 1.0`, NSEED 4, fixed NR, **no init_score** (`mg_head.py:24`: "no
  backbone init ... decorrelation is the point of an L-head"), rank-average over seeds (`rk`, line 264). These are the
  defaults written for ~70-column L1/L14 heads; J18 reuses them on 318 columns (`box2_J18_RECIPE.md` step 3:
  `XCOLS='.'`, NR=600 val / 850 final, "600 = per-seed val peak").
- The production families use a different, validated config pair (`box/family.py:34-35`, `xfam.py:52-55`,
  `pipeline.py:907-910`): (31 leaves, min_data 1000, ff 0.4, lr 0.03) + (63, 500, 0.5, 0.02), lambda_l2 10, with the
  backbone init_score (`family.py:166, 211`). J18 was never run with them, nor with the backbone, on its frame.
- The only hyperparameter sweep on record is one-at-a-time on a 30 %-user, 141-column frame with +-0.00015 single-arm
  noise (R5 QUEUE "r9_hp": leaves 7/15/127, min_data 200/3000, ff 0.2/0.7, l2 0/100, lr 0.01, extra_trees,
  path_smooth, init scale: nothing beats base by more than the noise). `hpo.py` (60 random trials) ran once on the stale
  `v4loo` cache; its +0.00067 was flagged as winner's curse (RL §10 row 179) and the half-split version was never
  re-run. No joint search on any current frame, none on J18's.
- Expected: +0.0001..+0.0004 single-model val (the config pair vs L15 defaults; the backbone mostly speeds convergence,
  r9_hp says scale 1.0 is right when present). P(>= +0.0005) ~0.2.
- Pre-test (box2, ~45 min, existing inputs: `box/work/k24` caches, `data_l15/l1l14` column files, `expo_val.npz`,
  `expoBg6_val.npz`): add three env knobs to `mg_head.lgb_bag` (FF, L2, INIT=1 -> init_score = logit of the
  `postU_pclick` column, which is already in the row via XCOLS='.'), a CH=50 AUC grid and a FOLD env that chooses n* on
  event half A and scores half B (swap, average). Arms, each NSEED=2: (a) control = J18 as run; (b) cfg0 31/1000/0.4/l2
  10; (c) cfg1 63/500/0.5/lr 0.02/l2 10; (d) = (b) + INIT=1; (e) rank bag of (b)+(c) with INIT=1. ~8-10 min per arm on
  96 cores (J18 val took 10 min at NSEED 4).
- **PASS: best arm >= control + 0.0005 at nested n* (paired event bootstrap, 200 draws, CI > 0) -> final at n* x 1.42,
  gate it REPLACING box2_j18n6x in the combo at >= +0.00010 (4/4). PARK: +0.0002..+0.0005 (ship it as the J18 twin in
  J22b's slot instead of a re-seed). DEAD: < +0.0002.** Leak: none (same frame, same columns, same labels; n* nested).

## F3. Rounds / early stopping: fixed for the families (Q28), stale in two places

- `box/family.py:208-245`: n* on a 10-round grid up to NMAX 600, chosen on the FULL val (optimism noted in box
  RESULTS), final n* x 1.42 (GROW). The lcurve says n* grows about x1.26 per doubling of rows, so for the final's 2.1x
  rows x1.3 is the point estimate and 1.42 sits on the plateau side (Q28 spec: "a flat plateau is the safe choice").
  J13 showed the 600 cap binds on richer frames (n* 840 at NMAX 1500, +0.00003). Fine.
- **Stale A:** `pipeline.py:907-910, 941-956, 1053, 959-970`: `pipeline.py final` with BAG=1 still trains the fixed
  1500/1200/1500/1800 rounds x1.1, and the single-model path uses best_iter x1.1. Q28 measured n* ~440 beating the
  fixed 1500/1200 by **+0.00033**. No pool family comes from this path any more (QUEUE_A round-11 audit; B1 moved the
  last one), but README "Production configuration" still points at it. Hygiene fix (10 lines: NMAX grid + GROW as in
  family.py), no board gain. Not queued.
- **Stale B:** J18's NR=600 was the per-seed peak on a **300-step** print grid (`mg_head.py:334-343`, CH=300), chosen
  on the reported val rows (optimistic by ~+0.00005), and the final 850 = 600 x 1.42 inherits the coarse pick. Covered
  by B15's nested n* on a 50-step grid.
- `pipeline.py:1017-1018`: the single "VAL LightGBM AUC" early-stops (150 rounds) on the SAME val set it reports;
  only a diagnostic, not shipped. Fine.

## F4. Objective: binary logloss beats the listwise losses tried; the exact 11-way MNL objective was never tried on a GBDT (rank 3 -> B17)

- Measured: rank_xendcg over 500-event groups -0.00093, lambdarank per event +0.00004, logistic stacks <= rank average
  (R5 r14, Q29, L24). Global AUC is 99.998 % cross-event pairs (F3 1a), so a pure within-event loss throws away the
  P(any)-level information; that is why xendcg lost.
- Not tried: the DGP's own likelihood as a GBDT objective: per event, p_j = exp(s_j) / (exp(c_e) + sum_k exp(s_k)) with
  the outside option c_e (a constant fitted once, or the `u_noclick_util` column), grad_j = p_j - y_j, hess_j =
  p_j (1 - p_j), mixed with binary logloss at weight lambda in {0.5, 1}. It keeps the between-event level (through c_e)
  AND forces the trees to spend splits on within-slate contrasts, which the binary loss rewards only indirectly. The
  MNL *nets* on the same frame (mnlx_*, 0.8146) hold 11/48 of the Q28 team-greedy weight next to the binary GBDT
  (tsfx24g 24/48), so the objective does decorrelate on this frame; a GBDT carrying it should be at least as strong as
  the MLP (J19: GBDT > CatBoost > MLP on these tabular columns).
- Expected: +0.0000..+0.0003 single; as a family rho vs pool 0.93-0.96; P(pass either bar) ~0.25.
- Pre-test (~1 h code, 30-40 min box2 on the J18 frame): custom `objective` callable in LightGBM >= 4 (rows are
  event-contiguous in the cache: `pipeline.build` groups by event, 10 rows each; assert `ytr.reshape(-1,10)` sums <= 1);
  init_score 0 (MNL utilities) or logit(postU_pclick); nested n* as B15; NSEED 2; arms lambda 1.0 and 0.5. Report
  standalone, within-event Spearman vs the pool, and the gate as an ADDITION to pool + kept + J18.
  **PASS: single >= B15 control + 0.0005, OR (standalone >= 0.8160 AND rho <= 0.95 AND gate >= +0.00010, 4/4).
  DEAD: standalone < 0.8150 or gate < +0.00005.** Leak: identical rows and labels to J18; the outside option uses the
  row's own event only.

## F5. Feature redundancy: ~40 % of the columns are deterministic within-event transforms, and J18 samples 80 % of them per tree (rank 2 -> B16)

- `pipeline.py:561-579`: 21 base columns get `_dmax` and `_rk` twins (42 columns), 7 get `_evmax/_evlse/_evmean`
  (21); `data/s4_cols.txt`: 25 `_dmax` + 21 `_rk` + 22 `_ev*` = **68 of 141**. The exposure block adds 6 x (`_dmax`,
  `_rk`) + `ex_cos_dmax` + 5 Q23 `_dmax` (`r5b_expo.py:45-52`, `family.py:GC`). `_rk` is the within-slate rank of
  `_dmax`'s ordering (a 10-level step function of the same contrast); `_evmax/_evlse/_evmean` are three monotone
  summaries of one slate vector. With 10-row events, trees reach the same splits from either.
- The production configs sample 0.4-0.5 of columns per tree (B ablations show the redundancy is harmless there: drop a
  block, lose ~0); J18 samples 0.8, so each tree sees nearly every twin, which lowers the bag's diversity and spends
  split search on duplicates. Expected standalone effect +-0.0001 (closes a door); the pruned frame also halves J18's
  final-mode RAM (18 GB).
- Pre-test (box2, ~30 min, after B15 fixes the config): LDROP/DROP regex arms on the J18 frame: (a) `_rk$` (27 cols);
  (b) (a) + `_(evmax|evmean)$` (14 cols, keep `_evlse`); (c) (b) + exposure `exd[0-9]+` raw per-factor products (16;
  the GBDT "learns diag(A)" there, Q16 says the metric is worth <= +0.00007). Each at ff 0.5 and 0.8, NSEED 2, nested
  n*. **PASS: >= +0.0005 over the B15 best (unlikely) -> adopt; PARK: within +-0.0002 -> adopt the pruned frame for
  RAM; DEAD: < -0.0002 (the twins carry signal; keep them).** Leak: none.

## F6. Backbone / init_score: present in every production family, absent from the only all-blocks single model

- `pipeline.py:913-919, 1001-1004` and `family.py:166, 211` start the trees at logit(postU_pclick); `mg_head.py` never
  sets init_score (line 24). r9_hp: init scale 0.6/0.8/1.0/1.2 -> 0.81254/0.81265/0.81271/0.81250 (scale 1.0 best);
  the family-level "noinit" ablation was gated only as a decorrelation sibling (+0.00001). No standalone no-init vs init
  comparison exists on the all-blocks frame. Folded into B15 arm (d). Expected +0.0000..+0.0002.

## F7. Calibration / global AUC of the single model: no lever found

- A binary-logloss GBDT optimises the global ranking directly; J18's output is a rank average over 4 seeds of one
  config (monotone-equivalent members), so no cross-event information is lost. B2 (between-event audit) found the
  shipped blend at its lambda* = 1.0 optimum with calibrated cohorts; the r14 xendcg result says the same for the
  single model. Free rider for B15: run J18's val file through `tools/loop/mg_b2_between.py` (10 min) so the number is
  written down. Not queued on its own.

## F8. Final mode vs val mode: three asymmetries, one unvalidated (rank 4, idle box only -> B18)

- (a) Round scaling: family.py x1.42 (`:208, :231`), xfam.py x1.1 (`:69`), pipeline.py x1.1 (`:970, :1053`), J18 850 =
  600 x 1.42. With n* ~ x1.26 per doubling (lcurve) and 2.1x rows, x1.3 is the estimate; x1.42 overshoots onto the
  plateau (safe), x1.1 undershoots by ~15 % (pipeline/xfam paths; no pool family uses them now).
- (b) Every blend weight, gate decision and n* was fitted on models trained on 3 frames (days 1-3, as-of-C4 features);
  the shipped finals are trained on 6 frames with as-of-C7 features. L33's e_ts cross-fit (early -> late +0.00023,
  late -> early +0.00032, PASS) covers weight stability *within* the val day, not the 3 -> 6-frame jump; J17 covers it
  for rglgb only (+0.00004). Families whose strength scales with click volume (item-vector heads: +0.009 within per
  doubling) should gain more at C7 than count-based ones, so the C4-fitted weights may under-weight them on the board.
  No direct measurement exists and none is possible on labels; the proxy is a VAL_DAY=6 re-run (frames 1-5).
- (c) Feature parity (RATES per-day counts `pipeline.py:596-602`, hrs_since_cut windows, click-log completeness) was
  audited clean (R5 r9_parity: all 141 columns, eval jump matches val's within 0.17 IQR).
- Pre-test B18 (idle box, ~1.5 h, not < 60 min): VAL_DAY=6 cache of the K24 lineage (fam2.sh with VAL_DAY=6, ~30 min),
  `box/family.py` control (n* at 5 frames vs 460/410 at 3: predicted x1.19) and J18 columns at days 1-5 + head (~25
  min); report n* ratio, the standalone order of {tsfx24g recipe, J18, l15_l14hg head if cheap} vs their VAL_DAY=4
  order. **PASS (action): n*(5)/n*(3) outside [1.10, 1.45] -> set GROW to the measured exponent and rebuild the two
  heaviest finals (tsfx24g, J18); or a standalone order flip >= 0.0005 -> refit the Caruana weights with that family's
  weight shrunk toward the 5-frame order. Otherwise DEAD (write the number, stop).** Expected board effect +-0.0001.
  Leak: VAL_DAY=6 labels are train labels; nothing eval.

## F9. Leak / hygiene check on the all-blocks frame (no action beyond an assert)

- `data/final_cols.txt` (a local 149-column SLATE=1 cache) contains `pool_cos_all`, `cooc_cos_all` + `_dmax`, which
  read eval slates (`pipeline.py:533-537` comment: "our leak rule forbids"). `xfam.py:79` always drops them;
  `family.py` (DROP default "") and `mg_head.py` with `XCOLS='.'` would take them if present. The box caches are built
  by `fam2.sh` BASE without SLATE, so they are 141 columns and clean (box4: "val LightGBM 0.81256 = box1's sf K24
  0.81257"). Recommendation: one assert in family.py / mg_head.py that no column matches `^(pool_cos|cooc_cos)_all`.
  Status: no leak in any shipped file as far as the cache recipes show.

---

## What this audit did not cover
No box logs (gitignored), no per-column gain tables for J18 (box2 logs only), no CatBoost/XGB re-check (J19 dead).
The learner, the frames, the objective family (listwise) and the round rule are measured; the untested residue is the
J18 head's own configuration (B15, B16), the exact MNL objective (B17) and the 3 -> 6-frame validation gap (B18).
Honest total if everything passes: +0.0003..+0.0008 single-model val, +0.0001..+0.0002 on the pool. The +0.004 gap to
the leaders' single model is not in this pipeline's training loop; it is in the estimators that feed it (F3 §1, PANEL).
