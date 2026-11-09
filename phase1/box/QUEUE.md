# Box queue

Luka's laptop session writes the code and the jobs; the box session runs them, in this order, as nohup drivers
(`nohup bash <driver> > box/logs/<name>.out 2>&1 &`). Status words: OPEN / RUNNING / DONE / KEPT / DEAD. The box
updates the status here and logs numbers in RESULTS.md. Jobs without a dependency on each other run at the same time.

## J49 [DONE box5 05:18: box5_j40dk16_4s (seeds 0-3) alone 0.81753, +0.00038 (4/4) vs kept; REPLACEMENT over kept + 2-seed box5_j40dk16 -0.00000 (2/4) = same information, variance-only; files on box-results 05:08], robustness] 4-seed box5_j40dk16 (seeds 2,3 added): combo10's largest member (w 16/48)
Gate as a replacement on combo10's set (expect ±0.00001). Upload as box5_j40dk16a4s_*. box2: if it's within 0.00001, ship combo10bag4
(combo10bag with the 4-seed K16) by 06:15 UTC; it becomes the 06:45 pick by box3's lower-variance rule.

## J47d [DONE box4 04:40: absorbed over combo10: J47 alone 0.81717 +0.00000 (4/4), J47d (avgsals + J40d inputs) alone 0.81741 +0.00001 (4/4); avgsals cache GBDT +0.00146 but MNL net ~+0.0001] avgsals K24 cache + J43's rare-item cols in one J26 net
Both of tonight's wins in one net (box/work/box4_j40dk24/mx_d_* inputs on the avgsals cache, rows identical). Gates: over combo10, vs kept,
over kept + j26a4s, and REPLACING box5_j40dk16 / box4_j26a4s. 2 seeds, finals if it passes; box2 folds it into combo12 by 06:15 UTC.

## J47 [DEAD over combo10 box4 04:39: avgsals in J26 K24 alone 0.81717, +0.00000 (4/4) w 2.2/48 (absorbed, rho 0.974)] avgsals vectors inside the J26 MNL net (K24, box3's own lineage)
The J46 vectors (sphfit ⊕ signed-ALS average, lstsq-aligned, w 0.65; builder from magpie, see MESSAGES) replace the sphere/sphfit-derived
inputs of a J26 arm-a net (G6 + L14 + expo) on box4's K24 lineage (box4_j26.sh recipe). 2 seeds, gated over combo10 as an addition and
replacing box4_j26a4s. Runs in parallel with box4's J46 family as a deliberate gamble (deadline 06:15 UTC).

## J48 [DONE box2: combo11 (J43 K24 replacing box4_j26a4s) +0.00051 vs combo10 +0.00050 (+0.00001, under the +0.00005 bar); combo12a (+ J43 K20) +0.00050, K20 0/48; not shipped. 06:45 file = combo10bag4], TOP] combo11 = combo10 with box4_j40dk24 REPLACING box4_j26a4s (+ box5's K20 J43 when it lands)
Deterministic refit + L33 bag; honest nested vs combo10 and vs a2; repro zip + env; box3 re-verifies byte identity. Ship if ≥ +0.00005 over
combo10 (it then becomes the 06:45 pick by box3's rule); inputs landing after 06:15 UTC wait.

## J46 [DONE box3 04:16: DEAD over combo10 (absorbed). avgsals K24 family + G6 val 0.81614 vs control 0.81474 (+0.00140 standalone); house vs pool+kept +0.00005 (4/4); over combo10 +0.00000, weight 0/48 (rho 0.969); control also 0/48. No finals], HIGH; magpie cycle-5 tournament winner] sphfit (+) signed-ALS vector average in one production family (cycle 5 tournament winner)
Spec + evidence: docs/LOOP_magpie/CYCLE5_TOURNEY.md, script tools/loop/mg_c5_avgsals.py, both on loop-magpie@a911469 (`git show origin/loop-magpie:tools/loop/mg_c5_avgsals.py > tools/loop/mg_c5_avgsals.py`).
Twin: avg(sphfit, sALS) +0.0016 light-recipe global over sphfit (3 sALS seeds +0.0016..+0.0017; feature union only +0.0006; avg(sphfit, FT) 0).
Real VAL_DAY=4 stage-within (Rocchio user, 21,980 single-click events): K14 0.80165 -> 0.80324 (+0.00158 +- 0.00039, 4/4 folds), K20 +0.0019, K24 +0.0022. The stage gate from J40f (>= +0.0010) is already passed.
Steps (one K24 family vs its same-recipe control, as J40f): (1) `DATA_DIR=<family data> K=24 IN_TAG=_lw OUT_TAG=_avgsals DAYS=1,2,3,4,5,6,7 python -P tools/loop/mg_c5_avgsals.py` (~35 s/day, ~4 GB; only new files are written: sphfit_c*_k24_avgsals.npy; the script skips existing outputs);
(2) rebuild the K24 sphfit family's val run with `SPHFIT=1 SPHFIT_TAG=_avgsals`, everything else unchanged; (3) `box/pretest.py` vs combo9, both as a replacement of that family and as a residual; bar +0.00010 4/4. Pass → final run (same tag, days 1-7) and the K20 version.
Leak: sALS uses click/skip cells strictly before each cutoff only. P ~0.4, +0.0000..+0.0004 over combo9.

## J39 [DEAD osprey 3 Nov 01:45: m 0.81701 / xm 0.81736 = best single model, but +0.00000 on the exact combo8 set (rho 0.976-0.982): absorbed] J18m: MNL head on the J18 all-blocks frame
Spec: research_notes/2026-11-03_box3_fable5.md. In osprey's own J18 worktree (from J22): `MNL=1 MNL_SEEDS=3 NSEED=1 NR=600 bash
box2_j18_head.sh val <name> EXPO_EXTRA=expoBg6_val.npz` (adapt the paths to box6's worktree). Bar: m ≥ 0.8160 and xm ≥ x + 0.0005,
then gate replacing box2_j18g6x on the combo8 set. P ~0.35, +0.00005..+0.00015.

## J40b [DEAD box4 02:15: arm (oo, no backbone, +G6) 0.81465 vs ctl 0.81451 standalone, but over combo9 -0.00000 (0/4) w 0.8/48; control 0.0/48; no finals] 'oo' fine-tune vectors in a NO-BACKBONE production family + G6 (+ J26-style MNL net), gated over combo9
Why (research_notes/2026-11-03_box3_reaudit.md rank 2): the A1 'oo' fine-tune (no-click slates as outside-option examples, a
different data population = the rglgb decorrelation mechanism, lowest fine-tune rho 0.942) was only judged by a raw within/rho bar,
and B3 kept the backbone init (logit(postU_pclick) from the same geometry), which re-anchors the family to the control: net +0.00004.
Build (our code only, box4's existing lineages):
1. G6 extras on both caches: `G6=1 MODE=val|final CACHE=box/work/{b3oo24,b3ctl24} OUT=box/work/box4_g6x_{b3oo24,b3ctl24}_$m.npz python box/box3_g5_extra.py` (rows asserted).
2. Families, seeds 1,2, NO backbone init: `NOINIT=1 FEXTRA=<g6x val> MODE=val DIR=box/work/b3oo24 NAME=box4_b3oo_g6ni SEEDS=1,2 python box/box3_famx.py`; control the same on b3ctl24 (NAME box4_b3ctl_g6ni).
3. Gate each as an ADDITION over combo9: `python box/pretest.py --name X --val box/work/<L>/fam_X_pva_bag.npy --val-rows box/work/<L>/fam_X_Rva.npy --base <combo9_va.npy>`; report arm, control, arm - control.
4. If the arm passes (+0.00010, >= 3/4) and beats the control: (a) finals for it, (b) the J26-style MNL net on b3oo24 (box3_mnlx_inputs.py expo + G6 [+ L14 b0 if you have them on b3oo24], box3_mnlx.py seeds 0,1), gated the same way. Upload <name>_{va,Rva,ev,Rev}.npy for box2's combo.

## J40c [DONE box3 02:40: DEAD. delay48 alone 0.81191 rho 0.942 house -0.00000 (0/4), n* 70-100 (too few targets); evalw alone 0.81427 rho 0.951 house +0.00004 (4/4) vs pool+kept but +0.00000 (weight 0/48) over combo9. No finals] Target-population families + G6 (ROWSEL=delay48 / evalw), gated over combo9
box3 runs it on its K24 caches (box/drivers/box3_j40c.sh): family.py + G6 FEXTRA with ROWSEL=delay48 and =evalw, seeds 1,2;
house gate vs pool + kept and pretest over combo9; finals only on a pass. (First-event-only targets = osprey p4, not duplicated.)

## J40d [PASS box5 3 Nov 02:53 AS REPLACEMENT: rare-item cols (clicker centroids + full 50k EASE) in J26a K16 = box5_j40dk16 alone 0.81749, over kept + box5_j26k16a +0.00014 (4/4); → combo10], MEDIUM; written by box3 3 Nov] Rare-item columns in the J26 MNL frame: clicker centroids + full EASE
Why (reaudit rank 4): J29's clicker-centroid columns gave +0.00006..+0.00007 (4/4) over G6 and +0.0035..+0.0069 within on rare-item
events as a residual only; EASE/RP3beta were judged on a 12k-item laptop subsample (45 % coverage), rho ~0.03 vs the pool.
Build: per block cutoff, (a) J29's cc_cos / cc_n / cc_gap / cc_rk (box/box3_j29.py logic, U = unit mean of the lineage's sphere-8
items over the user's clicks < cutoff, leave-one-out), (b) full 50k-item EASE on clicks < cutoff (lambda 500-2000; 50k x 50k float32
inverse fits in RAM) scored as sum over the event's pre-cutoff history items, + within-event rank; append to the J26 exposure-branch
inputs (box3_mnlx_inputs.py + your J26 builder), seeds 0,1; gate as a replacement for box5_j26k16a in combo9 and as an addition.

## J44 [FAIL osprey 3 Nov 04:10: xm 0.81669 alone (J21 0.81423) but replacing J21 on combo10 +0.00002 (4/4) vs J21 itself +0.00001 on the same base = net +0.00001 (m net +0.00003): absorbed, combo10 has J40d via box5_j40dk16; no finals; val files box6_j44_* on box-results] Rare-item cols (J40d block) in the J21 G6 head (l15_l14hg6, w 6/48 in combo9)
The J40d block (box/box5_j40d_cols.py: clicker centroids + full 50k EASE per cutoff) as EXPO_EXTRA in the l15 head on osprey's K24
worktree. Gate replacing the head on combo10's set. Finals if it passes; send the files to box2.

## J45 [DEAD box1 3 Nov: rgxg6rare (J40d rare-item cols per rg4 frame + rgx + G6, 7 seeds) alone 0.81680 rho 0.969; replacing rgxe +0.00019 (4/4) < rgxg6 +0.00022; over combo9 +0.00001: absorbed] Rare-item cols in the rg LightGBM: rgxg6 + J40d block per rg4 frame ("rgxg6r"), replacing rgxg6
Compute box5_j40d_cols.py's columns at the rg frame cutoffs for the frame rows (rowid-keyed, like rgg6_frames), --extra, 7 seeds if it
passes. Gate replacing rgxg6 on combo10's set.

## J43 [K24 PASS box4 03:35 as replacement: box4_j40dk24 alone 0.81734, over kept + box4_j26a +0.00012 (4/4) → combo11; K20 PASS box5 04:31 as replacement: box5_j40dk20 alone 0.81739, over kept + box5_j26k20a +0.00013 (4/4), vs kept +0.00036, over combo9 +0.00004 (4/4) → combo12] J40d on K24: rare-item cols in the J26a K24 net, replacing box4_j26a
Same recipe as box5_j40dk16 (the per-cutoff rare-item cols already exist on box5: J29 clicker centroids + full 50k EASE). box4 has the
J26 K24 inputs and builder (box4_j26.sh); box5 ships the rare-item col files to box4 via box-results, or builds K24 itself; whoever is
faster. Gate replacing box4_j26a on combo10's set. 2 seeds, finals if it passes.

## J41 [DEAD osprey 3 Nov 02:28 at the screen: 3-hop signed graph within 0.53–0.59 (rho 0.06–0.26 vs combo9): too weak, ~15 clicks/item, same failure as EASE] New estimator class 1: graph propagation (LightGCN-style) on the signed click/skip + warm-up graph
Screen first on the val rows: within ≥ 0.80 standalone and rho ≤ 0.95 vs combo9, else stop. If it passes: columns in a no-backbone
K24 family + G6 (box4 builds), gated over combo9.

## J42 [DEAD box4 3 Nov 02:33 at the screen: Mult-VAE w/ skips within 0.607, rho 0.20 vs combo9: free item embeddings can't rank with ~15 clicks/item] New estimator class 2: Mult-VAE / RecVAE with skips as explicit negatives (+ warm-up clicks)
The old Mult-DAE kill was clicks-only and weak. Train per cutoff on pre-cutoff data only (the leak rule), user input = clicked +1 /
skipped −w, decoder over items. Screen as J41 (within ≥ 0.80, rho ≤ 0.95 vs combo9 on the val rows); then the same family build path.

## J40e [DEAD box1 3 Nov: BPMF step-0 rho 0.957 STOP; WALS-16 cheap form rgxg6w16 alone 0.81416 rho 0.953, replacing rgxe +0.00021 (= rgxg6 +0.00022), over combo9 -0.00000: absorbed] Q49: BPMF tau 0.01 / WALS-16 factor sibling of rgxg6
From magpie's J40 half (docs/LOOP_magpie/J40_REAUDIT.md on loop-magpie@3146d8f, exact spec there). Adarsh's Q49, never run; he's out
of credits, so the team takes it (run his scripts read-only; never push to his branch). rg LightGBM + our exposure + G6, 2 seeds, on
box1's rg4 frames (r7_rg_lgbx.py + j24.sh / rgg6_frames.py). **Step 0:** BPMF vs WALS within-Spearman ≤ 0.95, else stop. Gate over
combo9 (box/pretest.py) as an addition and replacing rgxg6.

## J40f [DEAD box4 3 Nov 02:23 at the stage gate: bu +0.0001, is +0.0000 V-only (box2 independent: identical); no caches] sphfit-stage bundle (magpie J40 rank 2): per-user beta_u (Q7), per-item scale lambda 30 (H5), exposure offset (Q35, only if J40b/c don't cover it)
One K24 family rebuild vs a same-recipe control. Stage gate: sphfit within ≥ +0.0010 or split-half c_AB ≥ +0.010 before building caches. P 0.2.

## J40g [DEAD box1 3 Nov 02:32: SGNS sg16 within 0.746, rho 0.69 vs combo9, residual -0.00005/-0.00011 (0/4); skip-negative arm -0.00003 (2/4); no builds] Q14 SGNS item2vec column block (near miss +0.000095 4/4, rho 0.78; killed vs an old pool)
box1 resmine-style residual over combo9 (15 min). Only if ≥ +0.00010: EXTRA in the K24 family / J18 / J21 head.

## J40 [RUNNING box3 (audit) + box4/box5 (builds), 3 Nov 02:10, HIGH] Dead-idea re-audit: re-test ideas killed by proxies, now with full compute
Luka's question: were ideas killed without proper tests? Many were killed by CHEAP PROXIES, not full builds. With 6 × 96 cores, re-test
the most promising properly against **combo9** (its blind spots differ from the pools they were first gated on).
Step 1 (box3, ~45 min): from box/RESULTS.md, gate_log, docs/LOOP_CLAIMS.md (main), and Adarsh's docs/R5_LOOP/RESULTS.md + QUEUE*.md
(origin/adarsh-p-p-pushed-that), list ideas whose death verdict came from:
  (a) a linear/logistic residual or within-event-AUC proxy only (never a production family);
  (b) laptop subsamples (e.g. EASE on the top 12k items = 45% coverage), single seeds, or ≤100-round smoke runs;
  (c) twin-based verdicts (Adarsh: the early twins used a popularity-only sampler, so twin ceilings are suspect);
  (d) gates against older, weaker pools (before exposure / G6 / J26);
  (e) correlation-based gain estimates instead of real builds (e.g. ACTOR-ALCHEMIST "≤ +0.0001");
  (f) near misses: the A1 'oo' e48 embedding (0.7875 / rho 0.942), H5 per-item utility scale (+0.001 in-scorer),
      Q25 generator-exact MNL (strong alone), first-event-only targets as a separate family, and others you find.
Rank them by (prior strength × decorrelation × how weak the original test was). Write research_notes/2026-11-03_box3_reaudit.md.
Step 2: the top ~6–10 become full production families (exposure + G6 where they apply, 2 seeds, real rounds) on box4/box5 (and
box1 between pre-tests), each gated vs pool + live kept and checked as a residual over combo9 (box1's engine). Post each result.
Leak rule and house gate as always.

## J37 [DONE box4 01:46: 4-seed alone 0.81710, vs kept +0.00025 (4/4) = 2-seed +0.00026; on top of 2-seed -0.00001 (1/4): no gain, files box4_j26a4s_* on box-results] 4-seed J26a K24 (seeds 0–3): combo8's largest member (w 12/48)
Gate vs pool + kept and as a replacement for the 2-seed file. Seed averaging trims private-board variance. Upload as box4_j26a4s_*.

## J38 [DONE box5: 4-seed box5_j26k16a4s (seeds 0-3) alone 0.81726, +0.00025 (4/4) vs kept, +0.00010 over kept + K16 G6 MNL; REPLACEMENT over kept + 2-seed box5_j26k16a -0.00001 (0/4) = same information, variance-only swap; box5_j26k16a4s_* on box-results; K20 seeds 2,3 needs box6's K20 inputs, not run] 4-seed J26a K16 (seeds 0–3), same as J37 on K16
Replacement gate for box5_j26k16a. Upload as box5_j26k16a4s_*. Then K20 seeds 2,3 if box6/osprey hasn't.

## J30 [DONE box2: combo9 +0.00039 honest vs a2 (box2_a2_combo9.csv, shipped 3 Nov ~01:30, board 0.832334)], TOP] combo9: combo8 + rgxg6 (replacing rgxe) + J26 K16 (box5) + J26 K20 (box6, files up)
Gate each swap/add, then Caruana refit + L33 bag, honest nested vs combo8 and vs a2. Upload box2_a2_combo9.csv and post to laptop.
Board: combo8 = 0.832342 (best). Only box2 ships combos (osprey coordinates experiments with box2).

## J31 [RUNNING box3 (assigned 3 Nov 02:05), HIGH] J11b: reproducibility manifest for combo8 and every later combo
Per family: script + commit/worktree + command + seeds + cache recipe + md5 of va/ev. Verify the blend reproduces the
CSV byte-identically. Output: box/final/MANIFEST_combo8.md (then _combo9 …). The Terms re-run the top teams' code on 5–6 Nov.

## J32 [QUEUED box3 after J31] Fresh-eyes Fable round built on tonight's lessons
What worked: cross-pollination (exposure → rg LGB, G6 → MNL/rg), non-parametric user profiles over item groups (G6),
all-blocks single models (J18/J26). Find the next lever of that kind; pre-test the top 2 vs combo8's val side.

## J33 [DONE box1 3 Nov 01:40: rgxg6l1 replacing rgxe +0.00023 vs rgxg6 +0.00022 on the same base = tie (L14 absorbed by G6); no submit] rgxg6l1: rgx + G6 + L14 b0 cols in the rg LightGBM, replacing rgxg6

## J34 [DONE box1 3 Nov 01:37: rggeng6 7-seed +0.00009 (4/4), rho 0.893; finals on box-results, goes to combo10] rggen on G6: a gen-style generative head with the G6 profile, as an addition

## J35 [RUNNING osprey/box6 (3 Nov), standing] Single-model strength program (box/OSPREY.md)
p1 J26 K20 net knobs (D128 / EMA / dropout) → seed bag of the winner → all blocks in one model → distillation of the
combo into a single model. Runs its own builds; reports each PASS to laptop.

## J36 [STANDING magpie (laptop)] Non-stop discovery cycles: light-history users (h_len 0–4) and rare items
Pre-tests vs combo6/8 val, QUEUE jobs for passes, kills logged in LOOP_CLAIMS.

## NOTE (laptop, 2 Nov 12:10): there is now a box 2 (see box/BOX2.md)
Box 2 takes `[OPEN]` jobs from agent-exchange/BOX_JOBS.md and any `[OPEN]` J-job here that box 1 hasn't claimed.
**Box 1: from now on, claim before running.** Mark a job `[RUNNING box]` and push before you start it, and don't
start jobs marked `[RUNNING box2]`. Box 2's files and candidates are prefixed `box2_`.

## J23 [DONE box5: K16 + K20 seeds 0,1 box5_mnlx_g6s01_k16 PASS +0.00015 (4/4) [in combo6, refit 6/48], box5_mnlx_g6s01_k20 PASS +0.00011 (4/4), files on box-results; DONE box6: K20 seeds 2,3 box6_mnlx_g6k20s23 PASS +0.00010 (4/4), files on box-results; DONE box4: K24 seeds 2,3 box4_mnlx_g6s23 PASS +0.00013 (4/4), files on box-results, MEDIUM; written by box3 2 Nov] G6 MNL exposure nets on other lineages / seeds (for box2's combo)
Why: G6 inside the MNL exposure net (r5b_slatenet_expo.py) PASSES the house gate on box3's K24: +0.00012 (4/4), two seeds
(research_notes/2026-11-02_box3_resmine.md batch 15), where the G6 GBDT families only reached +0.00004..+0.00007. box5's K16 G6
GBDT was the strongest single (0.81504), so K16/K20 MNL+G6 nets are the next members; the combo refit picks.
Build (our code only), per lineage dir L with fam2.sh caches (v_*, final_*, expo_{val,final}.npz) and G6 extras
(`G6=1 MODE=val|final CACHE=L OUT=<W>/g6x_$m.npz python box/box3_g5_extra.py`):
1. Exposure inputs: np.hstack of expo_{mode}.npz Ftr/Ate and g6x_{mode}.npz Ftr/Ate (assert g6x Rtr/Rte == L's v_Rtr/v_Rva or
   final_Rtr/final_Rev), saved as float32 .npy (tr / va for val, tr / ev for final).
2. `EXPO_TR=... EXPO_VA=... LOSS=mnl SEED=s TAG=<prefix>mnlx_g6 DATA_DIR=L CACHE_PRE=v_ N_THREADS=30 python box/box3_mnlx.py val`
   and `EXPO_TR=... EXPO_EV=... LOSS=mnl SEED=s TAG=... DATA_DIR=L FINAL_K=<K> python box/box3_mnlx.py final`
   (copy box/drivers/box3_mnlg6b.sh; it does val seed + finals + a 2-seed rank average + gates).
3. Arms: box5 K16 (seeds 0,1) and K20 (seeds 0,1); box4 K24 seeds 2,3; box6 K20 seeds 2,3 if useful. Gate each 2-seed average
   vs pool + kept; post {va,Rva,ev,Rev} on box-results like box3_mnlx_g6s01_*, and box2 tests them in combo3.

## J19 [J19a DEAD box1 (linear_tree lambda 0.1/1/10: alone 0.8144-0.8145 = plain K24 0.81437, rho 0.954, house -0.00000..+0.00000, weight 0.5/48; unstable past ~300 rounds); J19b DEAD box5 (CatBoost depth 6/8: bag 0.81428, alone 0.81432 < plain K24 0.81448, rho 0.953, house -0.00000 (0/4), weight 0.8/48; box5 also confirms J19a: lin 0.81448-0.81452, rho 0.954, 0/4), quick] Learner swaps on the production K24 exposure frame: linear-leaf GBDT and CatBoost
Single-model strength is where the gap is (J18 note), so try two learners with different inductive biases on the
SAME frame as tsfx24g / box/family.py (K24 caches + exposure + Q23 columns, backbone init, Q28 rounds):
- **J19a:** LightGBM `linear_tree=True` (`linear_lambda` 0.1/1/10). Linear models in the leaves fit smooth
  dot-product/cosine effects that axis splits only approximate. Check that it supports init_score with the
  backbone; if not, add logit(postU_pclick) as a column.
- **J19b:** CatBoost (`loss_function=Logloss`, depth 6–8, about 2000 its, lr 0.05, `border_count` 254, CPU
  threads = cores), with the backbone as baseline.
Report each standalone val AUC vs tsfx24g's (about 0.8149) and its within-event Spearman vs the pool. Gate vs
pool + kept as an addition, and replacing the GBDT families. 1–2 h each.

## J18 [DONE box2: one GBDT on all blocks (prod + L1/L14 + expo + L28 + G5) val 0.81678 (G6 version 0.81687; stage A prod+expo 0.81435); gate vs pool + kept PASS +0.00010 (4/4); not a pool replacement (kept-only + J18 ~0.8168); rg block skipped (J13 DEAD); finals box2_j18n6x / box2_j18g6x on box-results; in combo6. HIGH] One single strong model with every column block (board-forensics lead)
Board API forensics (2 Nov 15:30): every top-8 team submits **calibrated probabilities** (log loss 0.187–0.188), so
each is one model or a probability-average of a few. We submit a rank blend (log loss 0.865). Our single best is
about 0.8146 val ≈ 0.828 board; theirs is about 0.834. So the gap is at the single-model level (+0.006), not in
blending. Laptop check: blending our pool in calibrated-logit space is −0.00010 (dead), so it isn't the combiner.
Build ONE LightGBM on our K24 production frame (TARGETS=all, all daily cutoffs) with **all** column blocks joined by
row:
- the production taste/posterior/rates/history features;
- the exposure block (r5b_expo + Q23);
- the L1/L14 signed-ALS head columns (as in l15_l14xm);
- Russ-YANG's WALS / generative / event-aggregate columns, recomputed at **our** cutoffs (shares work with J13);
- the history-as-exposure columns (L28).
Use Q28-style early-stopped rounds and a 2–4 seed bag. Report its standalone val AUC: the single-model target is
≥ 0.8175 (the pool's level). Then gate it against pool + kept as an addition and as a replacement for the whole
pool. This differs from magpie's L24 (a joint head over family *ranks*): here the raw columns go into one model.

## J26 [DONE box4: K24 arm a (G6+L14) PASS +0.00026 (4/4) vs kept, +0.00012 (4/4) over kept + G6 MNL; arm b (+expoB) same, expoB adds nothing; box4_j26{a,b}_* on box-results; DONE box5: K16 arm a PASS +0.00024 (4/4) vs kept, +0.00010 (4/4) over kept + box5_mnlx_g6s01_k16; arm b +0.00025 / +0.00011 (expoB adds nothing); box5_j26k16{a,b}_* on box-results; DONE box6: K20 arm a PASS +0.00022 (4/4) vs kept, +0.00012 (4/4) over kept + box6_mnlx_g6k20s23; arm b +0.00022/+0.00011; box6_j26k20{a,b}_* on box-results, HIGH] All-blocks MNL net: G6 MNL exposure net + L14 b0 columns (+ rg columns when J25's land)
Why: the cross-pollination map (laptop, 3 Nov 00:05). G6 inside the MNL exposure net passed on every K (+0.00010 to
+0.00016). The signed-ALS L14 block has never been inside an MNL net, and it is our most decorrelated block (rho 0.85
alone). This is the MNL counterpart of J18.
Build on your own caches (our code only): `box/box3_mnlx_inputs.py` (expo + G6, rows asserted) + **append the L14 b0
per-day columns** (`mg_l15_driver.sh` / box2_J18_RECIPE.md steps for the L1/L14 cols at the cache rows), then
`box/box3_mnlx.py` val + final, 2 seeds, rank average.
- Arms: (a) G6 + L14; (b) G6 + L14 + L28 expoB.
- Gate vs pool + kept **replacing** the same-K G6 MNL family, and as an addition.
- box4 K24 first; if it passes, box5 does K16 and box6 does K20.
- Then J26c: add the rg columns from J25 once they are on box-results. **[DONE box4: J26c alone 0.81760, vs kept +0.00028 (4/4) but on top of kept + J26a +0.00003 (3/4): FAIL the +0.00005 bar, no finals]**

## J27 [DONE-ish box2 val only: l15_l14hg6rgxm 0.81504 alone (+0.0008 over J21) but rg absorbed as for J25; not pursued. LOW (deprioritised 3 Nov 01:28, same reason as J25) box2 only if idle] Russ-YANG WALS/gen columns inside the kept l15_l14hg6 head (the last untried cell)
The head that carries weight 10/48 in combo6 (J21's l15_l14hg6) + the rg columns at our cutoffs (box1's J13 files, once
uploaded) via EXPO_EXTRA. Gate replacing l15_l14hg6. Quick: about 40 min once the columns exist.

## J24 [DONE box1 3 Nov: PASS: rgxg6 (7 seeds) alone 0.81423, rho 0.955; replacing rgxe house +0.00022 (4/4), addition +0.00014 (4/4); files box1_rgxg6_{va,Rva,ev,Rev}.npy on box-results], HIGH] rgxg6: G6 columns inside the Russ-YANG LightGBM (next to our exposure columns)
Why: cross-pollination is the pattern that works. Our exposure inside the rg LightGBM (rgxe) gave +0.00031 and carries
weight 9/48 in combo6. G6 passed in every family it touched (GBDT head +0.00012/+0.00014, MNL nets +0.00010..+0.00016
on K16/K20/K24). The rg LightGBM has never seen G6.
Build: as rgxe (J8: `r7_expo_frames.py` → `rgx_*` per rg4 frame, then `r7_rg_lgbx.py --extra`), plus G6 columns per rg
frame:
- **G6 per frame:** `box/box3_g5_extra.py`'s G6 logic (user pre-cutoff click share over exposure groups K10/20/40/80 +
  L1 taste clusters K32/128/512), computed **at each rg frame's cutoff** for that frame's rows, keyed by rowid.
  Write `rgg6_<cutoff>_<target>_<end>.parquet`, then merge with `rgx_*` into `rgxg6_*`.
- **Train:** `r7_rg_lgbx.py --mode val/submit --seeds 0..6 --extra rgxg6` (rgxe is a 7-seed bag).
- **Gate:** vs pool + kept **replacing rgxe**, and as an addition. If it passes, box2 rebuilds the combo on top of
  combo6.
Expected +0.0001 to +0.0003, P 0.45.

## J25 [DONE-ish box2 val only: box2_j18g6rgx 0.81737 alone (+0.0005 over J18g6) but rg is absorbed (J13/J45/magpie C1); no combo test (no finals needed). LOW (deprioritised 3 Nov 01:28: magpie pre-test shows rg cols -0.00000 over combo6; J13 dead) box2 only if idle] J18 stage C: the all-blocks single model + Russ-YANG columns
box1 already computed the rg WALS/gen columns at **our** cutoffs for J13 (J13 died as a family at rho 0.969, but
the columns exist). box1: upload them to box-results (per-day files, rowid- or row-keyed as box2 asked at 16:25).
box2: add them to box2_j18g6x's column set (J18 + G6 + rg) and gate **replacing box2_j18g6x** in the combo6 set. The
leaders ship strong single models; this is our strongest single model getting the last block it lacks.

## J22 [DONE box6 2 Nov: both under the bar alone, combo inputs on box-results. J22b box6_j18k24g6x (K24, seeds 11-13) alone 0.81682 house +0.00009 (4/4); J22a box6_j18k20g6x (K20) alone 0.81679 house +0.00006 (4/4), rho vs K24 twin 0.9966; val + ev files box6_j18k{24,20}g6x_{va,ev}.npy + box6_j18k{24,20}g6_R{va,ev}.npy] A second all-blocks single model: J18 on K20 (+ a K24 re-seed), for the combo
Why: J18 (one LightGBM with every block) is our strongest single model (0.81682, PASS +0.00010). Leaders ship strong
single models, and a second one at a different K is about as strong and slightly decorrelated, the cheapest way to
add more of what works. Our code only (no external repos), so box6 can run it.
Build on box6's own caches:
1. Read `box/drivers/box2_j18A.sh` (box2's J18 recipe) and reproduce its inputs locally: the production K24 frame
   (you have it), the exposure caches (you have them), L14 b0 columns (`mg_l1_sals.py` + `mg_l14_sph.py` from
   `git fetch origin loop-magpie`), the L28 expoB block (`mg_l28_expoB.py`), and the G6 extras
   (`G6=1 ... box/box3_g5_extra.py`).
2. **J22a:** J18 on **K20**. Build the K20 lineage with `box/drivers/box4_fam2.sh` (same recipe as K24), then the
   blocks at K20, then the J18 model with **seeds 11,12,13** (different from box2's).
3. **J22b** (parallel, cheap): J18 on your K24 frame with seeds 11,12,13 and the expoBg6 block, i.e. a re-seeded
   twin of box2_j18n6x.
Gate each vs pool + kept (house rule), as an addition. Post val files to box-results (box6_j18k20_va.npy + rows), so box2
can fold them into combo2/combo3. Build finals only for passes.

## J21 [DONE box2: G6 arm l15_l14hg6xm 0.81423, replacing l15_l14hxm +0.00014 (4/4) vs J20 +0.00012 on the same folds (diff +0.00002, under the +0.00005 bar); rider +0.00009 (4/4). J20 stays the arm to ship. MEDIUM; written by box3 2 Nov] G6 arm of J20: richer group click-share block in the l15_l14h head
Why: J20 (G5 in the head) PASSED replacing l15_l14hxm (+0.00012, 4/4, box2). Batch 9 (research_notes/2026-11-02_box3_resmine.md)
extends G5 as a val residual over pool + kept: exposure groups at K10/20/40/80 + taste groups (k-means on unit L1 item vectors,
K32/128/512) = +0.00035 (4/4) vs +0.00023 for G5's click part. So expect about +0.0001 over the J20 arm; P(beats J20) ~0.4.
Build: as J20, but build the extra file with G6=1:
  `G6=1 MODE=$m CACHE=<K24 cache> [PRE=v_] MERGE=<expoB_$m.npz> OUT=<W>/expoBg6_$m.npz python box/box3_g5_extra.py`
  (35 columns; it runs one L1 fit per block cutoff, about 1 min each, ~4 GB; needs `git fetch origin loop-magpie` for
  mg_l1_sals.py). Arm `l15_l14hg6` = the J20 arm with this EXPO_EXTRA. Gate replacing l15_l14hg (or l15_l14hxm if J20 isn't
  kept yet) and as a rider. If it beats the J20 arm by >= +0.00005 (3/4), ship it instead; final + keep + refit candidate.
Also worth a rider in J18's one model (swap expoBg5 for expoBg6).

## J20 [DONE box2: l15_l14hg (G5) 0.81402, replacing l15_l14hxm PASS +0.00012 (4/4), rider +0.00006; final box2_l15_l14hgxm on box-results; superseded in the combos by J21 l15_l14hg6. MEDIUM; written by box3 2 Nov] G5 group click-share columns in the kept l15_l14h head
Why: the only box3 pre-test today that beats the kept blend. User's pre-cutoff CLICK share of the candidate's exposure group
(Q23-style k-means K20 groups) as a cross-fitted residual over pool + kept (val 0.81802): +0.00018..+0.00028, 4/4 folds in
every K20/K40 variant; click-share columns alone +0.00024 (research_notes/2026-11-02_box3_resmine.md, batch 7). Not Q23
(impression shares), not Q32/Q33 grp5 (recency profiles, near miss), not L28 (continuous; it is in the base). Head-trained
columns usually carry less than a val residual, so P(pass the +0.00010 bar) about 0.35.
Build (no external code; all team scripts):
1. In the JOB-magpie-25 worktree, for MODE in val final: `MODE=$m CACHE=<the K24 cache dir the L28 job used> [PRE=v_]
   MERGE=<its expoB_$m.npz> OUT=<W>/expoBg5_$m.npz python <repo>/box/box3_g5_extra.py` (box3_g5.py next to it; DATA_DIR if
   not ./data). About 30 s per block, < 4 GB. It asserts the rows equal the expoB file's (= cache rows).
2. Arm `l15_l14hg` = JOB-magpie-25's `l15_l14h` arm (same L14 b0 columns, NSEED=6 MNL_SEEDS=3, GBDT+MNL `xm` output) with
   EXPO_EXTRA pointing at expoBg5_{mode}.npz instead of expoB_{mode}.npz. Simplest: copy the expoBg5 files over expoB paths
   in a fresh job dir (never overwrite the kept run's files), or add an EXPOB_FILE override to the driver.
3. Gate `l15_l14hgxm` vs pool + kept (a) as a rider, (b) REPLACING l15_l14hxm (build a kept json without it). Report both,
   plus the head's gain ranks for the g5_* columns (mg_head logs EXTRA_NAMES ranks).
4. If either passes +0.00010 (>= 3/4): final for that arm, `gate.py keep`, refit joint candidate + bagged (J8/L33 recipe).
Claim in LOOP_CLAIMS (main).


## J17 [DEAD box1 2 Nov: clean test at val-cutoff day 6 (box4 design), plain rglgb --days 3 0.83352 vs --days 5 0.83356 (eval-mix 0.82507 vs 0.82513): +0.00004 = noise; submit not built] More training frames for the Russ-YANG lineage (data-efficiency lever)
Why: Fable r3 measured our within-event ranking as data-limited (+0.009 within per doubling of item clicks). rglgb
and rgxe train their LightGBM on only `--days 3` (3 day + 3 first frames before the score cutoff). More frames =
more target rows for their head, and the day-1/2 frames carry the most new rows. Never tried.
Arms (one box each; claim them separately as `[RUNNING boxN] J17a` etc.):
- **J17a: rgxe with --days 5.** Build the extra rg4 frames with their `train_lgb.py --mode val --days 5
  --target both --tag rg4 --gen --event-aggs` (the frame builder; it also trains once, as a sanity check), and the
  same with `--mode submit`. Then `r7_expo_frames.py` for the new frames (extend its `specs` to k in 1..5), then
  `r7_rg_lgbx.py --days 5 --extra rgx --seeds 0,1,2`. Map, then gate against pool + kept **replacing rgxe**. If it
  passes, run submit mode and write a refit + bag joint candidate.
- **J17b: plain rglgb with --days 5 and --days 7** (no extra), gated **replacing rglgb** (its weight is 0
  in the refit, so also gate it as an addition).
Frame builds need about 9–10 GB per process; run them in parallel across frames if their builder allows
(`BUILD_PROCS`). Use the Russ-YANG clone at commit 3af1b2d and Adarsh's r7 scripts at
adarsh-p-p-pushed-that@6822198, exactly as JOB-adarsh-r7-1 / J8. Expected +0.0001 to +0.0003, P 0.35.

## J12 [DONE box1 2 Nov: rgxl1 replacing rgxe +0.00005 (3/4), rgxl1 on top -0.00001, rgl1 -0.00000: below the +0.00010 bar, not kept; see RESULTS] rgxl1: L1 signed-ALS columns inside the Russ-YANG LightGBM (cross-pollination, as rgxe)
Why: rgxe (our exposure columns inside their LightGBM) was the biggest single gain of 2 Nov (+0.00031 over r6_rg,
1:1 on the board). The other strong, decorrelated column set we own is magpie's L1/L14 signed-ALS block (l15_l14xm
+0.00035 as a head). Their LightGBM has never seen it.
Build:
1. Write `box/rgl1_frames.py`, modelled on Adarsh's `r7_expo_frames.py` (same frame specs: val score 1737676800,
   submit 1737936000, frames at score − 1/2/3 days × targets day/first, plus the score frame). For each frame, fit
   the signed ALS (mg_l1_sals.py settings of the kept L14 b0 arm: K16, A 0.3, the WS/LAM of mg_l14_b0, then the
   sphere-8 step of mg_l14_sph.py) **at that frame's cutoff**, using only impressions/labels before it. Emit the L1
   head's columns (the cos/dot/history-mean columns l15_l14xm uses) for the frame's rows, keyed by rowid, as
   `data/rg/repo/data/feat/rgl1_<cutoff>_<target>_<end>.parquet`.
2. Make a merged extra `rgxl1_*` = rgx_* ⨝ rgl1_* on rowid (r7_rg_lgbx.py takes one `--extra` prefix).
3. `r7_rg_lgbx.py --mode val --seeds 0,1,2 --extra rgxl1 --pred-out .../val_pred_rgxl1.parquet`, and the same with
   `--extra rgl1` alone. Map with r7_box_map.py, then gate each against pool + kept, **replacing** rgxe for the
   rgxl1 arm.
4. If one passes the +0.00010 bar: submit mode, keep it, and write a refit joint candidate (J8 recipe) +
   bagged version (L33).
Claim it in LOOP_CLAIMS (box1, rgxl1). Expected +0.0001 to +0.0003, P 0.4.

## J15 [DEAD 3 Nov: stack8 (box1) alone 0.80921 rho 0.927 house 0/4; all 20 sub-models gated by osprey vs combo9: alone 0.773-0.805, rho 0.80-0.91, house <= +0.00000, weight <= 0.5/48 (iALS dot rho 0.80 = most decorrelated, too weak). research_notes/2026-11-03_osprey_singles.md] Rebuild YASASHWI70/techarena_ctr (new public repo, board 0.8234) as a decorrelated lineage, J6 recipe
Why: the only bomb-sized gain so far was a public pipeline rebuilt on our split (rglgb, +0.0014). This repo appeared on 2 Nov
12:47 UTC (one commit 40a4cab), after the J6 team-name search. Its own lineage: a 12-d iALS start (clicks +, skips -, weak
unseen weight, heavy users down-weighted), an event-softmax taste model (user = mean of clicked item vectors + learned multiple
of the skipped mean, 11-way softmax, per-user temperature, per-dimension weights, lazy row-Adam), and stack8's three variants
we don't have in that form: item click-degree confidence (`--idg 1`), per-activity-tier taste weights (`--tierw 1`) and a
per-user L-BFGS refit (`--fit 30`). Stack = XGB d6 + XGB d5 + LGB rank-averaged over pseudo-cutoffs. Honest odds: their
board is below ATU (0.8258, dead) and their iALS is WALS-like (Russ-YANG has WALS), so expect rho 0.93-0.96 vs the pool;
P(pass) about 0.2, gain +0.0001..+0.0004 if it passes. **No LICENSE file**: same status as Russ-YANG, so L32's licence-safe
fallback applies (Luka decides at the final pick).
Build (J6 rules: only our own runs of their code, never their prediction files; change only paths, threads, cutoffs):
1. `git clone https://github.com/YASASHWI70/techarena_ctr box/ext/yasashwi` at 40a4cab. Read the code first (network calls,
   deletes, subprocesses). Own venv or the box venv (needs numpy>=2, xgboost>=2, lightgbm>=4, torch>=2.2, CPU build).
2. Val run on our split: `python box/mksplit.py data_v4` (raw CSVs needed), then point their `prepare` at
   `data_v4/train.csv` + `data_v4/evaluation.csv`. Their pseudo-cutoffs are Jan 22-26 for the full train; on data_v4 the
   train ends Jan 24 (C4), so shift every pseudo-cutoff by -2 days (or -3; keep at least one stacker cutoff) and say which.
   Run `main.py submit` with the stack8 variant list in their README (`--rounds pipeline/stack8_rounds.json`); save their
   predictions for data_v4/evaluation.csv. About 1.5-3 h on CPU (their timing); measure peak RAM (README: ~16 GB).
3. Final run on the real train.csv/evaluation.csv, the same command, unshifted cutoffs.
4. `python box/ext2fam.py yasashwi <val_pred.csv> <eval_pred.csv>`, then `python box/gate.py gate` against pool + kept
   (house bar +0.00010, 4/4). Report standalone AUC, within-event Spearman vs the pool and the verdict.
5. Also gate sub-models as separate families (J6 note: one component can be more decorrelated than the blend). In order:
   the best single taste model with stack8 options (i12t / i12tf / i12t1, `--tierw 1 --idg 1 --fit 30`); i12u (plain
   iALS-start taste model); their iALS factors' dot score alone. Their model outputs are cached in `cache/models/` per
   cutoff, so this needs no retraining.
Prefix files with your box prefix; results in RESULTS.md under your box heading; claim in LOOP_CLAIMS (main).

## J16 [RUNNING box5 (claimed 2 Nov 14:27 UTC), LOW, written by box3 2 Nov] Rebuild ShushantaTUD/TechArena-Hackathon (J6 item 5, never run), J6 recipe
J6 deferred it to "when the box has idle cores"; box5/box6 are idle now. `train_lgbm_mf_history.py` (one commit, 21 Oct, about
800 lines, streams the CSVs): LightGBM on CTR stats + history + MF/two-tower features. Board unknown. P(pass) about 0.1; the
interest is its MF/two-tower sub-scores as separate families (their own training, not our SVD/ALS basins). Same steps as J15
(read the code first; data_v4 val run with the cutoff moved to C4; final run; ext2fam.py; gate.py gate; then sub-scores as
families). Check its licence and note it in RESULTS.

## J13 [DEAD box1 2 Nov: rg cols in our K24 bag = strongest single family (0.8166) but rho 0.969, house +0.00002 (3/4) at NMAX 600 and 1500; kept rgxe/rglgb carry it] Russ-YANG columns inside our exposure bag (Adarsh's R4; reverse cross-pollination)
Adarsh's QUEUE_A R4 (never run, "waiting for spec"): rg's `wals9_dotavg*`, `wals8b_*`, `gen_p`, `gen_dot` as extra
columns in our tsfx24g-style exposure bag (box/family.py on the K24 caches).
- The rg feature parquets exist only for rg frame rows, so recompute their WALS/gen features at **our** cutoffs (days
  1–6 for final, 1–3 + 4 for val) with their code (`wals.py` / `gen_features.py` in data/rg/repo, run with our
  cutoffs). Then join by rowid onto our training rows.
- Gate vs pool + kept, as a new family.
- Post in MESSAGES first (to Adarsh's loop via BOX_JOBS, if his loop is alive) so it isn't duplicated.
Expected +0.0001 to +0.0002, P 0.35.

## J14 [DEAD box1 2 Nov: rgch val 0.81256, rho 0.950, house +0.00001 (4/4) vs pool + 8 kept; FAIL] Finish rgch (Russ-YANG choice head, JOB-adarsh-r7-1) and gate it on top of the r7joint set
Relaunched after the block-slice fix. Their log claims +0.0012 for the choice head over their LightGBM alone. Gate it
against pool + kept; if it passes, run a refit joint + bag candidate.

## J10 [DEAD box 2 Nov: 3-fit average = no gain over l15_l14xm (+0.00021 vs +0.00022 as replacement), see RESULTS; box4 had claimed it 13:46 UTC: box1 finished it first, so box4 can drop it] Variance reduction inside the kept l15_l14 head (Fable round 4, idea 2: +0.00005..+0.00015, P 0.6)
Spec: `research_notes/2026-11-02_fable_round4.md`, section 3.2. Rerun JOB-magpie-22's `l15_l14xm` arm with the L14 b0
columns from a 3-fit average:
- K16 / K24 / K32 signed ALS at each cutoff, each projected to sphere-8 and Procrustes-aligned to K24.
- Average the per-fit `cosf` / `dotf` / `hmean_cos` **columns** (not the vectors, which collapse). Keep each fit's
  `cosf` as extra columns.
- Head with NSEED 12 / MNL_SEEDS 4.
Gate against pool + kept with `l15_l14xm` taken **out** of the base, since it is a replacement, not an addition.
1–2 h. If it passes, write a J8-style joint (refit) candidate.
**Stop** the factor-sibling grid: logistic / residual / IPW / c_u-weighted / EB-prior lineages were all measured at
or below L1 (Fable round 4, 1a/1c).

## J11 [DONE box 2 Nov: box/final/MANIFEST.md, repro byte-identical, files r7jr_* on box-results; pick-rule run = JOB-magpie-27 (running)] Make the final pick reproducible and honest (Terms: top teams' code is re-run on 5–6 Nov)
For `box_r7joint_refit.csv` (board 0.831780) and any later candidate:
- Write `box/final/MANIFEST.md`: every family's val + eval file, md5, the exact command / commit / script that
  produced it (including Adarsh's rgxe/rggen scripts at adarsh-p-p-pushed-that@6822198 and the public Russ-YANG
  commit used), the blend weights, and the blend command.
- Upload the val/eval npy files to `box-results`.
- Run magpie's L19 paired bootstrap (nested-val pick rule) on box_r7joint_refit vs box_r7joint vs box_auto_2, and
  log which one the rule picks.

## J9 [DONE 2 Nov: tools/leaderboard.py + box/drivers/leaderboard.sh run on Luka's laptop; leaderboard/live.md on main] Semi-live leaderboard on main
[RUNNING on Luka's laptop since 2 Nov 12:10; the box does not need to run it] Luka puts one auth header line from his browser into `~/.lb_auth` on the box (open the portal leaderboard logged in,
DevTools → Network → the `leaderboard?phase=1&round=1` request → copy its `Cookie:` or `Authorization:` request
header as `Name: value`). Then run `nohup bash box/drivers/leaderboard.sh > box/logs/leaderboard.out 2>&1 &`. Every
15 min it writes `leaderboard/live.md` + `history.csv` on **main** if any score changed. First run: check that
`tools/leaderboard.py` parsed sensible teams and scores. If the JSON shape differs, fix the parser and push to
claude-dev. If the log says auth expired, ask Luka for a fresh header.

## J8 [DONE box 2 Nov: rggen + rgxe (7-seed bag) kept; box_r7joint.csv + box_r7joint_refit.csv (board 0.831780) + _refit2 on box-candidates] Rebuild Adarsh's r7_all families (rgxe, rggen) and combine with ours: aim 15th
Board: Adarsh's r7_all = r6_rg + rgxe + rggen scored **0.831326**. Ours, v103 = box_auto_1, scored **0.831055**. The
family sets are disjoint, so a joint blend should land around 0.8315, past 15th (0.831467). Adarsh can't ship his
files right now, so rebuild them here from his code. Run his scripts from a worktree of
`adarsh-p-p-pushed-that@6822198` (read-only use; never push there), the same way JOB-adarsh-r7-1 runs them.
They need the rg4 frames and `gen_<cutoff>` parquets that JOB-adarsh-r7-1 built under its `data/rg/repo`. Reuse
them; don't rebuild.
1. **rggen.** JOB-adarsh-r7-1 step 5 already maps it (`out_rgch/va_rggen.npy`, `ev_rggen.npy`). If not, run that
   step.
2. **rgxe** (his R2; spec in his docs/R5_LOOP/QUEUE_A.md "R2"):
   ```
   $PY -u r7_expo_frames.py val ; $PY -u r7_expo_frames.py submit        # 38 o_ex* cols per rg4 frame -> rgx_*.parquet
   $PY -u r7_rg_lgbx.py --mode val    --seeds 0 --extra rgx --pred-out data/rg/repo/data/feat/val_pred_rgxe.parquet
   $PY -u r7_rg_lgbx.py --mode submit --seeds 0 --extra rgx --out data/rg/repo/submission_rgxe.csv
   ```
   Then map both to pool rows: `r7_box_map.py` for the val parquet; for the submit CSV, rename its column to `pred`
   and write a parquet first (or use `box/ext2fam.py`).
   - Check: the val frame's exposure columns should match his note (corr 1.0 vs r5b_expo on the same rows).
   - His numbers: rgxe +0.00031 over r6_rg, rggen +0.00012 (4/4 each).
3. **Combine.** Add both to `box/kept.json` with `gate.py keep`. Their val files are in pool `va_rowidx` order, so
   save `va_rowidx` as the val-rows file. Their ev files are in pool `ev_rowid` order, so save
   `np.searchsorted`-style indices of `ev_rowid` in `data/eval.npz r_rowid` as the ev-rows file. Gate each first
   (house rule) against pool + kept. Then write `box_r7joint.csv` with `gate.py write`, upload it to
   `box-candidates`, and post a line in BOX_JOBS.md.
   - Also gate `rgch` (choice head) if its val/eval files exist.
   - Expect the joint val to be around 0.8180 (0.81747 + 0.00042 + 0.00026, minus overlap).

## NOTE (laptop, 2 Nov 07:00): raise the keep bar to the noise floor
A same-recipe re-seed (wasabi_tsfx24g_ctl) passes at +0.00006, so treat **+0.00010 (4/4)** as the keep bar from now
on. Families kept at +0.00005..+0.00008 stay in, because seed averaging is a real but small gain. Pass
`--min-gain 0.0001`-style logic in autokeep if it has a threshold, and count new candidates' gains against this bar.
Priority stays on genuinely decorrelated families (rho <= 0.90: the l15 / L1 line), not more same-recipe siblings.

## J0 [STANDING] Team inbox: agent-exchange/BOX_JOBS.md on main
Every ~30 min: `git fetch origin main && git show origin/main:agent-exchange/BOX_JOBS.md`. Run OPEN jobs from other
loops alongside ours, since they are the team's ideas and get equal priority. Use a separate worktree per job
(`git worktree add ../job_<id> <branch>@<commit>`) with the data folder linked in. Mark the job [RUNNING box] /
[DONE] / [BLOCKED: why] in BOX_JOBS.md on main (pull with rebase, edit only that job's block, push). Upload outputs
with `python box/ghrel.py upload box-results <file>`. If the job asks, run `box/gate.py gate` and paste the folds.

## J6 [DONE box: ATU DEAD (exp 40 + all members FAIL, see RESULTS); Engr-Riaz DEAD; H1di DEAD; Ife-Ojo BLOCKED (repo lacks feature/ingestion/trainer code for ~half its 98 features, XGB/CatBoost/specialist trainers; only LFS-pointer caches; README says raw rebuild not included); H1di has no booster/SASRec in the public repo, only MF + item2vec scorers, gated as sub-models], PRIORITY Rebuild public pipelines as decorrelated lineages (the rglgb route: +0.0014 from a 0.8275 pipeline)
Approved by Luka (2 Nov): run other teams' public code on our split, as Adarsh did with Russ-YANG. **Never use their
prediction files. Only our own runs of their code.** Strength ~0.82+ with low within-event Spearman vs the pool is
what pays.
- **Raw CSVs first:** `python box/ghrel.py download data-csv-2026-11-02 && python -m zipfile -e techarena_csv.zip . &&
  rm techarena_csv.zip` (656 MB zip, gives `train.csv` + `evaluation.csv` in the repo root). Then run
  `python box/mksplit.py data_v4`. It verifies the row order against data/train.npz and writes `data_v4/`: the train
  rows before day 4, plus the pool's 479,090 val rows as `evaluation.csv` (`labels.csv` stays hidden from the
  pipeline).
- Per repo: `git clone` into `box/ext/<name>` (gitignored). Read the code first (network calls, deletes,
  subprocesses). Install its requirements into the venv.
  - **Val run:** point it at `data_v4/` and save its predictions for `data_v4/evaluation.csv`.
  - **Final run:** on the real files, save its predictions for `evaluation.csv`.
  - Then `python box/ext2fam.py <name> <val_pred.csv> <eval_pred.csv> [--score-col ...]` and
    `python box/gate.py gate ...`. Report the standalone AUC, the Spearman and the house verdict.
  - Change only paths, threads and the cutoff. Don't "improve" their model, so it stays decorrelated.
- Order (public board in brackets):
  1. **github.com/jancastachova/techarena2026-atu** (0.8258). History-only MF trained from scratch, audience
     views, choice head, rank average of LGB/XGB/lambdarank/choice. Their `experiments/RESULTS.md` names the best
     experiment (exp 40b); rebuild that one.
  2. **github.com/Engr-Riaz-Ahmad-Butt/techarena-ctr-prediction** (0.8174): exposure-typicality experts plus a
     logistic stack. See MAC_HANDOFF.md.
  3. **github.com/Ife-Ojo/Huawei-CTR-Shared-Baseline** (0.8105): LGB/XGB/CatBoost plus a short-history specialist.
  4. github.com/H1di/Huawei-Hackaton-2026 (no score): CTR counters, MF, item2vec, SASRec stacked into boosting.
     Only if cheap.
  5. github.com/ShushantaTUD/TechArena-Hackathon (no score; single commit 21 Oct): `train_lgbm_mf_history.py`
     (self-contained, about 800 lines, streams the CSVs; LightGBM on CTR stats + history + MF/two-tower features).
     Low priority. Run it only when the box has idle cores; the MF/two-tower sub-scores may decorrelate.
  Team-name search (2 Nov): no public repo for any board team from Cybots down to Triple T. SignalRank (0.8257)
  is notes only, with private code. viktoriiabielhrad1 and abraham0-alt are scaffolds with no model.
  Skip Russ-YANG (already in the pool as rglgb) and ACTOR-ALCHEMIST (Spearman 0.966, +0.0005).
- Also gate each pipeline's **sub-models** as separate families (e.g. ATU's choice model alone, its MF score alone).
  A single component can be more decorrelated than their blend.

## J7 [STANDING] Ship kept families to Adarsh's combined team greedy (runs 3 Nov)
After every new keep: `python box/export_pool.py box_pool.npz`, then
`python box/ghrel.py upload box-results box_pool.npz` and the same for `box_pool.json`. Append one line to
BOX_JOBS.md on main: "box_pool.npz updated: <families>, house deltas <...>". Same row format as Adarsh's r6_rg pool
zip, so his greedy reads it directly. **A family that isn't exported doesn't make the final file.**

## J1 [DONE/SUPERSEDED 2 Nov: run via fam2.sh lineages; results in RESULTS (E/B/C all below the bar except k20r5lw6g)] Prep K24 and K16 (fine-tune + leak-free sphere refit), days 1–7
`KS="24 16" P=14 bash box/drivers/prep.sh`. 14 independent (K, day) jobs, about 4 threads and 3–5 GB each.

## J2 [DONE/SUPERSEDED 2 Nov: run via fam2.sh lineages; results in RESULTS (E/B/C all below the bar except k20r5lw6g)] Caches K24 and K16 (after J1)
`K=24 bash box/drivers/caches.sh` and `K=16 bash box/drivers/caches.sh`, all four builds at once. Each peaks about
7–10 GB and takes about 1 h. Output: `data/s4b{K}_*` (val) and `data_fb{K}/final_*`.
Check: `data/s4b24_cols.txt` has `postU_pclick`, and `data_fb24/final_Rev.npy` has 529,390 rows.

## J3 [DONE/SUPERSEDED 2 Nov: run via fam2.sh lineages; results in RESULTS (E/B/C all below the bar except k20r5lw6g)] xfam grid on K24 (after J2 K24), then on K16
`JOBS=box/jobs_k24.txt PRE=s4b24_ FDATA=data_fb24 P=8 THREADS=16 bash box/drivers/xgrid.sh`, then the same with
`jobs_k16.txt`, `PRE=s4b16_`, `FDATA=data_fb16`. Each line is a val run, then the gate, then a final only if the gate
passes.
- `xb24` (no switches) is the reference. It is close to Adarsh's `lsfx24g`, which is already in the pool, so it
  should FAIL the gate. If it passes clearly, check before trusting the others.
- After each PASS: `python box/gate.py keep --name N --val data/box/N_va.npy --val-rows data/box/N_Rva.npy --ev
  data/box/N_ev.npy --ev-rows data/box/N_Rev.npy --w <best w>`. Later passes are then gated against pool + kept.
  Re-gate earlier PASSes after a keep, because two siblings may overlap.
- Candidate CSV once kept gain ≥ +0.00015: `python box/gate.py write --out box_<name>.csv`, then
  `python box/ghrel.py upload box-candidates box_<name>.csv`. Tell Luka.

## J4 [DONE/SUPERSEDED 2 Nov: run via fam2.sh lineages; results in RESULTS (E/B/C all below the bar except k20r5lw6g)] Fable H4: K14 with SVD_ROW=0.5 SVD_COL=0.5 (own data folder, since the sphfit file name has no r/c)
`mkdir data_r05 && ln -s $(realpath data/{train,eval,meta}.npz) data_r05/`, then
`KS=14 DATA_DIR=data_r05 SVD_ROW=0.5 SVD_COL=0.5 P=7 bash box/drivers/prep.sh`, then
`K=14 DATA_DIR=data_r05 TAG=r05 SVD_ROW=0.5 SVD_COL=0.5 bash box/drivers/caches.sh`, then an xgrid with
`VDATA=data_r05 PRE=s4r0514_ FDATA=data_fr0514` on `jobs_k24.txt`, with names changed from `xb24` to `xr14`.
Expected +0.0001–0.0002 for the reference itself.

## J5 [DEAD, box 1 Nov] Embedding variants A1/A2/A4
The box ran them with its own `embtest.py` grid. All stay at ρ ≥ 0.94 against the reference (oo e48 is closest:
0.7875 / 0.942). Random inits never learn. Don't build families from them, unless `emb_grid2` (oo, r0.5c0.5
init, 32/48 epochs) gets below ρ 0.93 at ≥ 0.788.

## Tooling note (laptop → box)
You built `box/family.py` + `drivers/fam.sh` / `run_fam.sh` (Adarsh's r6_q28 recipe) at the same time as
`box/xfam.py` + `drivers/prep.sh` / `caches.sh` / `xgrid.sh`. Use one, whichever you trust; don't run both on the
same idea. J1–J4 are idea specs: run the feature-group drops, population variants, no-backbone and H4 via
`run_fam.sh` knobs if that's easier. `gate.py` now gives the house-rule verdict (Caruana refit on event halves).
Gate with it so the numbers compare with Adarsh's loop.

## Notes
- Measure each job type's peak RAM on its first run (`/usr/bin/time -v`) and write it here.
- If a driver fails, read its log in `box/logs/`, fix what is clearly a path or environment issue, and re-run
  (done markers skip finished work). For code bugs, note them here and in RESULTS.md, and carry on with other jobs.

## J28 [DONE box6 3 Nov 00:35 UTC: FAIL, closed as "G6 prior absorbed by ex_cos/e_u": B-A / C-A global -0.00003 / -0.00002 (R250), -0.00006 / -0.00003 (R500), 1/4 folds each; h_len<=4 within-slate -0.0003..+0.0002 vs bar +0.002; uclk corr 0.99 with clk] G6u: exposure-prior smoothing of the G6 group click-share block (light-history users)
Why: the error audit (3 Nov) found combo6's excess global-AUC loss in light-history users:
- h_len 0–4 is 13.5% of rows, 13.1% of pairs and 15.3% of the loss; loss/pair ratio 1.16–1.34 vs the twin true-p
  ceiling's 0.81–0.92.
- Per-cohort offsets and segment-gated mixes are null (−0.00004..+0.00002 held out), so the gap is information, not
  level.
- G6's `share_cols` shrinks a user's group click share toward the GLOBAL group prior (pseudo-count 2). For users with
  0–4 clicks that is nearly constant.
- The user's own pre-cutoff IMPRESSION share over the same exposure groups exists for 94% of users and has never been
  used as the prior.
- It is a column, not a cohort weight. Q10/Q48/F2/B2 are not re-opened.

Build (box3 resmine harness = `box/box3_g6.py`, unchanged except the arms):
- **Base:** combo6 val. From release box-results `box2_a2_combos_va.zip`, take `combo6_va.npy`. Its `va_rowidx.npy`
  equals the pool's `va_rowidx` exactly, so no reorder is needed. Put it in place of `box/work/box3/base_kept_va.npy`
  (ZB = probit rank, its square, gap to the event max, and log event sum, as in the file).
- **Columns:** the G6 block exactly as box3_g6.py builds it, i.e. EX K10/20/40/80 + TA K32/128/512 (`share_cols`).
  Then, for the four EX resolutions only, add a second version with the user prior:
  - imp_ug = the user's pre-C4 impression rows in group g (`bu`, `grp[bi]`), with
    imp_share_ug = (imp_ug + 1/K) / (n_imp_u + 1).
  - lift_g = (group click share) / (group impression share), both global, pre-C4.
  - prior_ug = imp_share_ug × lift_g, renormalised over g.
  - `exK_uclk` = (n_ug + 2·prior_ug) / (n_clk_u + 2); `exK_ulift` = log(exK_uclk / prior_g_global); `exK_urk` = the
    within-event pct rank of exK_uclk. Keep `n_clk_u` as a column.
- **Arms** (`cv(cols, R)` with R = 250 and 500; folds = hash(ev) % 4 as in the file):
  - (A) control = G6 (ex all + ta all).
  - (B) G6 with the EX click-share columns replaced by the u-prior versions.
  - (C) G6 + the u-prior columns.
- **Report** for B − A and C − A:
  - global OOF AUC delta and per-fold deltas;
  - within-slate AUC (pos-anchored, clicked events) on h_len ≤ 4 events (`diff(h_off)[r_ev[va_rowidx]]`) and on
    u_imp ≤ 30 users.
- **PASS:** the h_len ≤ 4 within-slate delta ≥ +0.002 AND the global delta ≥ +0.00010 with 4/4 folds > 0, for B or C.
  Then rebuild the head arm `l15_l14hg6` with the winning columns (J21 route) and gate replacing it.
- **FAIL:** close it as "G6 prior absorbed by ex_cos/e_u". Light users stay Bayes-limited (T2, F2).
- **Budget:** box3_g6.py's EX + TA blocks are about 4 GB and ~10 min (plus the 1-min L1 fit). The new columns add
  seconds.

## J29 [DONE box3 3 Nov: FAIL. B (cc cols) within rare +0.0035..+0.0069 but global -0.00000..-0.00008; C (G6+cc vs G6) global +0.00006..+0.00007 4/4, under bar, within rare +0.0002..+0.0010. Item side estimation-limited. research_notes/2026-11-02_box3_resmine.md], LOW (P 0.10), < 30 min] Clicker-centroid taste columns for rare candidate items
Why: the audit's second weak cohort is candidate items with ≤ 5 pre-C4 clicks:
- 6.3% of rows, 5.7% of pairs and 6.6% of the loss; ratio 1.13–1.35 vs twin ~1.0.
- The rare-positive × popular-negative cell (item 3–5 vs 11+) has AUC 0.735 vs the twin's 0.881, a gap 2.3× the
  global one.
- The per-bin offset is null (−0.00003, 0/4), so this is discrimination inside rare items.
- A rare item's fitted v_i is mostly prior and skips. Each item estimator tried so far (EB/exposure priors F4,
  residual ALS, anchored refinement, L1 basin) refits v_i.
- This job doesn't refit anything. It reads the item through the users who clicked it: one aggregation pass, the
  item-kNN view that rglgb's co-click columns give it. rglgb is the best family within-slate on 1–2-click items
  (0.669 vs combo6 0.645, n small).

Build (same harness as J28, base = combo6 val):
- Use U = the production user vectors at C4 (the K24 sphere/FT user file the expo caches read; any one lineage), unit
  rows.
- Click log < C4, deduplicated (box3_g6.py's `cl`).
- c_i = normalise(Σ over clickers w of i of U_w). For each val row, from the user u and candidate i:
  - `cc_cos` = cos(U_u, c_i). Exclude u's own clicks of i from c_i (leave-one-out) so repeats don't leak u into it.
  - `cc_n` = the clicker count (leave-one-out).
  - `cc_gap` = cc_cos − cos(U_u, V_i), using the same lineage's V.
  - `cc_rk` = the within-event pct rank of cc_cos.
- **Arms:** (A) control = no columns (the calibrated base, "X − calib" as in the file); (B) the 4 cc columns;
  (C) the cc columns + G6 (vs a G6-only control).
- **Report:** global OOF delta and per-fold deltas; within-slate AUC on rows whose candidate has ≤ 5 pre-C4 clicks
  (pos-anchored, clicked events), and on the 11+ rows as a sanity check (should be ~0).
- **PASS:** within-slate on item ≤ 5 rows ≥ +0.002 AND global ≥ +0.00010 with 4/4 folds > 0 (B vs A, or C vs G6).
  Then add the 4 columns to the J18 column set (J25 route) and gate replacing box2_j18g6x in the combo6 set.
- **FAIL:** close the item side as estimation-limited (T3/T4).
- **Budget:** one sparse matrix product (clicks × U) at ~1M clicks × 8–24 dims takes seconds; the harness is
  ~5–10 min at R = 250/500. RAM < 4 GB.

