# Box results

CANDIDATE box_best_2nov.csv (2 Nov 09:30 CST, BEST CURRENT BUILD; **board 0.831782**, Luka): pool + all 8 kept (mg_l1b, k20r5lw6g, mg_l14_b0, l15_l1xm, l15_l14xm, l15_l14hxm, rggen, rgxe 7-seed), L31 bag48_probit_all (16 val halves). Honest nested val 0.81827 vs 0.81821 for the r7joint refit set behind the board file (0.831780): ~+0.00006; +0.00025 vs fixed (40/40); rank corr vs box_r7joint_refit.csv 0.99985. Report box/l31all_blendbake.md.
CANDIDATE box_r7joint_bag.csv (JOB-magpie-27 / L31+L33, 2 Nov 07:24; FINAL-PICK RECOMMENDATION per L33): pool + r7joint families (rgxe = 7-seed bag), bagged probit Caruana-48 (16 val event halves). vs single refit R: +0.00003 nested; paired vs box_r7joint_refit.csv d +0.00002 (SE_public 0.00003). L33 audit: R optimism +0.00014 > limit +0.00012 -> FAIL -> ship the bagged file (more robust on the 70% private board); e_ts cross-fit PASS; refit vs fixed P(private<0) 0.001.
CANDIDATE box_r7joint_refit2.csv (2 Nov 05:48): as box_r7joint_refit but rgxe = 3-seed bag (seeds 0,1,2; val 0.81374 vs 0.81349); refit held-out +0.00024 over the fixed blend (4/4: +3.3e-4 +2.5e-4 +2.8e-4 +9e-5), in-sample 0.81832; rank corr vs r6_rg 0.9974. Board: box_r7joint_refit.csv scored **0.831780** (Luka, 2 Nov; r6_rg 0.830878, box_auto_1 0.831055): refit weighting carries; lead with refit candidates.
CANDIDATE box_r7joint_refit.csv (J8, 2 Nov 05:10): r6_rg pool + kept [mg_l1b, k20r5lw6g, mg_l14_b0, l15_l1xm, l15_l14xm, rggen, rgxe], Caruana-48 weights refit on full val (rgxe 8, l15_l14xm 10, rglgb 0, ...); held-out refit vs fixed-weight blend +0.00021 (4/4: +2.9e-4 +2.3e-4 +2.6e-4 +6e-5); in-sample val 0.81830; rank corr vs r6_rg 0.9971.
CANDIDATE box_r7joint.csv (J8, 2 Nov 05:00): same families, gate.py fixed weights (rggen w2, rgxe w4): val 0.81798 = +0.00051 over r6_rg, folds [0.81441 0.81975 0.82095 0.81681] = [+0.00039 +0.00059 +0.00065 +0.00037] (4/4); rank corr 0.9980.
CANDIDATE box_mg_l14_b0.csv (1 Nov 23:05): pool + mg_l1b w2 + k20r5lw6g w8 + mg_l14_b0 w4, val 0.81765 = +0.00018 over r6_rg (0.81747), folds [0.81420 0.81931 0.82052 0.81660] vs [0.81402 0.81916 0.82030 0.81644] = [+0.00018 +0.00015 +0.00022 +0.00016] (4/4); rank corr vs r6_rg 0.9995. Exported in box_pool.npz (J7).

CANDIDATE box_auto_1.csv (autokeep 11-02 00:09): pool ['tsfx24g', 'mnlx_lsf_k24_seed0', 'mnlx_tsf_k16_seed0', 'mnlx_tsf_k20_seed0', 'mnlx_warm_k12_seed0', 'tsfxw14g', 'tsfx20g', 'tsfx16g', 'lsfx24g', 'rglgb'] + kept ['mg_l1b:2.0', 'k20r5lw6g:8.0', 'mg_l14_b0:4.0', 'l15_l1xm:4.0']: val 0.81773 folds [0.81419 0.81946 0.82061 0.81669]

CANDIDATE box_auto_2.csv (autokeep 11-02 03:00): pool ['tsfx24g', 'mnlx_lsf_k24_seed0', 'mnlx_tsf_k16_seed0', 'mnlx_tsf_k20_seed0', 'mnlx_warm_k12_seed0', 'tsfxw14g', 'tsfx20g', 'tsfx16g', 'lsfx24g', 'rglgb'] + kept ['mg_l1b:2.0', 'k20r5lw6g:8.0', 'mg_l14_b0:4.0', 'l15_l1xm:4.0', 'l15_l14xm:8.0']: val 0.81795 folds [0.8144  0.81969 0.82091 0.81683]

CANDIDATE box_auto_3.csv (autokeep 11-02 06:51): pool ['tsfx24g', 'mnlx_lsf_k24_seed0', 'mnlx_tsf_k16_seed0', 'mnlx_tsf_k20_seed0', 'mnlx_warm_k12_seed0', 'tsfxw14g', 'tsfx20g', 'tsfx16g', 'lsfx24g', 'rglgb'] + kept ['mg_l1b:2.0', 'k20r5lw6g:8.0', 'mg_l14_b0:4.0', 'l15_l1xm:4.0', 'l15_l14xm:8.0', 'rggen:2.0', 'rgxe:4.0', 'l15_l14hxm:4.0']: val 0.81802 folds [0.81444 0.8198  0.82103 0.81683]

Newest candidate CSV lines go at the top: `CANDIDATE <file>: <families kept>, held-out <delta> (<k>/4), val <auc>`.
Below them, one section per idea: claim time, what ran (driver, log), standalone AUC, within-event Spearman,
the gate verdict, and KEPT/DEAD.

Baseline: r6_rg pool (board 0.830878), full-val 0.81747. Folds [0.81402, 0.81916, 0.82030, 0.81644].
Already dead before the box: `stack_rg.py` (−0.00074), `rgblend.py cv` reweighting (−0.00005), our pre-exposure
sf/lw/old families (all negative), ATU audience views (`audience_exp.py`, −0.00003).

## Box infrastructure (1 Nov)
- `box/drivers/fam.sh NAME K "ENV"`: sf-recipe lineage in its own `box/work/NAME` (ft + sphfit days 1-7 in parallel,
  VAL_DAY=4 cache `v_*`, final cache). `box/drivers/run_fam.sh LINEAGE FAMILY "KNOBS"`: `box/family.py` (Adarsh's
  r6_q28 recipe: Q11 + Q23 exposure columns, backbone init, n* rounds on a 600 grid, final n* x 1.42), gate, final only
  on PASS. Note: n* is picked on full val (as in r6_q28), so the gate number carries a small selection optimism.
- venv is Python 3.9 (the first, interrupted setup call created it before the 3.11 venv; everything runs on it; not rebuilt mid-run). Peak RAM: embtest ~1.2 GB.

## A1 / A2 / A4: item fine-tune variants (Fable H2 pre-test), K14, day-4 cutoff
Claimed 1 Nov. `box/embtest.py`, `box/drivers/emb.sh`. Clicked day-4 first events (30,157), sphere8 cos score.
Reference (production log-FT K14 e16 lw0.3): within 0.7907 (Fable: 0.7905). Bar: within >= 0.788 and rho <= 0.93.

| variant | within | rho_within vs ref | verdict |
|---|---|---|---|
| A1 `oo` outside option over all events (145k no-click slates added, learned c0 -> +1.85) | 0.7917 | 0.972 | FAIL (rho) |
| A2 `cat` clicked vs 9 catalogue-uniform negatives | 0.7899 | 0.971 | FAIL (rho) |
| A4 `pw` within-slate pairwise logistic | 0.7914 | 0.984 | FAIL (rho) |

All three stay at the SVD init's geometry (rho 0.97-0.98). Follow-up grid running (`box/drivers/emb_grid.sh`):
random init (40 epochs), 48 epochs, r0.5 c0.5 SVD init, random init without click-log examples.

### A1/A2/A4 decorrelation grid (`box/drivers/emb_grid.sh`)
| variant | within | rho | | variant | within | rho |
|---|---|---|---|---|---|---|
| oo e48 | 0.7875 | 0.942 | | oo rot24 (r0.5c0.5 init) | 0.7904 | 0.953 |
| pw e48 | 0.7880 | 0.957 | | pw rot24 | 0.7900 | 0.964 |
| cat e48 | 0.7871 | 0.958 | | cat rot24 | 0.7884 | 0.955 |
| oo/pw/cat random init 40 ep | 0.568-0.587 | 0.14-0.21 | | random init, no click-log | 0.538-0.541 | 0.06 |

Random inits never learn (the SVD init carries the geometry); longer training trades strength for decorrelation along
one line. Closest to the bar: oo e48 (0.7875 / 0.942). Follow-up `emb_grid2.sh`: oo with r0.5c0.5 init at 32/48 ep.

## D: neural 11-way choice net on raw IDs (`box/dnet.py`)
d64, 12 epochs: val AUC 0.540, within-event 0.533 while train loss falls 2.61 -> 1.46: memorises, no transferable
item geometry (same failure as the random-init fine-tunes above). d128 killed. PARKED: would need an SVD/FT init,
which brings it back to rho ~0.97.

## Resource note
At 17:28 the box hit load ~140 (25 sphfit + 3 pipelines + nets + grid). `box/drivers/throttle.sh` now SIGSTOPs the
non-critical lineages (box/work/paused.txt) and resumes one every 2 min while load < 80.

## BOX_JOBS JOB-magpie-1/2 (loop-magpie L1 signed observed-only ALS), worktrees ../jobs/m1 @6bfa7a7, ../jobs/m2 @089c3b0
Driver `box/drivers/job_magpie.sh` (3 at once). mg_l1b (K16) head: standalone 0.79559, within 0.7862, Spearman 0.854 vs
blend / 0.871 vs rglgb, peak RAM 2.7 GB, 15 min. **Gate: PASS house +0.00006 (4/4)**, fixed-weight w=2 +0.00005 (3/4).
Waiting for its final (fin_l1b) to keep it.

## 18:20 fix: pipelines were training their own discarded bags
All 12 lineages' val/final caches had been written for a while; pipeline.py then trains its own early-stopped model +
4-model bag (1200-1500 rounds), ~66 cores of waste under contention. `box/drivers/reaper.sh` now kills a pipeline once
its cache files are complete and writes the lineage markers. `box/family.py` now takes one of BOX_SLOTS=6 box-wide
training slots (flock in box/work/.slots) so ~21 queued families don't all train at once.
- **KEPT mg_l1b w=2** (final ../jobs/m2/data/l1/mg_l1b_ev.npy): pool val 0.81747 -> 0.81752, folds [-3e-5 +8e-5 +4e-5 +9e-5].
- mg_l1k32 (K32): standalone 0.79021, Spearman 0.834; house +0.00004 (4/4) FAIL (bar +0.00005).

## J6 Engr-Riaz (box/drivers/j6_riaz.sh): DEAD
Full 0.8174 stack (V20 trees on an 18 GB cache -> torch DIN chain -> ALS correction -> logistic head) not rebuildable
within "paths/threads/cutoff" (audit-JSON gated stages, hard-coded row counts). Ran the self-contained experts with
their frozen settings (val 25 min, final 38 min, peak 1.9 GB):
| family | alone | Spearman vs pool | house |
|---|---|---|---|
| riaz_e3 (exposure-typicality expert) | 0.5549 | 0.118 | FAIL +0.00000 (0/4) |
| riaz_bag1 (seq bag) | 0.7610 | 0.737 | FAIL +0.00000 (0/4) |
| riaz_c1 (MF choice) | 0.7484 | 0.670 | FAIL -0.00000 (2/4) |
| riaz_c2uv | 0.7424 | 0.749 | FAIL -0.00000 (2/4) |
Decorrelated but far too weak (Caruana weight 0/48). Files data/box/riaz_*_{va,ev}.npy.

## E (Fable H4) first gates
- **k20r5lw6g** (K20, r0.5 c0.5, FT_LOGW 0.6): alone 0.81496, Spearman 0.960, **PASS house +0.00008 (4/4)**, fixed w=8. Final running; autokeep will re-gate + keep.
- k16r5c35g: alone 0.81441, Spearman 0.962, FAIL house -0.00000 (2/4).
- J6 H1di: h1di_mf alone 0.5276, FAIL (0/4).
- autokeep 11-01 20:00: KEPT k20r5lw6g w=8. Re-gate vs pool+kept: GATE k20r5lw6g_re: PASS house +0.00008 (4/4), fixed-weight w=8. kept k20r5lw6g w 8.0: pool val 0.81752 -> 0.81759 folds [1.4e-04 2.0e-05 9.0e-05 3.0e-05]

## Overnight gates 1 Nov 19:00-20:20 (house rule vs pool + kept)
Kept: **k20r5lw6g w=8** (autokeep 20:00): pool val 0.81752 -> **0.81759**, folds [+1.4e-4 +2e-5 +9e-5 +3e-5]. Kept total +0.00012.
E (all alone 0.8141-0.8152, rho 0.956-0.967): k24g +0.00001, k14lw6g +0.00000, k20lw6g +0.00003 (4/4), k14r5c35g, k16r5c35g,
k20r5c35g, k24r5g, k18r5g, k16r5g, k20r5g all +0.00000..+0.00001: FAIL. Only r0.5c0.5 + lw0.6 at K20 passed.
B (K24 ablations): noexpo 0.81272 -0.00000, post +0.00001, rawtaste +0.00000, fttaste +0.00002, rates +0.00001,
noinit +0.00001, hist +0.00001: all FAIL (dropping a block does not decorrelate enough: rho 0.956-0.960).
C: k24c_d48 0.81178 -0.00000, k24c_evw 0.81402 +0.00000: FAIL.
magpie grid (vs pool + mg_l1b): K32 / rand-init / K24 / K48 / K32w0.25 / w0.05: -0.00002..+0.00000 FAIL (siblings
correlate 0.80-0.90 with mg_l1b); lam10 configs broken (alone 0.66).
J6 H1di: item2vec 0.7183 rho 0.628 FAIL; MF 0.5276 FAIL. Ife-Ojo BLOCKED (code not in repo).
Next: lw0.6/1.0 x r0.5c0.5 lineages k16r5lw6, k24r5lw6, k14r5lw6, k20r5lw10; magpie jobs 14,9,13,5,... and
adarsh-r7-1, wasabi-1/2 via agents; ATU stage 2 resumed.

## J6 ATU (agent; box/drivers/j6_atu_*.sh, worlds box/work/j6_atu/{val,real})
- Stage 1 (their documented exp 13 / 15 avg, public 0.818): atu13 alone 0.79849, rho 0.893, house +0.00000 (0/4) FAIL;
  atu15avg 0.79929, rho 0.896, FAIL (0/4). Val run 1h45, 3.1 GB per process.
- Stage 2 (exp 40 full chain: lgb/xgb/choice over SET40 views): val caches done except the 12-seed sequence model;
  val ensemble ETA ~01:00, real world ~07:00-09:00 Nov 2. atu_mf (their MF alone) gating.

## Noise-floor note (2 Nov 00:34)
wasabi_tsfx24g_ctl (JOB-wasabi-1 control: a same-recipe rebuild of the pool member tsfx24g) gates **PASS house
+0.00006 (4/4)** vs pool + kept. So a re-seed of an existing family clears the +0.00005 bar: passes at +0.00005..+0.00008
(mg_l1b, k20r5lw6g, mg_l14_b0) may be partly seed-averaging, not new signal. l15_l1xm (+0.00016) is clearly above it.
After the l15_l1xm keep: l11_nobb_re2 -0.00001 (1/4), l11_bb_re2 -0.00001 (2/4): absorbed.
CANDIDATE box_auto_1.csv (= box_l15_l1xm.csv, md5-identical; written by autokeep and the magpie agent at 00:09):
val 0.81773, +0.00026 over r6_rg, folds +0.00017/+0.00030/+0.00031/+0.00025 (4/4), rank corr 0.9990.

## J8 (Adarsh's rggen + rgxe rebuilt from adarsh-p-p-pushed-that@6822198 on JOB-adarsh-r7-1's rg4 frames; box/drivers/j8.sh)
- rggen: alone 0.79711, rho 0.880, house +0.00006 (4/4); KEPT w=2 (fixed-weight +0.00002).
- rgxe (r7_expo_frames + r7_rg_lgbx seed 0, --extra rgx): val 0.81349 (eval-mix 0.81411; rglgb w/o exposure 0.81165), 70 of
  479,090 pool val rows missing in his val frame (mean-filled as r7_box_map does); rho 0.952; house +0.00006 (4/4); KEPT w=4
  (fixed-weight +0.00001). Against r6_rg alone Adarsh measured +0.00031: our kept exposure/L1 riders already carry most of it.
- Refit (box/refit_write.py, Caruana 48 on full val): held-out +0.00021 over the fixed-weight blend (4/4); rgxe takes
  rglgb's weight (rgxe 8/48, rglgb 0). Files: box_r7joint.csv (fixed), box_r7joint_refit.csv (refit).
- rgxe seeds 1 + 2 running (box/drivers/j8_seeds.sh) to bag into rgxe.
## JOB-feinmaster-1: pool_box_auto_2.zip (box_auto_2 pool + current kept incl. rggen) uploaded to box-results; A1 gate running.

## magpie round (agent, 2 Nov 03:00-06:00)
JOB-16 l9_packxm +0.00017 vs old base, -0.00001 after l15_l14xm (not kept); JOB-21/19/24/20/22-sibling all FAIL; JOB-12/8 on hold.
JOB-17 (L18 kept audit, box/l18_kept_audit.md): drop-one l15_l14xm +0.00058 (40/40), rggen +0.00005, others ~0; honest set
(pool + l15_l14xm + rggen) val 0.81800 vs 0.81797 kept. JOB-18 (L19, box/l19_pick_se.md): kept vs pool +0.00050 (SE 0.00016
public / 0.00010 private); picking the best of k near-equal uploads by public score inflates +0.00006..+0.00017 -> pick by
honest val, keep one 4 Nov slot for the final paired check. JOB-25 L28 l15_l14hxm 0.81393, rho 0.935: house +0.00005 (4/4) vs
pool+kept, +0.00026 with l15_l14xm out: to be added as a rider (refit splits weight); L29 l15_l14c0xm FAIL.

## J6 ATU: DEAD (2 Nov 06:00)
Full exp-40 chain rebuilt on our split (12 sequence seeds, all SET40 views; their day-3 ES AUCs match their docs: lgb 0.82807,
xgb 0.82812, choice ~0.8278). Vs pool + kept (house): atu40 (rank-mean of members) 0.81187 rho 0.943 +0.00000 (2/4);
atu40_lgb 0.81125 +0.00001 (4/4); atu40_xgb 0.81105 +0.00001 (3/4); atu40_choice 0.81129 +0.00000 (2/4); atu_seq (12-seed
sequence model) 0.77191 rho 0.815 -0.00000 (0/4); atu_softaud 0.79443 -0.00001 (1/4); atu13/atu15avg/atu_mf +0.00000 (0/4).
All FAIL: ATU's stack is captured by the pool. Real-world runs stopped (val world box/work/j6_atu/val, real box/work/j6_atu/real).
- rgxe = 7-seed bag (seeds 0-6, val 0.81379; 3-seed 0.81374, 1-seed 0.81349): saturated. kept.json updated (w4).
- box_auto_3.csv (autokeep 06:51, fixed weights, val 0.81802): superseded by refit files, not for the board. Autokeep candidate writing disabled (autokeep_last_csv_val=9); refit candidates are written by hand (box/refit_write.py).
- JOB-adarsh-r7-1: choice head died at 04:53 on a py3.12-only f-string (nested double quotes) in hw_comp choice_head.py:249 under our py3.9 venv; quote-swap patch (semantically identical, only incompatible line), driver relaunched 07:16.

## box2
- 2 Nov setup: 96 cores, 377 GB. venv on python3.12 (system python3 is 3.9). Pool-only val 0.81747 (folds 0.81402 0.81916 0.8203 0.81644).
  Kept files mirrored from box-results `r7jr_*` into the same `../jobs/...` paths as kept.json. l15_l14hxm uses l15_l14xm's row files
  (ρ 0.997 vs l14xm, so the alignment holds). **Missing:** `va/ev_rgxe7.npy` (asked box1), so box2 gates against `box/final/kept_r7joint_refit.json`
  (the shipped set, 1-seed rgxe) until it arrives.
- JOB-magpie-28 (B2): smoke failed on `KeyError r_ts` (train.npz has no r_ts). Box2 patched it as `r_ts = e_ts[r_ev]` (one line), then SMOKE_OK
  (peak 0.58 GB). Full run: `box/drivers/box2_job_m28.sh`.
- JOB-magpie-28 B2: **STOP** (rebuild rank corr 1.000000; lambda* 1.0 8/8; S_e AUC 0.6732; no cohort |delta| >= 0.03). 1.4 min, 0.83 GB.
- JOB-magpie-29 B1: **DEAD** (event-fold -0.00021 SE 0.00017, user-fold -0.00029; sanity day-3 vectors -0.00347). 12 min, ~3.1 GB per pipeline.
- JOB-magpie-8 L7 k16f: **BLOCKED** (PRIOR=ridge chains still collapse, ALS init 0.64-0.78 -> running mean 0.55-0.70). Stopped by box2.
- After rgxe7/l14h files arrived from box1, `gate.py show` on box/kept.json gives **0.81802** (same as box1).
- Repro of box_r7joint_refit.csv on box2 (`refit_write.py --kept box/final/kept_r7joint_refit.json`): same refit (0.81830 / fixed 0.81798), same row order, Spearman 0.99999999999985; 8,187 of 529,390 values differ by at most 3.8e-6 (7th-decimal rounding, numpy 2.5.4 / scipy 1.18.1 on py3.12), so the md5 differs (d8b384c8). Equivalent, but not byte-identical across machines.
- **Candidate `box2_r7joint_a2.csv`** (JOB-feinmaster-2): refit set + feinmaster A2 (S + R + 0.105 J). House gate over the shipped refit set +0.00032 (4/4) vs control +0.00004, so net **+0.00028**; honest cross-fit residual of J +0.00026 (4/4), noise +0.00000. On box-candidates.
- J18 (one GBDT: all production cols + L1/L14 + expo + L28 + G5; no rg yet): val **0.81678** at 600 rounds x 4 seeds (stage A prod+expo family 0.81435). Gate vs pool + kept: **PASS house +0.00010 (4/4)**, fixed w8 +0.00010 (4/4). Instead of the pool: kept-only base 0.81648 -> +0.00028, so it does not replace the pool. Final building (850 rounds).
- J20 l15_l14hg (l15_l14h head + G5): alone 0.81405 (control without G5 0.81363). Rider +0.00006 (4/4): under the bar. **Replacing l15_l14hxm: PASS house +0.00012 (4/4)**. Final building.
- J21 l15_l14hg6 (G6 block, 42 extra cols): alone 0.81423 (J20 0.81402). Replacing l15_l14hxm +0.00014 [13 14 11 15]e-5 vs J20 +0.00012 [12 11 14 9]e-5 on the same folds: diff +0.00002 (3/4), under the ship-instead bar of +0.00005. Rider +0.00009 (4/4). **J20 stays.**
- Finals on box-results: J20 `box2_l15_l14hgxm_{va,ev}.npy` + `box2_l15_l14hg_R{va,ev}.npy`; J18 `box2_j18n6x_{va,ev}.npy` + `box2_j18n6_R{va,ev}.npy` (850 rounds x 4 seeds; 35 min, 18 GB).
- **Combined candidate on the a2 set (laptop 17:40), box/box2_combo.py: honest nested vs the shipped a2 recipe (house halves; weights fit on each train half, a2-form scored on the test half):**
  combo1 (J20 + J18) +0.00015; 2a (J20 + J18g6 + box3/box4 k24g6) +0.00018; **2b (J21 + J18g6 + box3/box4 k24g6) +0.00020 (4/4) [21 15 18 25]e-5**;
  2c (every candidate, refit picks J21 + J18g6) +0.00019; 2d (2b + box5_k24g6) +0.00020; 2e (2d + box5 k20g6/k16g6 + box6 J18 twin) +0.00019 (refit gives them 0).
  L33 bag ties refit (+-0.00001) in every variant. **Shipped: `box2_a2_combo2b.csv`** (box-candidates). First attempt of 2a-2c deadlocked (fork pool + threaded BLAS, 3 concurrent);
  reran one at a time with OMP_NUM_THREADS=1 (box/drivers/box2_combo2.sh).
- **combo3 = combo2b + box3_mnlx_g6s01 (MNL exposure net + G6, house +0.00012 4/4 alone): honest +0.00024 (4/4) [26 18 23 27]e-5 vs a2** (2b +0.00020; beats it on every fold), bag +0.00023; refit weight 6/48. **New pick: `box2_a2_combo3.csv`** (box-candidates).
- MNL+G6 (J23) combos, all vs the shipped a2 (honest nested): combo4 = combo3 + box4_mnlx_g6s23 +0.00024 [28 21 22 27]; combo5 = + box6_mnlx_g6k20s23 +0.00024 (refit gives K20 0);
  **combo6 = combo5 + box5_mnlx_g6s01_k16: +0.00026 (4/4) [29 20 23 31]e-5, bag +0.00025** (refit: J21 10, rgxe 9, J18g6 6, box5 K16 MNL 6, box4 K24 MNL 4 /48). **New pick: `box2_a2_combo6.csv`.**
- **combo8 = combo6 + box4_j26a (J26 all-blocks MNL net, G6 + L14): honest +0.00033 (4/4) [38 24 32 39]e-5 vs a2** (combo6 +0.00026; beats it on every fold), bag +0.00033; refit: box4_j26a 12, rgxe 9, J21 7, tsfx16g 5, box5 K16 MNL 4 (/48). **New pick: `box2_a2_combo8.csv`.**
- **3 Nov, final ladder (honest nested vs the shipped a2 recipe, box/box2_combo.py, deterministic wblend):** combo8 +0.00033; 7e (rgxe -> rgxg6) +0.00038;
  combo9 (+ J26 K16/K20) +0.00039; combo10r (4-seed J26, bag) +0.00038; **combo10 (box5_j40dk16 J40d replacing the K16 J26) +0.00050 [55 40 46 59]e-5 = +0.00011 vs combo9 (4/4)**;
  combo10bag +0.00049; **combo10bag4 (4-seed J40d K16, bag) +0.00049 = the 06:45 file** (box2_a2_combo10bag4.csv, md5 69fce54c71625293b7afc771411f8545,
  byte-identical on box2 / box3 / laptop; box/final/MANIFEST_combo10.md, box2_combo10bag4_repro.zip, box/final/requirements-lock.txt).
- Absorbed / flat after combo10 (refit weight ~0 or <= +0.00001): rggeng6 (-0.00002), J43 K24 (+0.00001), J43 K20 (0/48), rgxg6rare replacing rgxg6 (-0.00008, val-only check),
  J26 4-seed swaps (ties), box6 K20 MNL/J26 (0/48). Others' absorbed results (J39, J44, J45, J46, J47/J47d) agree: the feature space is saturated at combo10.
- Repro work: X @ w replaced by a fixed-order elementwise blend (BLAS kernel independence, box3 J11b); pinned env lock file; BAG=16 rebuild (parallel, exact; box3's
  'sub' shadowing bug fixed). sphfit.py itself is reproducible only to ~1e-6 run to run (multithreaded index_add_), the blend layer byte for byte.
- J40f (sphfit SF_ISCALE / SF_BU): DEAD at the stage gate (+0.0000 / +0.0001 vs +0.0010 bar); duplicate of box4's claim (my stale QUEUE read), numbers matched box4's.
- JOB-magpie-38 (B15/B16): config pair +0.00028 single-model (PARK), pruning costs (PARK), gate replacing J18 +0.00001 (FAIL). JOB-magpie-40 (B9 structural joint MAP): DEAD (+0.00000 over A).
- JOB-magpie-36 (B12 Poisson exposure): DEAD (within 0.5465 vs SVD 0.5696; residual -0.00003 1/4).
- Idle, so box2 is building the K24 lineage caches (`box/drivers/fam2.sh k24 24`, box/work/k24) so head jobs can start here without waiting.

### combo13 (3 Nov 13:15 UTC), SHIPPABLE, verified byte-identical on box1 + box3
- **box2_a2_combo13.csv** md5 `ff5b6e71c7d425ea429e70b5aec6d2b0` (box-candidates); box2_combo13_repro.zip + box2_combo13_va.npy (box-results, va md5 c3996c3e = pretest base).
- = combo10bag4 with 4 R18 swaps: box3_k24g6->box3_i2c_r18gb1_g6, k20r5lw6g->box5_r18_k20g6, box4_j26a4s->box6_j26k24r18gs4 (guarded 4-seed), box5_j40dk16_4s->box5_r18j40dk16. L33 bag-16, deterministic wblend, pinned env.
- Honest nested vs a2: bag **+0.00060 (4/4) [65 48 60 66]e-5**; refit +0.00060. Over combo10bag4 (+0.00049): **+0.00011 (4/4)**. rho vs combo10bag4 0.99964.
- R18 swap ladder (val-only, over combo10bag4): K24+K20 +0.00005; +J26 +0.00010; +J40d (p6) +0.00011; guarded J26 2-/4-seed (p13/p14) same.
- **combo14 search CLOSED: every R25 variant ties combo13 (best +0.00001), the blend is saturated for item-vector twins:** R25 K24 family swap (p10, w 1/48); R25 MNL box3 swap/add (p11/p12); box4 R25 MNL swap (p16); both (p17); J18-R25 (p15; alone 0.81749, -0.00001); R25 J40d K16 2-/4-seed swap (p18/p23); R25 MNL K16 swap (p19); R25 J40d K20 add/swap (p20/p21); box1 R25 J26-K24 swap/add (p22/p24); arms e (p25/p26); box5 R25 J26-K16 add (p27); both R25 J26 nets add (p28). All +0.00059..+0.00061.

### combo13s (3 Nov 14:25 UTC, R60 robustness), SHIPPABLE, verified byte-identical on box3
- **box2_a2_combo13s.csv** md5 `7ef8506e67e457953957f56c51d26257` (box-candidates); box2_combo13s_repro.zip + box2_combo13s_va.npy (md5 ec9fcc9f) on box-results.
- = combo13 with 3 seed-bagged members (2 -> 4 seeds each): box5_r18j40dk16s4 (w 13.6), box3_i2c_r18gb1_g6s4 (2.3), box4_mnlx_g6s23s4 (0.2); rgxg6 already 7 seeds, box6_j26k24r18gs4 4.
- Honest nested vs a2: bag **+0.00060 (4/4) [66 48 61 66]e-5** (combo13 [65 48 60 66]); refit +0.00061. Ship rule (within -0.00002, more seeds) met -> preferred over combo13. Spearman vs combo13 0.999978.
- R57 (combo13 residual anatomy): member-rank-sd D6-D10 +0.002..+0.003 stake each (= the CTR gradient), hours since cut <= +0.0014; honest event-level has-click head -0.00022 / -0.00024 (0/4): combo13 already holds the attainable between-event signal. Table box2_r57_table.tsv.

### 3 Nov evening: offsets on the probit scale (combo14a -> P4), board 0.832747
| file | md5 | what | honest | board |
|---|---|---|---|---|
| combo14a | 87a3fe53 | combo13s + box6_r84s4 + **0.07 fm_f24 offset** (Nihal's OFF form) | +0.00010 over combo13s (4/4) | 0.832621 |
| combo14b | e2b8669a | 14a + box4_j26c + l15_l14b3xm | +0.00002 over 14a (4/4) | 0.832620 |
| PROBE P1 | c2a8e4dd | 14a, f24 -> delay-tempered f24 (c4.5 tau48) | +0.00002 (3/4) | 0.832615 |
| PROBE P2 (box3 build) | e1ba85f7 | 14a + 0.02 R102 (user has-click rate) | +0.00003 (3/4, P 0.99) | 0.832664 |
| PROBE P3 | 11fbd53e | P1 + 0.02 R102 | | 0.832655 |
| **PROBE P4** | **424dcae1** | **P2 + 0.147 m + 0.059 (z - m), z = std probit(rank(box5_r95clogit))** | +0.00005 over P2 (4/4, P 0.98); within part P 0.943 | **0.832747** |
- P4 byte-identical across box2 and box3 builds. Harness: box2_combo.py / box2_combo_va.py take OFF='va:ev:g[,...]' (ev in eval r_rowid order, reordered to pool ev_rowid).
- Dead tonight on box2's gates: R99 f24-R25 (swap -0.00007), R100 per-bucket g (+0.00001), R76 context stacker, R81 / R84-family adds (+0.00003 max), R83 rgxg6r25 swap (-0.00005), round-6 rgxg6c swap (-0.00002). R101 tau96 passes the harness (+0.00003 4/4) but the tau48 board probes were <= 0.
- ghrel.py fixed: the release object's asset list is truncated; lookups are paginated now.

## J10 + L15-head-on-L14-variants (magpie agent, 2 Nov 07:00-08:00): DEAD
J10 (3-fit K16/K24/K32 averaged L14 columns, NSEED 12): alone 0.81373 (orig l15_l14xm 0.81336); as replacement: vs base
without l15_l14xm -0.00000 (0/4) [orig +0.00000]; without l15_l14xm + l15_l14hxm +0.00021 (4/4) [orig +0.00022]: no gain.
L15 head on L14 b3 (0.81287) +0.00002 (4/4), d (0.81160) +0.00000, a0 (0.81304) -0.00000, c0 +0.00001: FAIL.
The L14 basin is covered by b0 + the l15_l14hxm rider.
- rgch: second failure (r7_rg_choice.py fill(): last 32-col block of 204 features is 12 wide but the dst slice ran into the null-flag columns -> broadcast error); fixed the slice to x.shape[1] in the job worktree only (Adarsh's branch untouched), relaunched 07:50.

## J12 rgxl1 (box1, magpie agent, 2 Nov)
- `box/rgl1_frames.py`: the kept l15_l14xm arm's L14 b0 columns (mg_l14_sph via JOB-magpie-22's mg_head adapter, K24 SPH8 end
  W0 0 ANC .3 WSNC .1, 69 l14_* cols) fitted at each rg4 frame's own cutoff, keyed by rowid -> `rgl1_<c>_<t>_<end>.parquet`;
  `merge` writes rgxl1 = rgx ⨝ rgl1. Frames = cache blocks (day1 111,266 ev, day2 106,877, day3 97,717; val 47,928 ev /
  479,280 rows; per-frame cosf sanity AUC 0.72-0.82). Driver box/drivers/j12.sh, LightGBM box/drivers/j12_lgbx.sh
  (r7_rg_lgbx.py seeds 0,1,2, 312 features with rgxl1). Frame build ~2-3 min per cutoff, 8 in parallel.
- val: rgxl1 seeds 0.81486 / 0.81487 / -, bag **0.81513** (rgxe seed 0 was 0.81349); rgl1 seeds 0.81279 / 0.81274, bag
  0.81299. Mapped with r7_box_map.py (70 pool rows mean-filled) to ../jobs/j8/out_j12val/va_{rgxl1,rgl1}.npy.
- gates (pool + kept = mg_l1b, k20r5lw6g, mg_l14_b0, l15_l1xm, l15_l14xm, rggen, rgxe, l15_l14hxm; 0.81802):
  `GATE rgxl1_norgxe` (rgxe REPLACED, base 0.81802 without rgxe): **PASS house +0.00005 (3/4)**, folds [-0 9e-5 7e-5 5e-5],
  weight 9.2/48, fixed w4 +0.00001 (3/4) -> below the +0.00010 bar.
  `GATE rgxl1` (added on top, rgxe in): FAIL house -0.00001 (2/4). `GATE rgl1`: FAIL house -0.00000 (0/4), rho 0.956.
  Verdict: no keep. The L14 block lifts their LightGBM +0.0016 standalone (0.81513 vs rgxe 0.81349) but the kept
  l15_l14xm / l15_l14hxm already carry that signal. Submit-mode runs (same seeds) were started speculatively and land in
  data/rg/repo/data/feat/j12_{rgxl1,rgl1}_eval.parquet.

## box4
- 2 Nov setup (host isutilityfra0501, 96 cores, 377 GB; venv python3.9 like box1): pool-only val 0.81747 (folds 0.81402 0.81916 0.8203 0.81644), SETUP_OK; raw CSVs fetched.
  No GNU time on this host: `box/drivers/box4_peak.py` stands in (prints the same "Maximum resident set size" line).
  Kept files mirrored from box-results `r7jr_*` into `box4_kept/` (local); `rgxe7` still not on box-results, so box4 gates against the
  shipped set (`box/final/kept_r7joint_refit.json`, val 0.81798) through `box/drivers/box4_gate.sh` (scratch dir, never the live kept.json).
- K24 lineage rebuilt on box4 (`box/drivers/box4_fam2.sh k24 24 ""` = fam2.sh recipe): ft + sphfit days 1-7 in 6 min; caches building.
- J10 (claimed): `box/drivers/box4_j10.sh` in worktree ../box4_j10 (claude-dev + loop-magpie@dbc3461 mg_* files). L14 b0 cols at
  K16/K24/K32, per-column average of cosf/dotf/hmean_cos (+ slate-relative forms) + each fit's cosf (`box/box4_l14avg.py`; Procrustes is
  a no-op for within-fit cos/dot columns, so vectors are never mixed), l15_l14 head NSEED 12 / MNL_SEEDS 4.
  Incumbent reference: `GATE box4_ref_l15_l14xm` vs shipped set minus l15_l14xm (val 0.81779): PASS house +0.00021 (4/4)
  [2.2e-4 1.9e-4 2.2e-4 1.9e-4]. J10 must beat that as a replacement.
- rgch (Adarsh choice head, 2 seeds): val 0.81256, rho 0.950, house +0.00001 (4/4) vs pool + 8 kept: FAIL. JOB-adarsh-r7-1 DONE.
- 2 Nov 14:25-14:50 UTC: J10 dropped (box1 finished it: dead). Bomb hunt batches 1-2 all NEGATIVE (research_notes/2026-11-02_box4_bombhunt1.md),
  research handed back to box3. J17a BLOCKED (this host's permission check refuses hw_comp code; val-design note in MESSAGES).
  K24 lineage caches done (val 6.8 GB / final 9.5 GB peak; val LightGBM 0.81256 = box1's sf K24 0.81257).
  box4 kept copy `box4_kept/kept_live8.json` = live kept.json (8 families incl. rgxe7, l15_l14hxm) from box-results: val 0.81802 (= box1/box2).
- JOB-magpie-31 (B3 `oo` backbone swap, claimed on main 14:48 UTC): worktree ../job_b3 = claude-dev@cf00554 + loop-magpie@511aa64
  mg_b3_{oo_ft.py,driver.sh}; local patches only: /usr/bin/time -> box4_peak.py, gate via box4_gate.sh + kept_live8.json. DRY_OK,
  SMOKE_OK (PORT_OK max|dV| 0, oo c0 +0.147 after 1 epoch, leak asserts passed). Full run started 14:48 UTC (NT=24, FTP=7).
- 2 Nov 15:48 UTC: **JOB-magpie-31 (B3 oo backbone swap) FAIL**: net house +0.00004 (4/4) vs same-recipe control (bar +0.00015).
  Arm b3oo24 alone 0.81449 rho 0.951, house +0.00004 (4/4) vs pool + 8 kept; control b3ctl24 0.81439 rho 0.954, +0.00000 (1/4).
  oo c0 +1.44 -> +2.11 (days 1-7), leak asserts passed. No finals. Details + files: BOX_JOBS (main), box-results fam_b3*, box4_b3_summary.txt.
- Pre-tests for the laptop (research_notes/2026-11-02_box4_mixexpo.md): mixture exposure models DEAD (ex_cos 0.5696 > spectral 0.5605 >
  LDA 0.5459; no discrete group structure), P4 history-item similarity DEAD (+0.0002 within at best), P6 repeat-skip weighting DEAD
  (identical to b0 to 4 decimals).
- J19a (box1): LightGBM linear_tree on the K24 exposure frame, lambda 0.1/1/10: bag 0.81443/0.81441/~0.8144 (plain K24 0.81437), rho 0.954, house -0.00000 / -0.00000 / +0.00000 vs pool + kept: DEAD (linear leaves = same ranking; diverge past ~300 rounds).

## box5
Host isutilitydal1401a (96 cores, 251 GB). Setup OK: pool-only val 0.81747, kept (8 families, mirrored from box-results r7jr_* + l15_l14h*) 0.81802.
- J16 (ShushantaTUD rebuild): BLOCKED. Code read (c5cc0a2: no network/deletes/subprocesses; **no LICENSE**). data_v4 built
  (6,868,240 train rows < C4 + 479,090 val; mksplit peak 19.1 GB). Wrapper box/box5_shush.py + box/drivers/box5_j16.sh ready;
  this host's Claude permissions refuse to run external code (same as box2/box4), waits for the operator.
- J19 (learner swaps on the K24 exposure frame, box/box5_learner.py = family.py + LEARNER knob; own K24 lineage via
  box4_fam2.sh, val cache 27 min, val pipeline peak 6.4 GB). Bags = 2 cfgs x 2 seeds, n* on the 10-round grid (as family.py).

  | arm | learner | bag val | n* (cfg0/cfg1) | rho within vs pool | house refit | verdict | peak RAM |
  |---|---|---|---|---|---|---|---|
  | box5_k24g | LightGBM (control, = tsfx24g recipe) | 0.81448 | 600/570 | 0.954 | -0.00000 (1/4) | FAIL | 6.0 GB |
  | box5_k24lin01 | linear_tree, lambda 0.1 | 0.81450 | 360/360 | 0.954 | -0.00000 (0/4) | FAIL | 8.3 GB |
  | box5_k24lin1 | linear_tree, lambda 1 | 0.81452 | 330/380 | 0.954 | -0.00000 (0/4) | FAIL | 8.3 GB |
  | box5_k24lin10 | linear_tree, lambda 10 | 0.81448 | 370/370 | 0.954 | -0.00000 (0/4) | FAIL | 8.3 GB |

  **J19a DEAD**: linear leaves = +0.00004 standalone over the same-frame control (noise) and the same within-event ranking
  (rho 0.954 both). They converge in ~350 rounds instead of 600, but one member (lambda 1, cfg1 seed2) blew up to 0.783 at
  600 rounds (unstable; n* selection avoided it). (box1 ran J19a in parallel with the same verdict; box5 missed its 15:48 handover.)
  | box5_k24cat | CatBoost Logloss, depth 6 / 8, lr 0.05, border 254, backbone baseline | 0.81428 (alone 0.81432) | 1050/750 its | 0.953 | -0.00000 (0/4) | FAIL | 10.4 GB |

  **J19b DEAD**: CatBoost is weaker than LightGBM on the same frame (single members 0.8141-0.8142 at depth 6, depth 8 peaks at
  ~500 its then overfits to 0.8136 by 2000) and ranks events the same way (rho 0.953). Replacement gate skipped: a weaker,
  equally correlated model cannot beat the pool's GBDT families as a swap. **J19 DEAD overall: the learner is not the gap.**
  K24 lineage (val + final caches) stays on box5 at box/work/k24 for future head jobs.
- J17 (box1): rglgb at --val-cutoff 1737849600 (day-6 first events), --days 3 0.83352 vs --days 5 0.83356 (eval-mix 0.82507 vs 0.82513): +0.00004, noise. DEAD; more frames do not help the rg LightGBM.
- J13 (box1) rg cols (wals9_dotavg*, wals8b_*, gen_p, gen_dot; 16) in the K24 exposure bag: bag 0.81657 (alone 0.81661, strongest single family; tsfx24g ~0.8149), rho 0.969, house +0.00002 (3/4), fixed w8 +0.00007 (4/4): FAIL; n* hit the 600 cap -> rerun NMAX=1500 (J13_rgx15).
- J13 rerun NMAX 1500 (n* 840/650): bag 0.81660, house +0.00002 (3/4): DEAD.
- 2 Nov 18:07 UTC: **box4_k24g6** (G6 production family for box2's combo2; box3_famx.py FEXTRA=box4_g6x, SEEDS=5,6, box4 K24 caches):
  bag val 0.81461, alone 0.81465, rho 0.953; `GATE box4_k24g6: FAIL house +0.00005 (4/4)` [6 3 7 4]e-5 vs pool + live kept (0.81802),
  weight 6.8/48. Combo input, not a standalone keep. box-results: box4_k24g6_{va,Rva,ev,Rev}.npy. Peak 12.5 / 7.3 GB, 21 min wall.

## box6
Host isutilitydal1401b (96 cores, 251 GB). Pool-only val 0.81747 and kept 0.81802 verified (kept files mirrored from box-results).
Own caches: K24 (box/drivers/box6_fam2.sh k24 24; val 6.1 GB / final 9.3 GB peak, ~50 min) + expo val/final (2.9 / 4.7 GB); K20 building.
- J15 (YASASHWI70 rebuild): prepared (code audited, 2 env patches, data_v4, box/drivers/box6_j15.sh), then RELEASED: this host's Claude
  permissions refuse outside code (box1 the same). Waits for Luka.
- **J22b** `box6_j18k24g6x` = box2's J18 recipe (box/drivers/box2_J18_RECIPE.md, loop-magpie@d874297: LIN=l1l14, XCOLS='.', expo +
  expoB + G6, MNL=0) on box6's own K24 caches, **seeds 11,12,13** (NSEED 3, NR 600): alone **0.81682** (box2's G6 twin 0.81687,
  G5 0.81678), within-event Spearman vs pool 0.968; house **+0.00009 (4/4)** [11 8 10 8]e-5, fixed w8 +0.00010 (4/4), family
  weight 10.5/48. Just under the +0.00010 keep bar as an addition; meant as a re-seeded twin for box2's combo. Peak 9.6 GB, 11 min
  val (G6 block 4.2 GB, 7 min). Val on box-results: box6_j18k24g6x_va.npy + box6_j18k24g6_Rva.npy. Final (NR 850 x 3 seeds, 24 min, 18.6 GB)
  on box-results: box6_j18k24g6x_ev.npy + box6_j18k24g6_Rev.npy (eval.npz row indices); eval Spearman vs box2_j18n6x 0.9988.
  Column-driver reference heads on the same K24 caches (not new families): l15_l14hxm 0.81360, l15_l1l14xm 0.81337.
- 2 Nov 18:33 UTC: **JOB-magpie-35 (B11 per-user exposure-hinge slope) PARK**: gate0 h PASS (r +0.10 z 19), X - calib +0.00006
  [24 -2 -3 7]e-5, per-user part PX - P +0.00002 (noise); no family. Unblocked by loop-magpie@a354823 (my r_ev-order report).
- **G6 production families for box2's combo2** (box3 request 17:35 UTC; box/drivers/box5_g6fam.sh = box3_famx.py, i.e.
  box/family.py unchanged + box3_g5_extra.py G6=1 columns, on box5's own fam2.sh lineages K24 / K16 / K20). All three on
  box-results as `box5_<k>g6_{va,Rva,ev,Rev}.npy` (Rev = eval row index, all 529,390 rows once, checked; gate.py layout).

  | family | lineage, seeds | bag val | n* | alone | rho within vs pool | house refit | weight /48 | peak RAM val/final |
  |---|---|---|---|---|---|---|---|---|
  | box5_k24g6 | K24, 3,4 | 0.81462 | 520/570 | 0.81466 | 0.953 | +0.00004 (4/4) | 6.8 | 6.8 / 12.0 GB |
  | box5_k16g6 | K16, 1,2 | 0.81500 | 600/580 | 0.81504 | 0.956 | +0.00002 (4/4) | 5.2 | 7.2 / 12.0 GB |
  | box5_k20g6 | K20, 1,2 | 0.81473 | 570/490 | 0.81478 | 0.955 | +0.00001 (4/4) | 3.2 | 7.1 / 12.0 GB |

  Each FAILs the +0.00010 keep bar alone (like box3_k24g6 +0.00007); they exist for the combo refit, which decides.
  G6 on K24 lifts the same-frame control 0.81448 -> 0.81462 (box3: +0.00035 on its cache). K16/K20 lineages: box4_fam2.sh
  (same recipe as k24), val + final caches ~1 h with 2 lineages in parallel.
- Inbox pre-tests (details + tables in BOX_JOBS on main): **JOB-magpie-32 B8 DEAD** (REPRO_OK, HARNESS_OK; best lift_a0.5
  +0.00001 within vs bar +0.0030). **JOB-magpie-34 B13 DEAD** (LEAKTEST OK; X - calib -0.00008, 0/4). JOB-magpie-39 B18
  (GROW x1.42 day-6 check) running.
- JOB-magpie-30 (B5 nested re-admission, 106 candidates vs pool + 8 kept, box1): VERDICT DEAD, outer +0.00002 (SE 0.00001), null max +0.00000, re-admitted none; B6 dead with it. Report box/b5_readmit.md (box-results).
- **JOB-magpie-37 B17** (11-way slate-MNL + outside option mixed with binary as a LightGBM custom objective, inside the production
  K24 exposure family; loop-magpie@42df5ad after box6 reported the cross-frame event-id assert): **DEAD.** Control m=0 0.81436;
  m 0.3 / 0.7 / 1 = 0.81412 / 0.81278 / 0.81153 (-0.00023 / -0.00158 / -0.00283, each 0/4 folds, bootstrap CIs all below 0);
  MNL arms early-stop at 50-100 rounds. Best arm gate vs pool + kept -0.00001 (1/4). ~17 min, ~6 GB per family. Details on main BOX_JOBS.
- **JOB-magpie-39 B18: KEEP GROW x1.42** (day-6 split: bag flat x1.0..x1.6 within +-0.00002; order stable). Table in BOX_JOBS on main.
- **J22a** `box6_j18k20g6x` = the same J18 + G6 recipe on box6's own **K20** lineage (box6_fam2.sh k20 20 + K20 expo + its own L1/L14/expoB
  cols, loop-magpie@d874297), seeds 11-13, NR 600: alone **0.81679**, within-event Spearman vs pool 0.969 (K20 is no more decorrelated
  than K24's 0.968; val Spearman vs the K24 twin 0.9966); house **+0.00006 (4/4)** [4 7 7 5]e-5, fixed w8 +0.00008 (4/4), weight
  7.8/48. Under the bar alone; combo input. Peak 9.6 GB, 9 min val. box-results: box6_j18k20g6x_va.npy + box6_j18k20g6_Rva.npy;
  final (NR 850, 18 min, 18.6 GB) box6_j18k20g6x_ev.npy + box6_j18k20g6_Rev.npy, eval Spearman vs box2_j18n6x 0.9977. **J22 DONE.**
- 2 Nov 22:12 UTC: **J23 K24 arm box4_mnlx_g6s23** (MNL exposure net + G6, seeds 2,3 rank avg, box4 K24 caches; driver box4_mnlg6b.sh):
  alone 0.81499, rho 0.950; `GATE box4_mnlx_g6s23: PASS house +0.00013 (4/4)` [16 9 12 16]e-5 vs pool + live kept (0.81802), weight 11.2/48.
  Seed twin of box3_mnlx_g6s01 (+0.00012). box-results: box4_mnlx_g6s23_{va,Rva,ev,Rev}.npy. Not kept by box4 (combo3 input; Luka keeps).
- **J23 (box6 arm)** `box6_mnlx_g6k20s23` = box3's MNL exposure net + G6 (box/box3_mnlx.py; inputs = expo_{mode}.npz 51 + G6-only
  g6x 35 = 86 cols, rows asserted, same as box/box3_mnlx_inputs.py) on box6's own **K20** lineage, seeds 2,3, 2-seed rank average:
  alone **0.81512**, within-event Spearman vs pool 0.953; **house +0.00010 (4/4)** [11 5 15 10]e-5, fixed w8 +0.00012 (4/4),
  weight 9.5/48 -> PASS at the bar. Single seeds: s2 0.81504 +0.00009 (4/4), s3 0.81499 +0.00010 (4/4); seed corr 0.998 (val and
  eval). Val 10 min / 3.6 GB per seed, final 19 min / 6.3 GB; G6 blocks 4.0 / 6.0 GB. box-results:
  box6_mnlx_g6k20s23_{va,Rva,ev,Rev}.npy (Rva = K20 v_Rva train-row ids, 479,280; Rev = final_Rev, 529,390). Not kept (combo input;
  Luka / box2 decide).
- **J23 (G6 MNL exposure nets, box3_mnlx.py = r5b_slatenet_expo.py unchanged, exposure branch = expo 51 + G6 35 cols, rows
  asserted; box/drivers/box5_j23.sh) on box5's K16 / K20 lineages, seeds 0,1: ALL PASS.**

  | arm | alone | rho within vs pool | house refit | weight /48 |
  |---|---|---|---|---|
  | box5_mnlx_g6_k16_s0 | 0.81530 | 0.952 | +0.00016 (4/4) PASS | 12.0 |
  | box5_mnlx_g6_k16_s1 | 0.81518 | 0.952 | +0.00011 (4/4) PASS | 10.5 |
  | **box5_mnlx_g6s01_k16** (2-seed rank avg) | 0.81535 | 0.953 | **+0.00015 (4/4) PASS** | 12.5 |
  | box5_mnlx_g6_k20_s0 | 0.81503 | 0.951 | +0.00012 (4/4) PASS | 10.2 |
  | box5_mnlx_g6_k20_s1 | 0.81490 | 0.951 | +0.00010 (4/4) PASS | 8.8 |
  | **box5_mnlx_g6s01_k20** (2-seed rank avg) | 0.81509 | 0.952 | **+0.00011 (4/4) PASS** | 10.2 |

  Seed corr 0.998 (val and eval) on both lineages. Val net 8 epochs ~11 min, 3.6 GB; final net ~20 min, 6.3 GB; all 8 nets in
  parallel at 12 threads: 33 min wall + gates. Files on box-results `box5_mnlx_g6s01_{k16,k20}_{va,Rva,ev,Rev}.npy` (Rva =
  v_Rva 479,280; Rev = final_Rev 529,390, checked). box2's combo6 (box2_a2_combo6.csv, honest +0.00026 vs a2) keeps
  box5_mnlx_g6s01_k16 at refit weight 6/48; K20 MNLs (box5's, box6's) were duplicates there.
- **G6 day-6 robustness check (box3 request 23:32 UTC): G6 HOLDS.** box5 K24 lineage, same code path for both arms
  (box/box5_famx_d6.py = family.py + mg_b18_nscale's 3 day-6 patches + box3_famx FEXTRA; control = B18's day-6 k24g exactly),
  SEEDS 1,2, NMAX 960. Day 6 (VAL_DAY=6, 5 frames, 351,380 rows / 35,138 events): control 0.83532 -> G6 0.83544, **+0.00012**,
  event folds [+32 +4 -15 +28]e-5 (3/4), within rho G6 vs ctl 0.991. Same seeds on day 4: 0.81444 -> 0.81464, **+0.00019** (3/4).
  Gain keeps its sign at ~0.6x the day-4 size. Day-6 G6 extras 13.7 min / 5.1 GB; each arm 10 min / 9-10 GB.
- **J28 G6u** (box6; box/box6_j28.py = box3_g6.py harness exec'd unchanged to its G6 columns, base = box2's combo6 val on its
  rank scale since the a2-form blend has negatives): **FAIL**. Base calib AUC 0.81885; within-slate h_len<=4 0.7266 (3,803 clicked
  events), u_imp<=30 0.7714 (11,012). G6 (A) over combo6 +0.00004 (R250). User-prior arms vs A: B (EX clk/lift/rk replaced)
  -0.00003 / -0.00006 (R250/R500), C (added) -0.00002 / -0.00003, each 1/4 folds; h_len<=4 within-slate deltas -0.0004..+0.0002
  (bar +0.002). The u-prior click shares correlate 0.99 with the global-prior ones (pseudo-count 2 swamps the prior), so the light-
  user gap is not in this column. Light users stay Bayes-limited. 3.5 min, 2.4 GB.
- **G6 VAL_DAY=6 robustness check, K20 lineage** (box3 request 23:33 UTC; box/drivers/box6_g6d6.sh; box/box6_famx_d6.py = family.py
  + B18 day-6 hooks + box3_famx FEXTRA; same method as box5's K24 check): day-6 K20 cache k20_b18d6 (5 frames, 35,138 day-6 events;
  mg_b18 CHK_OK; pipeline bag 0.83392, 25 min, 7.9 GB). Production family SEEDS 1,2, NMAX 1200: control 0.83546 (n* 1070/1020) ->
  +G6 0.83557 (n* 1160/1000): **d +0.00010, event folds [4 13 4 21]e-5 (4/4)**, within rho 0.991. Per member at 600 rounds
  (cfg/seed): 0/1 +0.00010, 0/2 +0.00006, 1/1 +0.00014, 1/2 +0.00005 (all > 0). **G6 HOLDS on day 6 on a second lineage**, at about
  half its day-4 size (box3 K24 day 4 +0.00035; box5 K24 day 6 +0.00012, 3/4). Families 17-18 min, 8.6 / 9.9 GB.
- 3 Nov 00:40 UTC: **J26 K24 (all-blocks MNL net: G6 MNL exposure net + L14 b0 per-day cols) PASS**, driver box4_j26.sh + box4_j26_inputs.py.
  Arm a (expo 51 + G6 35 + L14 70 = 156 cols): seeds 0.81690/0.81687, 2-seed alone 0.81708, rho 0.965; GATE vs pool + live kept (0.81802)
  PASS +0.00026 (4/4) [29 17 28 30]e-5 w 16.0/48; vs kept + box4_mnlx_g6s23 (0.81816) PASS +0.00012 (4/4) [13 8 14 14]e-5 w 14.8/48.
  Arm b (+ L28 expoB 7 = 163 cols): alone 0.81705, +0.00026 / +0.00011 (4/4): expoB adds nothing. box-results box4_j26{a,b}_{va,Rva,ev,Rev}.npy.
  Peaks: L14 cols 2.0-2.6 GB each, expoB 2.3 GB, nets as J23. 55 min wall.
- J24 rgxg6 (box1, G6 per rg4 frame + rgx in the rg LightGBM, 7 seeds): rgxg6: alone 0.81423  within-event Spearman vs pool 0.955  (pool val 0.81802) | replacing rgxe: GATE rgxg6_norgxe: PASS house +0.00022 (4/4), fixed-weight w=8 | addition: GATE rgxg6: PASS house +0.00014 (4/4), fixed-weight w=8 | PASS: val + eval files ../jobs/j8/out_j8/{va,ev}_rgxg6.npy (rows pool_Rva / pool_Rev) ready to keep / combo
- **J26 K20** (box6; box/drivers/box6_j26k20.sh = box4_j26.sh on box6's K20, reusing box6's K20 L14 b0 cols + expoB from J22a and the
  G6-only g6x from J23; inputs a 156 / b 163 cols, 0 non-finite): val seeds 0/1 a 0.81690 / 0.81689, b 0.81683 / 0.81692 (~10 min,
  4.8 GB each; per-epoch val peaks at epoch 6 ~0.8170 then flattens). 2-seed avg (seed corr val 0.997, ev 0.998): **arm a alone
  0.81710, rho 0.966, vs pool + live kept +0.00022 (4/4) [25 15 26 24]e-5 w 14.8/48; over kept + box6_mnlx_g6k20s23 (w8) +0.00012
  (4/4)**. Arm b (+expoB) +0.00022 / +0.00011: expoB adds nothing (as K24). box-results box6_j26k20{a,b}_{va,Rva,ev,Rev}.npy
  (Rva = K20 v_Rva, Rev = final_Rev). Then box6 -> **osprey** (single-model research, box/OSPREY.md).
- 3 Nov 01:09 UTC: **J26c K24 (J26a + box1 rg cols) FAIL the laptop bar**: alone 0.81760 (strongest single), vs kept +0.00028 (4/4), but on top of
  kept + box4_j26a +0.00003 (3/4) [-3 6 5 4]e-5 (bar +0.00005 4/4). Finals stopped at epoch 3/8. box-results box4_j26c_{va,Rva}.npy (val only).
- **J26 K16 (all-blocks MNL net = G6 MNL exposure net + L14 b0 per-day cols [+ L28 expoB]; box/drivers/box5_j26k16.sh = box4's
  box4_j26.sh on box5's K16 lineage, worktree ../box5_j26 = loop-magpie@d874297; gates via box/drivers/box5_gate.sh with
  box5_kept/*.json): ALL PASS.** Inputs a 156 cols / b 163 cols, 0 non-finite. 2-seed rank avg (seed corr 0.997 / 0.998).

  | arm | val nets s0 / s1 | alone | rho vs pool | vs pool + live kept (0.81802) | over + box5_mnlx_g6s01_k16 w8 (0.81816) |
  |---|---|---|---|---|---|
  | box5_j26k16a (G6 + L14) | 0.81704 / 0.81697 | 0.81720 | 0.966 | **+0.00024 (4/4)**, w 15.8/48 | **+0.00010 (4/4)**, w 14.5/48 |
  | box5_j26k16b (+ expoB) | 0.81699 / 0.81703 | 0.81720 | 0.966 | **+0.00025 (4/4)**, w 16.0/48 | **+0.00011 (4/4)**, w 14.8/48 |

  Strongest single models box5 has built (vs G6-only K16 MNL 0.81527; J18 GBDT 0.81687). L14 inside the MNL net adds
  information beyond the G6 MNL net; expoB adds nothing (as on box4's K24 and box6's K20). Files on box-results
  `box5_j26k16{a,b}_{va,Rva,ev,Rev}.npy` (Rva = v_Rva 479,280; Rev = final_Rev 529,390, checked). Wall: L14 cols + inputs 7 min,
  val nets 10 min, final nets ~25 min, 4 gates ~50 min.
- J24c rggen on G6 (box1: 11-way MLP head over gen_dot/gen_p + 35 G6 cols on the rg4 frames, 3 seeds, val): rggeng6: alone 0.80617  within-event Spearman vs pool 0.892  (pool val 0.81802) | addition: GATE rggeng6: PASS house +0.00009 (4/4), fixed-weight w=8
- rggeng6 7-seed finals (box1): rggeng6_7: alone 0.80627  within-event Spearman vs pool 0.893  (pool val 0.81802) | GATE rggeng6_7: PASS house +0.00009 (4/4), fixed-weight w=8; files box1_rggeng6_* on box-results
- J24b rgxg6l1 (box1: rgx + G6 + L14 b0 in the rg LightGBM, 7 seeds, val): rgxg6l1_norgxe: alone 0.81566  within-event Spearman vs pool 0.962  (pool val 0.81802) | replacing rgxe: GATE rgxg6l1_norgxe: PASS house +0.00023 (4/4), fixed-weight w=8 (J24 rgxg6 on the same base: +0.00022)
- 3 Nov 01:47 UTC: **J37 4-seed J26a K24: no gain** (alone 0.81710; vs kept +0.00025 4/4 = 2-seed; on top of 2-seed -0.00001 1/4). box4_j26a4s_* on box-results.
- 3 Nov 02:20 UTC: **J40b DEAD**: oo no-backbone K24 family + G6 0.81465 vs control 0.81451 (+0.00013 standalone, 3/4), but over combo9
  -0.00000 (0/4) w 0.8/48 (control 0.0/48). No finals.
- 3 Nov 02:23 UTC: **J40f DEAD at the stage gate** (sphfit Q7 beta_u / H5 iscale): within +0.0001 / +0.0000 (bar +0.0010); bu's c_AB +0.014
  is an artefact of slower movement from the shared start (move reproducibility equal across arms). No caches. Scripts box4_sphfit_x.py, box4_sf_cab.py.
- 3 Nov 02:32 UTC: **J40g Q14 SGNS item2vec (+ L4) DEAD at the pre-test** (box1; box/q14_sgns_c.py = Adarsh's r6b_q14_sgns.py generalised
  to any cutoff, train+eval histories < c + deduped logged clicks < c; D=16, window 5, 8 neg unigram^0.75, SparseAdam 0.01, bs 8192,
  30 epochs, ~16-21 min per cutoff at 4 threads, 1.4 GB; L4 = each pre-c clicked event's 9 skipped items as extra negatives for a random
  one of its last 5 history items). 10 cols (cos/max/l3/io/iolast + _dmax) on K24 v_Rtr blocks (as of c_d) and v_Rva (as of C4):
  box/work/q14/{sg16,sg16l4}_val.npz (NaN where no seen history; not finite-filled). Standalone cos-to-mean-history within 0.7459 / 0.7451
  (L4), within-event Spearman vs combo9 0.693 / 0.695. Residual over combo9 (box/q14_pretest.py, J29 harness, 4 event folds):
  sg16 R250 -0.00005 (0/4), R500 -0.00011 (0/4); sg16l4 R250 -0.00003 (2/4), R500 -0.00007 (1/4). Bar +0.00010 (4/4): FAIL, no builds.
- **J40d K16 (re-audit rank 4): rare-item columns in the J26a MNL frame = PASS as a replacement for box5_j26k16a.**
  Per block cutoff d1-7 on box5's K16 lineage (box/box5_j40d_cols.py; all clicks / history < c, scored rows >= c, asserted):
  J29 clicker centroids with the lineage's sphere-8 items at c (cc_cos / cc_n / cc_gap / cc_rk, leave-one-out) + a full 50k-item
  EASE on the distinct (user, item) clicks < c (lambda 1000, Cholesky float64; score = sum over the event's history items < c,
  + within-event rank + history count). 9 min / 20 GB per cutoff, 7 in parallel. Appended to J26a K16 inputs (156 + 7 = 163 cols),
  MNL nets seeds 0,1 (box/drivers/box5_j40d.sh): val 0.81735 / 0.81723, 2-seed alone 0.81749 (J26a K16 0.81720), seed corr 0.997.

  | gate | delta | folds | weight /48 |
  |---|---|---|---|
  | vs pool + live kept (0.81802) | +0.00039 | 4/4 [42 30 38 44]e-5 | 19.8 (J26a K16 here: +0.00024) |
  | **over pool + kept + 2-seed box5_j26k16a (0.81819): replacement** | **+0.00014** | **4/4** [13 15 15 13]e-5 | 18.5 |
  | over combo9 (box/pretest.py; J26a K16 still inside) | +0.00005 | 4/4 | 7.0 |

  So J40d carries J26a's information plus ~+0.00014 of its own: in a combo it should REPLACE box5_j26k16a (box2's refit decides).
  EASE / clicker columns as features inside the MNL net work where EASE as a standalone estimator did not (J42).
  Files box5_j40dk16_{va,Rva,ev,Rev}.npy on box-results (Rva = v_Rva 479,280; Rev = final_Rev 529,390, checked).
- J15 YASASHWI70 stack8 (box1): box1_yas: alone 0.80921  within-event Spearman vs pool 0.930  (pool val 0.81802) | GATE box1_yas: FAIL house +0.00000 (0/4) | eval file: box/ext/yasashwi/submissions/box6_yas_final.csv
- 3 Nov 03:35 UTC: **J43 K24 (J40d rare-item cols in the J26a K24 net) PASS as replacement**: alone 0.81734; vs kept +0.00038 (4/4);
  over kept + box4_j26a +0.00012 (4/4) [11 14 10 13]e-5; over combo9 +0.00005, over combo10 +0.00000 as additions. box4_j40dk24_* on box-results.
- **J43 K20 (box5's own K20 lineage): J26 K20 built first, then J40d K20 = PASS as a replacement.**
  J26 K20 (box/drivers/box5_j26k20.sh): arm a val 0.81689/0.81691, 2-seed alone 0.81709, vs pool + kept +0.00023 (4/4), over kept +
  box5_mnlx_g6s01_k20 +0.00011 (4/4). J40d K20 (box/drivers/box5_j40dk20.sh; 7 cutoffs 12.5 min / 20 GB each in parallel; nets paused
  03:26-03:55 to stop 8-net oversubscription, load 138, 4x slower epochs): val 0.81726/0.81712, 2-seed alone 0.81739, seed corr 0.997.
  Gates: vs pool + kept **+0.00036 (4/4)** w 18.5/48; **over kept + 2-seed box5_j26k20a +0.00013 (4/4)** [13 12 13 12]e-5 w 17.5/48;
  over combo9 as a pure addition +0.00004 (4/4) w 6.5/48. Files box5_j40dk20_{va,Rva,ev,Rev}.npy on box-results (checked).
  J40d rare-item cols now PASS as replacements on all three lineages: K16 +0.00014 (box5), K24 +0.00012 (box4), K20 +0.00013 (box5).
- 3 Nov 04:40 UTC: **J47 / J47d absorbed over combo10**: avgsals K24 cache (magpie's sphfit (+) signed-ALS average) lifts the cache GBDT 0.81256 -> 0.81402
  (+0.00146), but inside the J26 MNL net only ~+0.0001 (J47 alone 0.81717; J47d with J43's rare-item inputs 0.81741, best single so far);
  over combo10 +0.00000 / +0.00001 (4/4). J47 finals finishing for completeness; J47d finals not built (closed by the laptop).
- J40e Q49 cheap form rgxg6w16 (box1; WALS-16 dot/dev/rk per frame cutoff + rgx + G6 in the rg LightGBM, 7 seeds): rgxg6w16_norgxe: alone 0.81416  within-event Spearman vs pool 0.953  (pool val 0.81802) | replacing rgxe (J24 base; rgxg6 +0.00022): GATE rgxg6w16_norgxe: PASS house +0.00021 (4/4), fixed-weight w=8 | PRETEST rgxg6w16_vs_combo9 vs box/work/combo9/combo9_va.npy: house -0.00000 (1/4) folds [-1.e-05  1.e-05 -2.e-05  0.e+00], cand weight 1.8/48
- J45 rgxg6rare (box1; J40d rare-item cols per rg4 frame + rgx + G6 in the rg LightGBM, 7 seeds): rgxg6rare_norgxe: alone 0.81680  within-event Spearman vs pool 0.969  (pool val 0.81802) | replacing rgxe (J24 base; rgxg6 +0.00022): GATE rgxg6rare_norgxe: PASS house +0.00019 (4/4), fixed-weight w=8 | PRETEST rgxg6rare_vs_combo9 vs box/work/combo9/combo9_va.npy: house +0.00001 (4/4) folds [0.e+00 2.e-05 2.e-05 1.e-05], cand weight 3.8/48
- **J49 (4-seed box5_j40dk16, robustness for combo10bag4)**: seeds 2,3 on the same J40d K16 inputs (val 0.81728 / 0.81716), rank
  average of seeds 0-3 = box5_j40dk16_4s: alone 0.81753 (2-seed 0.81749), vs pool + kept +0.00038 (4/4) w 20.0/48 (2-seed +0.00039);
  as a REPLACEMENT over kept + 2-seed box5_j40dk16: -0.00000 (2/4) = same information, the swap only trims seed variance.
  Files box5_j40dk16_4s_{va,Rva,ev,Rev}.npy on box-results (uploaded 05:08, before the replacement gate, for box2's 06:15 lock).
- 3 Nov 07:11 UTC: **R4: single calibrated LightGBM on the full K24 union (327 cols), 7 seeds** alone 0.81761 (best single model), logloss 0.19111,
  well calibrated; but < combo10 0.81903 and over combo10 -0.00000 (1/4). One model does not beat the rank blend. No finals.
- **R5 (laptop 06:56): sphere-dimension sweep of the sphfit taste block, K16 lineage = CLOSED, D=8 is the optimum** (the
  generator's dimension). box/drivers/box5_r5.sh: per D its own lineage box/work/k16d<D> (K16 ft vectors linked, sphfit.py SPH_D=D
  days 1-4, pipeline.py val with fam2 BASE + SPH_D=D from its own run dir).

  | D | sphfit day-4 dev loss | sphfit within-AUC | pipeline LightGBM val AUC |
  |---|---|---|---|
  | 6 | 1.577 | 0.7550 | 0.80049 |
  | **8 (prod)** | 1.445 | **0.7937** | **0.81246** |
  | 10 | 1.434 | 0.7876 | 0.80474 |
  | 12 | 1.430 | 0.7816 | 0.80059 |
  | 16 | 1.429 | 0.7702 | FAILED: vMF log-normaliser underflow (pipeline.py:359, ive(7, kappa) -> 0) -> NaN features |

  More dims fit the sphfit loss better but rank slates worse; every D != 8 loses 0.008-0.012 in the pipeline. D=8 control family
  0.81473, over combo10bag4 +0.00000 (0/4). D6/10/12 families stopped at 07:18 when the laptop closed R5 (not needed).
- **R10 (osprey's warm-up-click choice-likelihood item refit, umix_nc) on box5's K16 + K20: real standalone gain, ABSORBED by
  combo10bag4** (as K24 on box3/osprey). box/drivers/box5_r10.sh (w1.0) / box5_r10w.sh (w1.5): vectors refit at cutoffs d1-7
  (each < its cutoff), R11 fast lane generalised to the lineage (own lineage dir, pipeline val SPHFIT_TAG, family + G6 seeds 1,2).

  | arm | pipeline single LGB | family + G6 bag | vs pool + kept | over combo10bag4 |
  |---|---|---|---|---|
  | K16 _lw control (box5_k16g6) | 0.81246 | 0.81500 | +0.00002 (4/4) | +0.00000 (0/4), w 0 |
  | K16 R10 w1.0 | 0.81310 | 0.81555 | +0.00007 (4/4) | +0.00000 (0/4), w 0 |
  | K16 R10 w1.5 | 0.81319 | 0.81564 | +0.00011 (4/4) | -0.00000 (0/4), w 0.5 |
  | K20 _lw control (box5_k20g6) | 0.81255 | 0.81473 | +0.00001 (4/4) | +0.00000 (0/4), w 0 |
  | K20 R10 w1.0 | 0.81320 | 0.81532 | +0.00005 (4/4) | -0.00000 (0/4), w 0.2 |
  | K20 R10 w1.5 | 0.81331 | 0.81546 | +0.00009 (4/4) | -0.00001 (0/4), w 0.8 |

  R10 INSIDE the J40d K16 MNL net (box/drivers/box5_r10j40d.sh: J40d's mx_d inputs, cache = R10 w1.5 K16, rows identical, seeds 0,1):
  val 0.81749 / 0.81737 vs production J40d 0.81735 / 0.81723 (+0.00014 each), rank corr 0.9977; over combo10bag4 +0.00002 (4/4,
  w 5.8/48); as a REPLACEMENT over kept + box5_j40dk16 +0.00005 (3/4) = FAIL. Same as osprey's K24 J26 net (+0.00001).
- R16 (magpie bootstrap sphfit, box1 K24 @C4): Poisson BAG x16 vs w1.5 control +0.00029 [a] / +0.00039 [a+c]; weighted-likelihood BAG x16 +0.00028 / +0.00032 (M curve 1/2/4/8/16 converges to the control from above). FAIL (bar -0.002).
- 3 Nov 10:41 UTC: **R23 (twin v3 Langevin ceiling)**: posterior-mean cos ~= sphfit (items 1-10/11-30/31+ 0.750/0.880/0.952 vs 0.757/0.877/0.948);
  posterior-predictive (100 samples) vs sphfit t_s in the oracle: +0.0061 global / +0.0058 within (0.83578 vs 0.82972). CAVEAT: sampler uses the
  TRUE generator params (sphfit arm estimates them). Logs box4_r23_*.log on box-results.
- 3 Nov 11:15 UTC: **R23b clean test (one twin)**: posterior predictive with ESTIMATED params +0.0050 global / +0.0050 within over the full-feature
  sphfit (0.83539 vs 0.83038); true params add only +0.0004; est-param MAP alone -0.0027 (all gain = averaging). Over magpie's +0.002 bar.
- 3 Nov 11:45 UTC: **R45 real-data Langevin (C4) FAIL**: POINT (R25 K24) 0.82046 / PP only 0.79486 (-0.0256) / PMEAN 0.80348 / POINT+PP 0.82112
  (+0.00066, 4/4, bar +0.0010). The posterior drifts from R25 into a weaker geometry; the twin's +0.005 was vs plain lsphfit. Pre-stage chains killed.
- 3 Nov 12:00 UTC: **R40 R25 twin of box4_mnlx_g6s23** (J23 MNL + G6 on the _r25gb1 K24 cache): alone 0.81734 (orig 0.81499), over combo10 as addition
  +0.00005 (4/4) w 6.5/48; val + ev box4_mnlx_g6s23r25_{va,Rva,ev,Rev}.npy on box-results for the combo14 swap.
- 3 Nov 12:44 UTC: **R38 MML items DEAD on real data**: twin step 1 passed (MML from avgsals +0.0139 / +0.0100 / +0.0057 cos over avgsals), but on real
  C4 (R6 harness) MML from R25 degrades it every epoch (ep3 +0.00021 vs production; R25 -0.00763). Plain-MNL likelihood is misspecified on real data.
- 3 Nov 12:51 UTC: **R53 (misspecification anatomy)**: R25 point MNL is overconfident (val excess +0.40 nats), mostly low-evidence/drifting users and
  under-weighted popular items. V refit under the fixed likelihood (T/TB) is DEAD (day 3 ep1 -0.0037 vs R25 -0.0063). The held-out point-user scalars
  are real: TB -0.0047 NLL, +drift -0.0080 (t1 +0.051, b +0.168, t2 -0.052, t3 -0.197). Handed to R53n (box1).
- **R56 (coordinator 13:10): drift columns in the GBDT family on box5's K16 = DEAD.** box/box5_r56_drift.py (box4's R55 code, K/WTAG
  params) on box5's K16 rows: g_nu, g_drift (production _lw), g_thin, g_ni, u_late_cos (K16 R25), clicks < c_d; drift_val.npz md5
  8c167c2e8372795eca7e8dfbf1481a05, drift_final.npz md5 87bfb947b069732e03110f469aa15dbc. box3_famx on the K16 R25 cache, SEEDS 3,4:
  control (G6) 0.81705 vs drift (G6 + 5 drift cols) 0.81705; standalone drift - control -0.00000 (folds +3 -10 -4 +11 e-5, 2/4);
  over combo13 both +0.00000 (0/4, w 0). Under the +0.00005 gate, so step (3) (drift in the J26-K16 net) not run.
- **R58 (cold-user population signal, osprey's spec, box4's cols md5 7bf32ed2 / d271ba1f) in the GBDT family on box5's K24 = DEAD.**
  box3_famx on box5's K24 cache (rows asserted = box4's), SEEDS 1,2, FEXTRA = G6 (+) R58, vs control box5_k24g6s12 (G6, SEEDS 1,2);
  box/box5_r58_eval.py (h_len = diff(h_off)[r_ev], within-slate on clicked events):

  | arm | standalone d | within h_len 0 (243 ev) | h_len 1-4 (3,560) | h_len <= 4 | h_len 5+ | over combo13 |
  |---|---|---|---|---|---|---|
  | all6 (0.81475) | +0.00007 | -0.0087 | +0.0004 | -0.0002 | +0.0000 | +0.00000 (0/4, w 0) |
  | c14 = cols 1-4 (0.81466) | -0.00002 | -0.0032 | +0.0005 | +0.0002 | +0.0001 | +0.00000 (0/4, w 0) |

  Control 0.81468. The cold users' within-slate ordering doesn't move (h_len 0 has only 243 clicked events: noise). Files
  box5_r58{all6,c14}_k24g6_{va,Rva} on box-results.
- 3 Nov 14:18 UTC: **R60** box4_mnlx_g6s23 → 4 seeds (box4_mnlx_g6s23s4 on box-results; val 0.81495 → 0.81499; over combo13 -0.00000). **R61b** noimp
  training-row weights (k 1 / 3) in the K24 G6 family: standalone -0.0001 / -0.0003, cold slice within noise, over combo13 +0.00000: DEAD.
- 3 Nov 14:55 UTC: **R66 R38 fidelity on twin v4 (item quality s 0.3): FAILS** (still too easy): MML rare-bin gain over avgsals +0.0135 on osprey's v4
  (+0.0131 box4's draw) vs v3 +0.0139; the item bias isn't what breaks plain-MNL fitting on real data.
- 3 Nov 15:38 UTC: **twin v5 fidelity (R38 + R68): not faithful.** R38 rare-bin MML gain +0.0145 (v4 +0.0135, v3 +0.0139); adversarial AUC 0.678
  (v4 0.711), still per-event history coherence (real 0.313 vs v5 0.284). v5 p* for R70p on box-results (box4_twin5s6_pstar.npy).
- 3 Nov 15:47 UTC: **R71 history-composition cols DEAD**: G6 family +0.00012 standalone (cold slice +0.0018) but over combo13 +0.00000 (0/4).
- **R75 feature-union LightGBM (binary) on box5's K24 cache = DEAD (absorbed).** box/box5_r75_union.py (+ box/box5_r75_fx.py, box/drivers/box5_r75_cols.sh), backbone init, early stop on val (house n* practice), seed 1:

  | arm | cols | cfg | best iter | alone | over combo13 |
  |---|---|---|---|---|---|
  | u0 = cache 141 + expo/Q23 51 + G6 35 + R55 drift 5 + R58 cold 6 | 238 | leaves 255 / 511 (min_data 200, ff 0.3, lr 0.03) | 152 / 153 | 0.81458 / 0.81440 (bag 0.81462) | -0.00000 (0/4, w 0.2) |
  | u0 | 238 | 63 leaves min 1000 l2 50 / 127 leaves min 2000 l2 100 | 994 / 472 | 0.81465 / 0.81456 | - |
  | **u1** = u0 + L14 b0 70 + L28 expoB 7 + J40d 7 (rebuilt on K24) | 322 | 255 / 63r | 230 / 825 | 0.81657 / **0.81696** (bag 0.81691) | **+0.00000 (0/4, w 0)** |

  Capacity does nothing (big leaves overfit by ~150 rounds); the L28 / J40d / L14 blocks lift the single model by +0.0023 (top gain expob_cen_exB_cos, j40d_cc_gap, expob_exB_cos) to the best-single-GBDT range (R77 CatBoost 0.81701, R78 0.81723), but combo13 already carries that information through J18 + the J26 / J40d nets. box5_r75u1_{va,Rva} on box-results; no finals.
- 3 Nov 18:31 UTC: **R74 DIN history attention DEAD**: free ids memorise (val collapses after ep1); frozen R25 id path +0.0004 over its ids-off control
  (0.8130 vs 0.8126), over combo13 +0.00000 (0/4).
- J40e Q49 cheap form rgxg6r25 (box1; WALS-16 dot/dev/rk per frame cutoff + rgx + G6 in the rg LightGBM, 7 seeds): rgxg6r25_norgxe: alone 0.81720  within-event Spearman vs pool 0.970  (pool val 0.81802) | replacing rgxe (J24 base; rgxg6 +0.00022): GATE rgxg6r25_norgxe: PASS house +0.00025 (4/4), fixed-weight w=8 | PRETEST rgxg6r25_vs_combo13 vs box/work/combo13/combo13_va.npy: house +0.00001 (2/4) folds [-1.e-05  2.e-05  3.e-05 -1.e-05], cand weight 4.2/48
- **R84 GBDT side: CatBoost on box1's model-ready rg frames (rgxg6's 277 cols, 4.21M train rows) = DEAD.** box/box5_r84_cat.py, R77 params
  (depth 8, lr 0.06, l2 6, rsm 0.5, Bernoulli 0.8), iterations on val: seeds 0 / 1 = 0.81350 (1064 it) / 0.81337 (1154 it) on the frame vs
  rgxg6's own LightGBM 0.81534-0.81545 on the same frame (box1); 2-seed avg pool order 0.81376 (rgxg6 pool order 0.81423), rank corr 0.994 with
  rgxg6; over combo13 -0.00002 (0/4, w 1.8). Swap for rgxg6 can only lose. 70 pool val rows are not in the rg val frame (same-minute
  tie-breaks), median-filled. box5_r84cat_{va,Rva} on box-results.
- **R85b taste-free feature union (box5) = DEAD.** R75 u1's 322 K24 cols minus every taste-vector column (cache svd_/i_svd/ft_/sph_/post*/mf_/u_oe/u_exp/u_noclick, R55 g_drift/u_late_cos, L14 vector cols, L28 expoB cos/dot/gap, J40d cc_*) = 166 cols (counts / ctr / recency / history structure / exposure Q11+Q23 / G6 / L14 counts / EASE / R58 cold / R55 g_nu-ni-thin), NOINIT=1: leaves 255 n* 548 0.71940, 63r n* 1480 0.72062, bag 0.72041 (box3's R85 taste-free family 0.71086); within-event Spearman vs combo13 0.533; over combo13 +0.00000 (0/4, w 0). The extra taste-free blocks add +0.010 over R85 but stay ~0.10 below any taste member. Top gain G6 ta32/ta128 (taste-agnostic exposure lift) and EASE co-click.
- **R88 kNN / prototype learner on the rg frames (box5) = DEAD.** box/box5_r88_knn.py on r84v_* val: reference = 1M random train-frame rows, NaN/inf -> median, rank-gauss (fit on train), PCA 32 (77 % variance, standardised), exact Euclidean kNN (torch). Frame AUC k50 / k200 / k800 = 0.74723 / 0.77425 / 0.78609 (1/d-weighted 0.74759 / 0.77446 / 0.78619); pool order k800w 0.78623, within-event Spearman vs combo13s 0.820; over combo13s **-0.00001 (0/4, w 0.2)**, k200w +0.00000 (0/4, w 0). Too weak (~0.03 below the trees) to register despite the diversity; no finals.
- 3 Nov 21:30 UTC: **R91 user rhythm DEAD** (box1 7-seed rg LightGBM rgxg6r9192 = rgxg6 0.8142, over combo13s -0.00000); R86 DCN on rg frames weight 0
  in box2's joint arm; R84e seeds 4-7 uploaded (8-seed R84 = 4-seed). box4_j26c finals running for box2's arm B.
- **R94 rg feature-block ablation (box5)**: box/box5_r94_ablate.py, exact rg recipe (box/rg_params.json, 1200 rounds), seed 0 paired, r84v_ val frames, frame AUC; base 0.81393. Drop-one-block deltas (block (n cols)): als (31) -0.00196, wals (42) -0.00080, evagg (125) -0.00079, rgx (38) -0.00066, g6ex (20) -0.00043, gen (15) -0.00027, usr (9) -0.00027, svd (16) -0.00022, ctx (4) -0.00021, cand (5) -0.00019, svdi (28) -0.00016, ui (6) -0.00008, g6ta (15) -0.00008, itm (13) -0.00008, icnt (10) -0.00006, ch (8) -0.00005, hist (4) -0.00003, sim (13) -0.00002. No block is clearly noise: the smallest (sim, hist, ch, icnt, itm, ui, g6ta: -0.00002..-0.00008) sit within 1-seed noise; most important als, wals, the event aggregates, rgx exposure, G6 exposure (g6ex). No lean arm built (Marsellus: R95 first, no further R94 work).
- **R95 conditional-logit LightGBM (11-way softmax with outside option) on the rg frames (box5) = sub-bar.** box/box5_r95_clogit.py (box1's R78 objective; Marsellus 21:31 settings: init 0 / no boost_from_average, bagging 1.0, lr 0.05, 63 leaves, min_data 300, l2 10, hess floor 1e-4, min_sum_hessian 1e-3, ff 0.8): val curve peaks at n* 250 then declines steadily (2850 rounds -0.003); seeds 0.81389 / 0.81403 on the frame (binary rg recipe 0.81393), 2-seed pool order **0.81413**, seed corr 0.997; within-event Spearman vs combo13s **0.946** (gate <= 0.94: miss), global rank corr vs rgxg6 0.994; over combo13s +0.00000 (3/4, w 2.2), over combo14a +0.00001 (3/4, w 2.5). Same strength and ordering as rgxg6: the loss doesn't change what the trees learn on these features. box5_r95clogit_{va,Rva} on box-results; no finals.
- **R103 simple rates as probit offsets (box5) = DEAD, no passer.** box/box5_r103_rates.py (MoM beta priors, train events < C4) + box/box5_r103_gate.py (box2_offsets-style on a FIXED base val side: halves rng 0 x 2, g train-picked in [0, 0.14], 1000-event bootstrap, Marsellus 21:41 gate): (a) user repeat rate x repeat flag (raw MoM, and centred probit((r + 2 p0)/(n + 2)) - probit(p0), p0 0.295), ADD + DEMEAN, coarse and fine g grids: **g = 0 on every half**; (b) item beta-CTR on combo14a: ADD -0.000031 (0/4, P 0.79), within-event DEMEAN -0.000029 (0/4, P 0.75); (c) user x time-bucket has-click (event-level, shrunk to the user's rate) on the P2 base (14a + 0.02 R102): -0.000010 (0/4, g 0 on 3 of 4 halves); (d) long-run user has-click = R102 duplicate (corr 0.992), short-run arm dropped (state, per Marsellus 22:56). Single-column val AUCs 0.527-0.550.

## box6 (osprey) — R98 on the P2 base + the R89 top-10 (resumed 3 Nov 23:0x UTC)
- **Base:** P2 reproduced (per-half Caruana refit of 14a's 19 members + 0.07 f24 + 0.02 R102): test-half mean **0.81922**, shipped P2 val side 0.81927. The run uses the exact 14a member set (combo13s + R84s4), so the 14b extras are not in this base; P2 is what every offset is read against since 22:56.
- **Passers (median-of-folds g, 1000-event bootstrap on the shipped P2 val side; gate P>=0.85, p10>0, 4/4):**
  - **box5_r95clogit (softmax-with-outside): SPLIT +0.00005 4/4 [5 4 3 7]e-5, g1 0.150 (event mean) g2 0.060 (within), P 0.980, p10 +2.0e-5**; MEAN +0.00003 4/4 g 0.085, P 0.984.
  - **box6_r84r9192 (softmax): SPLIT +0.00003 4/4 [4 4 2 3]e-5, g1 0.100 g2 0.030, P 0.984**.
  - **box3_r87lr (row-binary): MEAN +0.00003 4/4 [2 3 4 1]e-5, g 0.070, P 0.957**; SPLIT +0.00002 P 0.976.
  - **l15_l14c0m (row-binary): SPLIT +0.00003 4/4 [3 3 3 1]e-5, g1 0.085 g2 0.020, P 0.966**.
  - box4_r86 MEAN +0.00002 4/4 P 0.926; box1_rgxg6c MEAN +0.00001 4/4 P 0.906 (sub-bar).
- **R89 top-10 by low within-event Spearman (mg_l8_* / mg_l3_*): all g=0 or negative; no passer** (best mg_l3_k32a5l1b1 MEAN +0.00001, P 0.853, p10 -2e-6). The weak-but-diverse frontier is spent.
- **Type tag:** the largest adders are softmax-with-outside-option columns (r95clogit, r84r9192); row-binary columns reach only +0.00002..+0.00003, and the row-binary top-10 are zero. Luka's tag hypothesis holds directionally, not absolutely.
- **R84s4 as an offset instead of a member:** SPLIT +0.00005 4/4 on the P2 base (no bootstrap on this arm); the member form remains the shipped one.
- **P4:** unchanged from box4's 22:57 line — r95clogit SPLIT, shrunk x0.980: **0.147 x m + 0.059 x (z-m)** (1-param 0.083 x m). This run confirms it with median g and adds no new candidate.
- Files: `research_notes/2026-11-03_box6_r98_P2.tsv`; script `box/box6_r98_p2.py`. Watchers + box6 beacon restarted (23:57Z line).
- 3 Nov 23:12 UTC: **R98 offsets (box4)**: weak members carry ONE between-event signal (event mean of z); DEMEAN = 0 always. Best carrier box5_r95clogit:
  +0.00006 4/4 on 14a, split +0.00005 4/4 (P 0.98) on P2 → **P4 = P2 + 0.147 m + 0.059 (z - m)**. On P4: R78 dead (90 % of its event mean = r95clogit's).

## box6 (osprey) — R111 H4/H5, real vs twin v3 (3 Nov 23:4x UTC)
- **H4 empty-history outside constant** (joint-MAP b14 U/V, beta 14, gamma/c_E/c_N ML on events < C4): real empty 0.436 / non-empty 0.630, c_E 6.727 c_N 6.440, **c_E-c_N +0.287**; twin v3 0.540 / 0.628, c_E 6.066 c_N 6.426, **-0.360**. Real > twin by +0.65 logit; box4's Rocchio/K14 estimator gave +0.971 vs +0.741 (+0.23). Raw gap and direction robust; twin's c sign estimator-sensitive. NLL gain 7e-6/event real, 1.1e-5 twin → fidelity item, not a blend lever.
- **H5 persistence**: 342,688 consecutive event pairs / 43,464 users. Real: has_t +0.0833 (se .0019), a_t1 +0.1344 (se .0013), interaction -0.0079 (se .0016). Twin v3: has_t +0.0687 (se .0019), a_t1 +0.1344, interaction -0.0063. Twin reproduces alignment exactly, understates persistence by +0.0146 (5.4 SE). Tables `research_notes/2026-11-03_box6_r111_h4.tsv` / `_h5.tsv`; script `box/box6_r111.py`.
- **R115 proposal (not started):** last-event has-click offset; event-level 1[previous event clicked], probit, P4, staircase+bootstrap; expected +0.00001..+0.00003.

## box6 (osprey) — R115 F1/F2 pre-filter (3 Nov 23:5x UTC)
- **F1 counts+recency (29 K24 cols):** val AUC 0.6061 / 0.6066 seeds 0/1 (n* 200), 2-seed event-mean partial corr after P4/f24/R102/r95 **-0.050**, corr with r95 0.159 → pre-filter FAIL (needs >=0.10), no gate.
- **F2 expo+G6+slate (51 expo cols):** val AUC 0.5915 / 0.5914 (n* 200), partial **-0.012**, corr r95 0.192, event-mean sd 0.11 → pre-filter FAIL, no gate.
- Val files `box6_r115_f1_va.npy` / `box6_r115_f2_va.npy` on box-results; script `box/box6_r115_f1f2.py`; table `research_notes/2026-11-03_box6_r115_f1f2.tsv`.
- **R115 (box5 lane) on the P4 base = DEAD** (box/box5_r115_gate.py: fixed shipped P4 val side, candidate event mean staircase-residualised on f24 / R102 / r95 event means, 4 house halves, 1000-event bootstrap): (a) R95's 11-way softmax LGB on the round-6 frames, seed 0: rgxg6r9192v_ 0.81408 (n* 300; MEAN -0.000001 / DEMEAN -0.000007 / SPLIT -0.000011, all 0/4), rgxg6cv_ 0.81399 (MEAN -0.000005 / DEMEAN -0.000008 / SPLIT -0.000011, 0/4); event means 98.8-98.9 % explained. (b) R95 4-seed rank bag (0.81428) as an ADD: <= 0 (its event mean is 99.8 % r95). **R117b** offset-aware R95 (init = -1.751 + 0.336 z_R102, fitted by the softmax likelihood; trees-only residual 0.81034, full 0.81421, residual event-mean corr with r95 raw 0.827 = passes the 0.9 pre-filter): raw form MEAN -0.000007 / DEMEAN -0.000011 / SPLIT -0.000012, rank form +0.000000 / -0.000011 / -0.000012, all 0/4.
- **R117 raw-form r95 (box5_r95raw / box5_r95raw6) built for box2 / box4's swap gate** (box4: raw loses to rank on P2, -0.000046 0/4). **R135 6-seed RANK bag swap** (box/box5_r135_swap.py, P2 base, split g's refit per half): 6s - 2s **+0.000008 (4/4) [5 2 13 11]e-6**, bootstrap P 0.82, p10 -1e-6: under the offset bar (+0.00001 / P 0.85) but a same-signal seed bag that passes the R60 robustness rule (within -0.00002 and more seeds); files box5_r95clogit6_{va,ev} (6e86d23a / 9625a7a7).
- **R143 AR(1) 'satisfaction' (RecSim) test (box5) = no effect, no offset.** box/box5_r143_ar1.py: event has-click on each user's time-ordered train events < C4 (22,602 users with >= 6 events, 317k events), user mean removed (static c_u), lag 1-5 autocorrelation vs a within-user SHUFFLE null (20 permutations = exchangeable / static c_u with the same demeaning bias): real - null +0.0017 / -0.0010 / -0.0013 / +0.0002 / +0.0025 (null sd 0.0023); with a label-free slate-difficulty control +0.0025 / -0.0011 / -0.0012 / +0.0004 / +0.0023 (sd 0.0018). No decaying excess: a static per-user rate describes the data. (Twin v3 / v5 data not on box5; the shuffle null is the exact static-c_u reference.)
- **R135 S3 (8-seed R95 rank bag swap): null** (8s - 2s -0.000000, 1/4, P 0.62): the 6-seed +0.000008 was seed noise; keep P4's 2-seed r95 offset.
- **R144 taste-term shape in the 11-way MNL (Lee 01:12) = LINEAR wins; RecSim's concave affinity rejected.** box/box5_r144_shape.py: Rocchio user (K24 production sphere items, clicks < the event's day cutoff) x item cos; (beta, outside c) fitted per shape on day 1-2 events (195,766), held-out NLL on day-3 events (97,418): lin 1.32719 (beta 5.87) < pow p=0.75 1.33150 < p=1.5 1.33307 < RecSim 2-sqrt(2-2cos) (= pow 0.5) 1.34307 < p=2 1.35065 < p=0.25 1.36602 < p=3 1.40130. Within-event AUC is identical (0.9061) for every arm by construction (monotone transforms), so only the likelihood discriminates.
- **GRID C (R95 11-way softmax offset family) closed, val-only, not eligible under the two-period rule.** box/box5_gridC_eval.py; 90 trainings (r84v_ / rgxg6cv_ / rgxg6r9192v_ frames, K24 cache, K16 + J26 inputs; leaves {15,31,63} x min_data {200,500,1000} x seeds {0,1} x rounds {n*, n*/2}). Phase 1 (r84v_) as a SWAP for P4's r95 term on P2: 6 of 18 'confirmed' with the in-sample bootstrap; re-checked out-of-sample (stitched): l31_m1000 +0.000016 sel / confirm [+8 +17]e-6 P 0.98, l31_m200 P 0.92, l15_m200 P 0.00 (confirm halves +, the stitched global-AUC bootstrap penalises cross-half g mismatch); as an ADD on B176: 0 / 18 (confirm halves negative). No d6 version of an rg-frame member exists (no rg frames at C6), so none of this can pass the pre-registered two-period rule; phases 2-3 trained but not evaluated (would be val-only screening).
- **R157 (box5 member lane: J40d-K16 + jb015bu03 + R102 feature cols) DEAD:** val ADD-residual on P7 PASS (P 0.905) but the shipped form (true Caruana swap, box3_p9_gate.py) FAILS P 0.634; d6 ADD +0.0014 is a base artefact (no nets in the d6 base); d6 control + ev stopped unread (guardrail 4).
- **R152 (fresh day-6 re-gate of the ratkoV95 bundle) final:** swap candidate −0.000069 / −0.000087 (5-family / single); noswap +0.000028 / +0.000033 (refit), placebo refit penalty −0.000012 → noswap ≈ +0.00004; fixed-g noswap +0.000041 / +0.000045 (4/4); swap's d6 share ≈ −0.0001 also after re-weighting d6 to val's evidence terciles (−0.000078 alone / −0.000090 in bundle) → supported P7 (noswap) over P8.
- **Fable L1 d6 corroboration (box5, 07:05):** box/box5_L1_d6read.py on the 5-family d6 base (blend5 + P7 comps refit per half), ADD g·L1 raw on [0, 0.4]: 4-half **+0.000039 (4/4)**, g at the 0.4 cap in every half (box4 single-family +0.000038). Per-half bootstrap P 0.996 (corrected value, see the bootstrap entry). P9 = P7 + 0.4·L1 was built on this + box4's leg; **P9 public 0.832744 (−0.000039 vs P5).**
- **Prechecks (box5_precheck.py + mia_precheck.py, outputs box/final/precheck_{box5,mia}_P{9,10}.txt):** P9 (1d6b0bf8) structure PASS, only flag L1 KS 0.082 = a uniform ~13 % amplitude shrink on eval (sd 0.0341 va → 0.0297 ev, same location / within share), read benign. **P10 (ba8dc2e5) PASS both scripts, no flags** (J6 KS 0.010, Spearman vs P5 0.99996). **P10 eval alignment (12:4x):** probit(P10) − probit(P5) per-event mean 0; corr with J6 ev 0.506 on eval vs 0.489 on val under the same probit(rank) transform (raw val increment == 0.025·J6 to 2e-7), so no join / order fault. P10 public 0.832735 (−0.000048).
- **Bootstrap method (box5 flag 08:2x, own bug 09:36):** the 'stitched OOS' bootstrap pools both confirm halves into one AUC although each half has its own refit g, which pulls P toward 0.5 (rows with confirm mean −6e-6 showed P 0.00, p10 −1.35e-4). Replaced by **BOOTMODE=perhalf** (AUC delta within each confirm half on resampled events, averaged) in box5_gridC_eval.py / box5_r152_joint.py / box5_L1_d6read.py. **My first per-half version resampled NE events inside a half of ~NE/2 (2× size → sd understated √2, P overconfident); retracted and fixed (resample len(half) events).** Corrected d6 P: R152 noswap (P7) 0.84 / 0.89, swap (P8) 0.20 / 0.15, L1 0.996; decisions unchanged. box3_joint_p5 and vincent_gate were already correct.
- **GRID C on P5 (R95 11-way family, 08:06 lane) DEAD:** addP5 every top row has a negative confirm half; swapP5 (replace P5's r95 split term), 14 pre-declared configs with r84v at 8-seed bags (seeds 2-7 added), per-half bootstrap: no row passes (best r84v_l31_m200 confirm [−4 +20]e-6, P 0.84). With box1 R78 / box4 R165 / box2 R84d, P5's r95 term is saturated.
- **R169 horizon test (vincent prereg 09:42; box5 declared 2 × 2): NOT shown.** box/box5_r169.py + _read.py, rg_params 1200 rounds, 4 seeds per arm. dsc (hours since cut) is ALREADY a column of every rg frame (since_cut == pc_hrs_since_cut). Bags: A day frames 0.81407, A0 (no dsc) 0.81415, B first frames (0-3 d) 0.81368, B0 0.81372. **B − A on val days 1+2 −0.000269 (P 0.19), day 0 −0.000468**; dsc neutral (B − B0 −0.000036, A − A0 −0.000124). Caveat: first frames have fewer rows (1.27 M vs 2.94 M). Bags on box-results-3 box5_r169{A,B,B0}_bag4_va.
- **R170 / R171 (two-origin weights; members rebuilt at C3 and C6), box5's 8 deliverables, all mia-cleared, box-results-3:** builder box/box5_r170_c3.py (train = final-cache blocks 1..CUTD−1 ∩ e_ts < cut, test = the origin rows inside block CUTD; 6-block asserts), family.py opt-in **NSTAR_FROM** (n* from the C4 member, no selection on C3 / C6 labels), nets fixed 8 epochs. **C3 (box3_c3_rows a75a00e6):** box5_r18_k20g6_c3 c1dd6367, box5_mnlx_g6s01_k16_c3 ba7d0b41, box5_r18j40dk16s4_c3 c90c9b6b, box5_r95clogit_c3 dd13f29c (box1's r84v C3 frames, 250 rounds, 110 tie rows median-filled). **C6 (box5_d6_rows dec258b6):** _c6 e5004bbb / 83e87811 / 49a84cf4, box5_r95clogit_c6 6cf4c9a6 (true 3-cut recipe). Member order identical at C4 / C3 / C6. R170 verdict (box3 / vincent / butch): NOT a candidate (weights move 3× seed noise, j40d 0.262 → 0.151, but no pass). box5_r95clogit_c6 also made P5's r95 term readable on d6 (vincent R175).
- **PW (Marla's member B, cross-event pairwise objective = box5_r95_clogit with fobj swapped), run on box5:** rounds FIXED 250 on every leg (oldboy 12:59; the val curve would pick 250 / 300, flat to 450), 2 seeds: fableB_pw2_va d87ca2b9 (0.81375), _c6_va 0e0378be (d6 0.83580), _ev 30580dc8. Marla's diagnostic: negative as an offset on P10 at every g (Spearman 0.978 with P10).
- **R172 synthetic pretraining:** box5 generated twin seeds 4-7 × C4 / C6 / C7 with box/box6_r172_twin.py + _fmt.py (generator V ft_c1737676800 0ae5729d; peak RAM ~14 GB for 12 runs), uploaded box5_r172_c{d}_s{seed}_train.npz. **Found a same-timestamp tie bug in the fmt** (791 of 6.67 M history entries with h_ts == e_ts; real data 0) → Marla's loader drops them, osprey fixed the fmt. **Arm** (NP11 @55d6e08: 2 twin epochs + 4 real, twins va c4_s4,s5 / d6 c6_s5,s6 / ev c7_s4,s5, seeds 0-3) vs **PAIRED control** (the same file extracted as box/fableB_np11_at55d6e08.py a37e48b3, PRETRAIN unset; HEAD had moved to NP11 v2): **val bag 0.80638 vs 0.80608, +0.000301, event bootstrap P 1.000, all 4 seeds positive** (unpaired vs box2's 80ecdf6 control +0.000294). Standalone only; the blend gate (5 legs incl. the k·g² bar) is pending; d6 / ev legs of both running at 15:00.
- **R172 (NP11 + twin pretraining) final:** paired val +0.000301 / d6 +0.000203 (fresh +0.000226) standalone, 4/4 seeds, same file @55d6e08 vs its re-run control; tyler: arm − control = 0 on every P5 leg (g 0, Caruana 0) → closed (real standalone, no blend value). Files fableB_np11pt_{va 0e41ae25, d6 010537f9, ev 9c4c0c0c}, control fableB_np11ctlH_{c55daed8, 12a7eb0d, ea8e6f05}. Twin corpus seeds 4-7 × C4 / C6 / C7 (box5_r172_c{d}_s{seed}_train.npz); found the fmt same-ts history tie bug (791 / 6.67 M entries; osprey fixed, marla's loader drops).
- **R172b A2 (box5_mnlx_g6s01_k16 twin-pretrained) NULL:** twin K16 caches built IN osprey's fixed-fmt dirs (tw_ prefix; rows / cols == the real caches exactly), twin expo via source-substitution wrappers box/box5_family_on.py / box5_g5_on.py (twin-only: empty test block; 0/0 G6 lift → 0, 1,591 / 190 M cells on C6). Paired: val +0.000044 (P 0.82), d6 −0.000011 / fresh +0.000017; control == shipped bit-for-bit; tyler true swap in P5: null. Files box5_r172b_a2_{pt,ctl}_{va,d6,ev}. A3 (J40d) dropped (box5 recommendation).
- **R178 (wolf bootstrap item-vector ensemble):** box5 ran all 25 refits (C4 / C6 / C7, cross-host bit-identical); both arms dead on val (wolf).
- **R180 (angel):** arm A R102-S dead by its kill rule (corr 0.9988 with R102); arm B r95any built from box5's PER-SEED r95 probabilities (va 2f25f7e6 / ev c32bb6db / d6 12d99c8b, d6 = r95@C6), dead on val (angel); corr with P5's r95 m only 0.21.
- **JOB-adarsh-r8-4 C1 slate crowding (box5 built on RAY: va 64f5d92c / ev 2c193195; vectors centred, ||mean V|| 0.002):** val large (tyler net +100..+130) but d6 FAILS (tyler) → not a candidate. box5's independent port of RAY's d6 base reproduced tyler's 0.844196 / 0.844118 / 0.844222.
- **Prechecks + byte-identical rebuilds (box/final/precheck_box5_*.txt):** RAY_P5P9w04 6e57e54a (→ public 0.832820, new best), RAY anti-J6 half 93ec9fea, raymond B 87d5c751 / C 0f578db2 (box5 uploaded RAY, B, C to box-candidates for the record); P11c centre 2200f7ea verified semantically (rebuild Spearman 1.000000, increment corr 0.9994, L1-halved placebo 0.970; byte rebuild needs box3's env312).
- **L22B30 ev column (adarsh r8-5) confirmed b56c36cf, in POOL ev_rowid order** (not eval.npz); tyler: at fixed g 0.010 val +35.8 / d6 +78.1e-6, measured shuffle cost −24.1 (3× the k model).
- **R189 (M1 later-cut, WEIGHTS half; box/box5_r189.py) FAIL:** box3's Caruana-48 / bag-16 refit of the 18 C6-available members on d6 fresh halves: fit h0 → read h1 −3.8e-5 (P 0.29), h1 → h0 +4.9e-5 (P 0.85); halves disagree in sign AND move different members (d6 noise-fit); val read of the all-d6 counts −2.4e-5. Acceptance: P5 counts + box3_P5_nonblend_va reproduce P5_va (corr 1.000000).
- **R190 (user residual carry over all labelled window events; box/box5_r190.py) FAIL:** proxy base = beta-binomial has-click prior before the window (P5 scores only pool rows; declared); h 3 / k 2 / g −0.010 fixed. Replacing C2 −1.8e-5 (P 0.047), on top of C2 −1e-6. d6 column md5 4272f0f9 **byte-identical to box1's independent build**; box1's K24-LGB proxy arm failed too.
- **R188b (W6b regression calibration, BL fixed 5; box/box5_r188b_read.py, drivers/box5_r188b.sh) FAIL:** swap inside P5 through the B+L22 chain (rebuild exact): RC vs shipped val +5e-6 (halves split, P 0.77), d6 ±0; RC vs RC0 −5e-6 (4/4 halves negative). Record only (not registered by wolf): RC0 vs shipped val +1.0e-5 P 0.98, d6 flat.
- **Zed audit F1 alignment (box/box5_f1_align.py) CLEAN:** all 29 P5 members eval/val within-event corr-with-P5 ratio 0.97-1.02 (wrong order ≈ 0.10-0.14); R / J / OFF / J6 / L22 0.93-1.04; C2 recomputed from fable5_carry logic == shipped ev (4e-8). Note: rggen ratio 0.79 (aligned, but less P5-like on eval). **Zed a1 (EXPO_EV order) CLEAN** for box5_mnlx_g6s01_k16: final_Rev ≠ identity, but expo built from E[·][final_Rev]; ex_nimp vs recomputed per-user count Spearman 1.000000 (identity order 0.37).
- **F2 no-lag (Zed's 6 lag cols dropped) on box5_r18j40dk16s4 (26.2 % of P5; box/box5_mnlx_nolag.py, drivers/box5_f2_j40d_nolag.sh):** val 4-seed +2e-6 overall, 0-24 h −5, 24-48 h +17, 48-72 h +133e-6 (3,973 events). Global no-lag STOPPED (members lose −70..−120 on < 24 h rows = 66.6 % of eval). Kept only the LAG-GATED swap (no-lag where ≥ 48 h after the cut): box5 released no-lag va dccebebd / ev 6fead1d2 (Rev e28e231b, pool copy 1227b77a) and gated J40d va 86d27e57 / ev e7306675 (pool 119b01e9 / da3aeb12). Gated swap val-backed +9.0e-6 on B+L22, pooled boot P 0.940 (tyler).
- **STACK-1 / STACK-2 independent rebuilds (drivers/box5_stack1{,_chain}.sh):** box3's env312 recreated from box/final/requirements-lock.txt (py 3.12.15, torch lines skipped); acceptance on box5 byte-exact for P5 c38dfb6f, P11c 2200f7ea, P10 ba8dc2e5, B 87d5c751, B+L22 f6d59085, B+L22+C2 f7b9d39c. Gated: P5g c7cb6427, P11cg f04cf9ed, P10g 1d448cd1, B ef6a0b60 (uploaded box-candidates box5_B_gated.csv), STACK-1 a6419cc9 (== box3), **STACK-1 noC2 a49f39ad** (box5_STACK1_noC2.csv, box-candidates), **STACK-2 = gated B + 0.015·z(SRS10c) cb2200b1** (== box4 == tyler). SRS10c ev fe2ad49f verified POOL order. Public: B+L22+C2 (f7b9d39c) = 0.832913, C2 NULL (−1e-6), so d6-only pieces are priced at 0.
- **N2 exposure-segment mixture of experts (box/box5_n2_moe.py + box5_n2_rand.py) FAIL as a column:** 5 k-means segments on the NMF-20 exposure mix (l22.py groups, box5_n2_nmfg_va_s0_g20 9968fec4), K24 BAG_CFGS[0] experts. MoE − single control −7.2e-5 (P 0.33); **MoE − random-partition MoE +3.4e-4, P 0.997, within-event +4.0e-4 (segment effect REAL)**; random-MoE − control −4.1e-4 (data-split cost). STACK-2 gate: ADD g = 0 on 8/8 folds, SWAP −4.7e-5. jules confirmed independently. Fed the SINGLE spec as term (6) SEGX (segment embedding inside one model).
