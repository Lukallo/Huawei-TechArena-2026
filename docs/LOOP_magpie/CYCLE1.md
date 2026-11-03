# CYCLE 1 (magpie-fresh-eyes, 3 Nov 2026 ~01:20 UTC): block x model cross-pollination matrix

Board: combo6 `box2_a2_combo6.csv` 0.832191 (team best), 15th 0.832601 (gap +0.00041 = ~4 public SEs). Honest val gains
carry at ~0.7-1.0x. Read-only: LOOP_CLAIMS (main), box/RESULTS + box/QUEUE (J1-J29) + box/gate_log.tsv + box/MESSAGES
(to 01:05 UTC) on claude-dev, research_notes (fable r3/r4, box3 resmine batches 1-16 + J29, box3 carry audit, magpie
error audit, box4 bombhunt/mixexpo), Adarsh's R5 QUEUE_A/RESULTS, local BIGSTEP / PANEL / AUDIT / RESULTS / QUEUE.
No compute, no git writes.

**Verdict in three lines.** Of the ~60 block x model cells, every cell involving the exposure block, G6, L1/L14 or the
Russ-YANG columns is DONE, DEAD or RUNNING (J24/J25/J27 claimed tonight; J26c open). The one block that has never been
inside ANY model is Nihal's A2 joint-MAP taste score (it sits in combo6 only as the linear term `0.105*J`): as a raw
one-column family it already gates +0.00013 (4/4) at rho 0.876, which is a better strength/decorrelation point than L1
raw was before the L15 head turned L1 into +0.00015 and L14 into +0.00035. That is the top pick; a 10-minute laptop
residual test decides it. Everything else left is <= +0.0001 and mostly already claimed by a box.

---

## 0. DEAD / DONE list (do not re-propose). Pointers: LC = LOOP_CLAIMS, BR = box/RESULTS, GL = gate_log, b3 = box3 resmine, F3/F4 = fable r3/r4

**Blocks into the production exposure GBDT family (box/family.py, tsfx24g recipe, K24/K20/K16 lineages)**
- Exposure/sampler block (Q11 + Q23): DONE, +0.00175 family (R5 T25); every pool GBDT has it.
- L1 columns inside the family: L11 PASS +0.00006/7 then DEAD after the l15_l1xm keep (absorbed, LC 06:50). L1 items as
  the recipe's backbone: L5/L21 DEAD (rho 0.96-0.97, 0/4). L14 b0 items in the recipe: DEAD (JOB-20).
- G6 group click share in the family: box3_k24g6 +0.00007 (4/4) FAIL as addition; box4/box5 K24/K16/K20 G6 families
  +0.00001..+0.00005 FAIL; all exist only as combo inputs (refit gives them ~0). G6 lifts the single model +0.00035 (b3 b12).
- Russ-YANG WALS/gen columns in the family: J13 DEAD (0.8166 standalone = strongest single family, rho 0.969, +0.00002 3/4,
  NMAX 600 and 1500).
- expoB / history-as-exposure in the family: never as a family arm, but J26b (MNL) and l15_l14hx (GBDT) say it adds ~0
  on top of the exposure block; the A1 linear version is in production via the a2 blend. Not worth a slot.
- Learner swaps on the frame: J19 DEAD (linear_tree, CatBoost, rho 0.953-0.954). B17 MNL objective on the frame: DEAD
  (-0.00023..-0.00283). More frames: J17 / lcurve DEAD. Block ablations B_*: all +0.00000..+0.00002.

**Blocks into the all-blocks GBDT (J18 = mg_head on XCOLS='.' + L1/L14 + expo + expoB + G5/G6)**
- DONE: val 0.81678 (G6 twin 0.81687), PASS +0.00010 (4/4) as addition, not a pool replacement; in combo6 (J18g6 6/48).
  Re-seeds J22a/J22b +0.00006/+0.00009 (duplicates). Config pair B15 +0.00028 single / +0.00001 as replacement (PARK);
  pruning B16 PARK; MNL objective B17 DEAD.
- Russ-YANG columns into J18: **J25 RUNNING box2** (rg files box1_rgcols_{val,final}_c<d>.npz on box-results since 00:03).

**Blocks into the Russ-YANG LightGBM (rglgb, rg4 frames, r7_rg_lgbx.py --extra)**
- Our exposure block: rgxe DONE KEPT (+0.00031 over r6_rg; 7-seed bag; 9/48 in combo6). Seeds: R1 DEAD.
- L1/L14 signed-ALS columns: J12 rgxl1 DEAD (0.81513 standalone = +0.0016 over rgxe, but replacing rgxe +0.00005 3/4,
  on top -0.00001; the kept l15_l14xm/hxm carry it). rgl1 alone DEAD.
- G6: **J24 RUNNING box1** (rgxg6, replacing rgxe; laptop estimate +0.0001..+0.0003, P 0.45).
- Choice head rgch: DEAD (+0.00001). More frames (--days 5/7): J17 DEAD. --userprop --histdisp (Adarsh R8 `rgfx`):
  QUEUED on his branch, no result; not ours to run.

**Blocks into the MNL exposure nets (r5b_slatenet_expo.py LOSS=mnl: main branch = production cache X + history
transformer; share-only exposure branch = Q11+Q23 51 cols [+ extras])**
- Exposure branch: DONE (pool mnlx_*). G6 in the branch: J23 DONE PASS on K24/K20/K16 (+0.00010..+0.00016, 4/4); in
  combo6 (box5 K16 6/48, box4 K24 4/48); extra MNL+G6 lineages saturate at ~+0.00002 (b3 b16).
- L14 b0 columns in the branch: **J26 DONE box4 K24**: arm a +0.00026 (4/4) vs kept, +0.00012 (4/4) over kept + G6 MNL
  (standalone 0.81708 = strongest single so far); box5 K16 val 0.81704/0.81697 (gates pending); box6 K20 RUNNING.
  expoB in the branch: J26b adds nothing (+0.00000). B17 (MNL objective on GBDT) is the reverse direction, DEAD.
- Russ-YANG columns in the branch: J26c OPEN (box3 offered 00:47; files exist).
- Learned item embedding / raw-ID nets: dnet 0.540, D PARKED; random-init nets never learn.

**Blocks into the kept L15 head (mg_head: L14 b0 cols + cache XCOLS exposure regex + expo block + EXPO_EXTRA; GBDT + MNL)**
- L1 x exposure: l15_l1xm KEPT +0.00015; L14 x exposure: l15_l14xm KEPT +0.00035; L1+L14: absorbed (DEAD).
- expoB (L28): l15_l14hxm KEPT rider +0.00005 (GBDT-only arm FAIL). Taste x exposure products (L25): DEAD.
- G5 (J20) replacing l15_l14hxm PASS +0.00012; G6 (J21) +0.00014 (diff +0.00002 under the ship bar) -> l15_l14hg6 is the
  arm in combo6 (10/48). G6u user prior (J28): DEAD. Clicker centroids (J29): DEAD.
- Multi-factorisation packs (L9), c0/3-fit variants (L29/J10), L2/L3/L7/L8/L12/L23 columns: all DEAD.
- Russ-YANG columns in the head: **J27 RUNNING box2**. WALS factor vectors (L27): same information, superseded by J27.
- Production taste/posterior columns in this head: excluded by design (XCOLS regex); adding them = J18 (DONE above).

**Blends / stacking / selection (not blocks, but closed)**
- Family outputs as features: L24 joint head +0.00004 DEAD; stack_rg -0.00074; learned L2 stackers <= rank average.
- A2 joint-MAP as a LINEAR blend term: JOB-feinmaster-2 DONE, +0.00028 net (a2 set, board 0.832010). B9 structural
  extensions of A2: DEAD (+0.00000). J alone as a family: +0.00013 (4/4), rho 0.876, standalone 0.79177 (never kept
  separately because the linear term carried more).
- B5 re-admission DEAD; B10 eval-mix selection OPEN (JOB-magpie-33, box1); L31/L33 bag recipe DONE; B2 between-event
  STOP; B1 OOF vectors DEAD; B3 oo backbone DEAD; B8/B11/B12/B13 DEAD/PARK; B18 keep x1.42.
- Cohorts: per-cohort offsets, segment mixes, cohort weights, Q10/Q48/F2: all null (error audit 3 Nov). J28/J29 FAIL.

---

## 1. Cross-pollination matrix (rows = column blocks, columns = strong models)

Legend: DONE(result) / DEAD(result) / RUN(job, box) / OPEN(job) / UNTRIED / n.a. SlateNet(BCE, slatenet.py `nn_*`) is
not in the r6_rg pool (only the MNL-loss runs are), and the exposure branch on the BCE warm net was dropped (+0.00000,
Adarsh R5 B2), so its column is n.a. throughout except where noted.

| block \ model | production expo GBDT (family.py) | J18/J26-style all-blocks GBDT | rglgb (Russ-YANG LGBM) | MNL exposure nets (mnlx_*, box3_mnlx) | L15 head (l15_l14hg6) | SlateNet BCE |
|---|---|---|---|---|---|---|
| exposure/sampler block (r5b_expo Q11+Q23) | DONE +0.00175 | DONE (in J18) | DONE rgxe +0.00031 KEPT | DONE (pool mnlx_*) | DONE +0.0067 standalone, the L15 mechanism | DEAD (R5 B2 +0.00000) |
| G6 group click share (EX K10-80 + TA K32-512) | DONE +0.00007 FAIL alone (combo input) | DONE J18g6 (in combo6) | **RUN J24 box1** | DONE J23 PASS +0.00010..16 (in combo6) | DONE J21 +0.00014 repl. (in combo6) | n.a. |
| expoB history-as-exposure (L28) / A1 R terms | UNTRIED-low (J26b, l15_l14hx say ~0) | DONE (in J18) | UNTRIED-low (rgxe has the expo block; expoB adds ~0 elsewhere) | DONE J26b +0.00000 | DONE rider +0.00005 | n.a. |
| L1/L14 signed-ALS taste (69 cols) | DEAD L11 absorbed; L5/L21 DEAD | DONE (in J18) | DEAD J12 rgxl1 +0.00005 repl. | DONE J26 PASS +0.00026 / +0.00012 (K24; K16/K20 in flight) | DONE KEPT +0.00035 (core of the head) | n.a. |
| WALS factors / rg aggregates (wals9/8b, 16 cols) | DEAD J13 +0.00002 | **RUN J25 box2** | n.a. (native) | OPEN J26c (box3 offered) | **RUN J27 box2** | n.a. |
| rg generative score gen_p / gen_dot | DEAD (inside J13's 16 cols) | RUN (inside J25) | n.a. (native); rggen KEPT as family | OPEN (inside J26c) | RUN (inside J27) | n.a. |
| rg choice head rgch | DEAD as family +0.00001 | not a column | n.a. | not a column | not a column | n.a. |
| vMF posterior / production taste block (141 cache cols: sph_*, post*, rates, history) | DONE (native) | DONE (XCOLS='.') | UNTRIED-low (expect rgxl1-like absorption: rho 0.906 -> 0.96) | DONE (main branch X) | DONE-equivalent via J18 (excluded here by design) | DONE (native) |
| **A2 joint-MAP score J (+ R)** | **UNTRIED** | **UNTRIED** | UNTRIED (needs J per rg frame) | **UNTRIED** | **UNTRIED** (prime cell) | n.a. |
| MNL-net outputs / family ranks as features | DEAD (stacking: L24 +0.00004, stack_rg -0.00074) | DEAD (L24) | UNTRIED, same stacking logic -> not proposed | DEAD (L24 net arm) | DEAD (L24 incl. exposure + L1 cols) | n.a. |
| L14/G6 into the MNL net's MAIN branch (no-click path), not the share-only branch | n.a. | n.a. | n.a. | **UNTRIED** (J26 put them in the share-only branch) | n.a. | n.a. |
| G6u user prior / clicker centroids (cohort columns) | DEAD J28 / J29 | DEAD (J29 spec route) | - | - | DEAD J28 | - |

Cells not listed (K-lineage siblings, seed bags, learner swaps, objectives, cohort weights, between-event recalibration)
are closed in section 0 and are not blocks.

---

## 2. Picks (ranked by expected residual x probability); pass bar everywhere: residual over combo6 >= +0.00010, 4/4 folds

### Pick 1. A2 joint-MAP taste block through the L15 head mechanism (the untried row)
- **Mechanism.** A2 = Nihal's joint MAP of users AND items on S^7 under the exact 11-way MNL with outside option and warm-up
  clicks (beta 14, c 3.5). It is a third taste basin next to the production FT basin and the L1/L14 signed-ALS basin:
  within Spearman 0.878 vs the blend, standalone 0.79177 as a raw cos column, house +0.00013 (4/4) as a family. combo6
  holds it only as the linear term `S + R + 0.105*J` (a2-form), i.e. its additive part. The L15 lesson is that a basin's
  value multiplies when its columns sit next to the exposure block in one head with TARGETS=all frames (L1 raw 0.774 ->
  head 0.7956 -> l15 head 0.8016, gate +0.00006 -> +0.00015; L14 0.806 -> 0.8134, +0.00005 -> +0.00035). The A2 basin
  starts stronger and more decorrelated than L1 raw did and has never been inside any head, net or GBDT.
- **Expected residual over combo6:** +0.00005..+0.00020; P(>= +0.00010, 4/4) ~0.3. Honest caveats: J is one column per
  cutoff (the head wants cos/dot/hmean/per-day forms, which need the U,V vectors, see build); L25 (taste x exposure
  products inside the l15 head) was dead, so the gain, if any, is the head learning the A2 x exposure x G6 contrast,
  not a product column; B9 showed A2 extended with exposure/repeat terms adds nothing to the LINEAR a2 set, which is a
  different question.
- **Laptop pre-test (~10 min, < 4 GB).** Inputs: `audit_dl/dl1/box2_a2_combos_va.zip` -> `combo6_va.npy`, `va_rowidx.npy`
  (box-results asset `box2_a2_combos_va.zip`); A2 parts from main: `git show origin/main:agent-exchange/2026-11-02_nihal-to-box_a2-parts.zip > a2parts.zip`
  -> `j14cen_va.npy`, `a1terms_va.npy` (float64, pool va_rowidx order, index arrays included: assert equal);
  `C:/Users/luka/magpie_pool/pool_r6_rg.npz` (y_va, va_rowidx); `data/train.npz`. Exposure columns for the pool rows at
  C4 via `r5b_expo.exposure_feats` exactly as `box/box4_mixexpo.py` builds them (164 s, 2.4 GB): ex_cos, ex1_17,
  ex_nimp, within-event rank/gap. Harness = box3 resmine shallow arm (`box/box3_resmine.py` params: lr 0.01, 7 leaves,
  min_data 2000, L2 10, 250/500 rounds; init_score = per-fold logistic calibration on [probit rank of combo6 (rank
  scale, since a2-form has negatives), its square, gap to event max, log event sum]; folds = hash(ev) % 4 as in
  `box/box3_j29.py`). Arms: A = exposure cols only (control: they are inside the base, expect ~0, as G6 gave +0.00002 in
  J29's sanity row); B = A + J, R1, R2, J within-event pct rank, J - event max; C = B + J*ex_cos, J*ex1_17, J*log1p(ui_imp)
  (ui_imp from the C4 impression counts). Optional D = B + G6 columns (needs the 1-min L1 fit via `box/box3_g6.py`; ~4 GB,
  +5 min). Report B-A, C-A (D-A) global OOF at R250/R500 with the 4 per-fold deltas, and within-slate AUC on clicked events.
- **PASS -> J30 build (box2 or box4, ~1.5 h):** per-cutoff A2 fits with our own fitter (`mg_b9_jointexpo.py` arm J
  reproduces A2 exactly; V0 = the lineage's `sphfit_c<c>_k24_lw.npy` at each cutoff) for c = days 1,2,3 (val) and 1..6
  (final) plus the C4/C7 fits; an mg_head adapter `a2` (as `mg_l9_adapters` does for l14) emitting cosf/dotf/hmean_cos/
  per-day columns at the K24 cache rows; arm `l15_l14a2hg6` = LIN=l14a2 pack + G6 EXPO_EXTRA, gate REPLACING
  l15_l14hg6; second arm = the same A2 columns appended to the J26 MNL exposure inputs (box3_mnlx_inputs hstack), gate
  replacing box4_j26a. Ownership: A2 is Nihal's; the fitter is ours (B9) and his parts zip is on main for team use, but
  post a line to him before a final.
- **Leak status:** clean. J at cutoff c uses impressions/labels/history strictly < c; eval slates enter only as
  label-free impressions in ex_cos (production rule). The pre-test uses Nihal's C4 J (fitted < C4) on val rows only.

### Pick 2. Price the Russ-YANG-column cells before more box time goes to them (J25 / J27 / J26c)
- **Mechanism.** Three boxes are putting the same 16 rg columns into J18 (J25), the l15 head (J27) and, if claimed, the
  J26 MNL net (J26c). J13 already showed these columns make the strongest single family (0.8166) yet gate +0.00002
  because rgxe/rggen (9 + 2 /48 in combo6) carry the information; combo6's refit gives rglgb itself 0 weight.
- **Laptop pre-test (~5 min).** `box1_rgcols_val_c4.npz` (box-results; rowid-keyed, 16 cols: wals9_dotavg, wals8b_*,
  _dev/_rk forms, gen_p, gen_dot) joined to the pool val rows (needs train.npz `r_rowid` or the rowid map box2 built for
  J25; if absent, ask box2 to run this 2-minute residual) through the same shallow residual harness over combo6: arm A
  = control (exposure cols), arm B = A + 16 rg cols, arm C = B + G6. Report B-A, C-A.
- **Reading:** <= +0.00005 -> J26c is not worth a box and J25/J27 are expected to land at +0.0000..+0.00005 (let them
  finish, but queue nothing more on this block); >= +0.00010 (4/4) -> claim J26c for box3 immediately (box3 offered at
  00:47) and expect J25/J27 to pass. Expected: +0.00000..+0.00005. Leak: clean (rg columns fitted strictly < C4; 99.97%
  coverage, mean-fill the rest as r7_box_map does).

### Pick 3. L14 + G6 into the MNL net's MAIN branch (box rider on J26 K20, box6; no laptop test)
- **Mechanism.** r5b_slatenet_expo.py adds the exposure branch g = MLP(XE) to the 10 candidate logits only ("share-only,
  never to the no-click logit"). J23/J26 appended G6 and L14 to XE, so those blocks never reach the event-level no-click
  utility `nc`, i.e. the net's P(any). 99.998% of the global-AUC pairs are cross-event, and the twin says slate
  attractiveness (the same item/user estimates) is the only remaining P(any) information. The main branch X (production
  141 cols) does reach `nc`; L14/G6 do not. One env knob (hstack L14+G6 onto X instead of / as well as XE).
- **Expected:** +0.00000..+0.00010 over box6_j26k20a; P 0.2. Cost ~20 min per seed on box6's existing inputs.
  Gate replacing box6_j26k20a (same lineage) and as addition. Leak: identical inputs to J26.

### Pick 4 (on Pick 1 PASS only). A2 block into the J26 MNL exposure branch and into J18
- Same block, two more models; built from the per-cutoff A2 column files of J30. The J26 route is the stronger bet (the
  MNL learner kept G6 decorrelated where the GBDT families did not). Expected +0.00005..+0.00015 each; gates replacing
  box4_j26a / box2_j18g6x in the combo6 set.

### Pick 5 (low; only if box1 is idle after J24). Production taste/posterior block into rglgb (`rgxp`)
- Our 141 production columns at the rg4 frame cutoffs as `--extra`, replacing rgxe. rgxl1's precedent (L14 into rglgb:
  +0.0016 standalone, +0.00005 as replacement, rho 0.965) says the production basin will pull rglgb into the pool's
  correlation band. Expected <= +0.00005; P 0.1. Listed so nobody re-derives it as "untried".

### Non-matrix cohort idea: none proposed
Both weak cohorts are measured at the estimation limit: light-history users (h_len 0-4) at the user-side Bayes limit
(T2; EB priors from exposure R^2 -0.14; G6u DEAD; offsets and segment mixes null), rare items (<= 5 clicks) at the
item ceiling (T3/T4; clicker centroids sharpen rare items within-slate +0.0035..+0.0069 but cost the same elsewhere,
J29 FAIL). The one family that wins in-cohort (rglgb on 1-2-click items via co-click columns) is exactly the rg-column
row above, priced by Pick 2. Anything else (history-dropout augmentation, cohort-specific CTR priors, item-CTR by
exposure group) is either a cohort weight in disguise or already inside resmine batch 1 / G7 / semantic-ID code CTR
(+0..+0.00002).

---

## 3. What this cycle does NOT propose (closed by the record)
Any L1-basin sibling, factor estimator (logistic/IPW/EB/BPMF/HPF/pairwise/click-only), learner or objective swap, frame
or window change, cohort weight or offset, between-event recalibration, exposure-model swap (Poisson/LDA/spectral),
raw-ID or sequence net, stacking of family outputs, more MNL+G6 lineages or seeds, public-pipeline rebuilds beyond the
running J15/J16, and anything in section 0.
