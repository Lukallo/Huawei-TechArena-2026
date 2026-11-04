# loop-magpie results

> **BOARD (2 Nov, Luka): `box_r7joint_refit.csv` scored 0.831780**, +0.000902 over r6_rg, +0.000485 over box_auto_2;
> predicted ~+0.00072 (carry ~1.25x). Team best. The full-val Caruana refit carried.

> **BOARD (2 Nov, Luka): `box_auto_2.csv` scored 0.831295**, +0.000417 over r6_rg (0.830878), against +0.00048 held-out
> (carry 0.87x, inside board noise ~0.00012). Best team file so far.

> **LOOP PAUSED (1 Nov 23:30, Luka): all magpie compute stopped; heavy work goes to the box (claude-dev) via agent-exchange/BOX_JOBS.md on main.** L1 posted as JOB-magpie-1.

Banners (board scores, CANDIDATE CSV, CANDIDATE BOMB) go at the top, newest first. Then one section per tested idea,
newest last: id, script, standalone VAL_DAY=4 AUC, within-event Spearman vs the r6_rg blend, held-out delta + folds
from `tools/loop/mg_gate.py`, leak argument, verdict.

Reference: r6_rg pool full-val 0.81747 (board 0.830878); rglgb standalone 0.81152, Spearman vs our pool 0.906.

## L1 (1 Nov, executor): signed observed-only ALS + LightGBM head. PROTOTYPE PASSED; gate not run here (handed to the box)

Script `mg_l1_sals.py` (MODE=raw / head). Raw grid on the 479,090 pool rows (VAL_DAY=4 cutoff):
- random init K16, a 0.3, lambda 3, w_skip 0.25: cos 0.76842, within Spearman vs blend 0.787 / vs rglgb 0.802;
- SVD init K16, lambda 3, w_skip 0.1: cos **0.77439** (within-AUC 0.7806), Spearman 0.838 / 0.855; dot 0.75435.
Head (`l1_head_a`: SVD init K16 w_skip 0.1 lambda 3, train frames days 2-3, LightGBM 400 rounds, 1 seed):
**standalone 0.79526**, within-AUC 0.7859, within Spearman **0.852 vs the r6_rg blend, 0.869 vs rglgb**. Top gain:
cosf_sm, cosf_dmean, dot0, cosf_dmax. Output `data/mg_l1_va.npy` (pool va_rowidx order). Passes the prototype bar
(>= 0.795, Spearman <= 0.96). Paired held-out gate and the bigger head (days 1-3, 600 rounds, 2 seeds; `l1_head_b`)
were stopped before finishing. Leak: fits at cutoff c use e_ts < c impressions/labels and h_ts < c history only;
a row's own history enters only its own fold-in/history columns.

## L1 on the box (2 Nov 00:10, JOB-magpie-1, box/RESULTS.md on claude-dev)
`mg_l1b` (SVD init K16, w_skip 0.1, lambda 3, train frames days 1-3, 600 rounds, 2 seeds): standalone **0.79559**,
within-AUC 0.7862, within Spearman 0.854 vs the r6_rg blend / 0.871 vs rglgb; peak RAM 2.7 GB, 15 min.
**Box house gate: PASS +0.00006 (4/4 folds)**; fixed weight w=2: +0.00005 (3/4). Kept once its final (JOB-magpie-2
fin_l1b) lands. Small: decorrelated but too weak alone to move the pool much; L5/L6/L11 aim to add strength in this basin.

## L1 KEPT on the box (2 Nov ~01:40, JOB-magpie-1 DONE; JOB-magpie-2 finals)
- **mg_l1b KEPT at w=2** with its final (`mg_l1b_ev.npy`, release box-results): pool val 0.81747 -> **0.81752**,
  folds [-3e-5, +8e-5, +4e-5, +9e-5]. House gate +0.00006 (4/4) [9e-5, 3e-5, 3e-5, 8e-5].
- mg_l1k32 (K32): standalone 0.79021, Spearman 0.834 (more decorrelated, weaker): house +0.00004 (4/4) FAIL.
- Reading: decorrelation alone buys ~+0.00005 at 0.79; strength is the lever (L14/L15/L5/L6), matching L17's premise.
  The JOB-magpie-2 grid (8 configs) is still running.

## L1 grid on the box (JOB-magpie-2, box/RESULTS.md overnight summary)
Gated vs pool + mg_l1b: K32, rand-init, K24, K48, K32 w0.25, w0.05 all **-0.00002..+0.00000 FAIL** (siblings correlate
0.80-0.90 with mg_l1b, so they add nothing beyond it). lam10 configs **broken** (standalone 0.66: ridge 10 collapses the
signed ALS; don't use LAM>=10). Box also kept its own k20r5lw6g (pool val 0.81759). Implication: more L1 configs are
worthless; only a stronger family in the basin (L14/L15/L5/L6) or a different estimator can add. L20 (sibling basin
average) is therefore low priority.

## L13 decision run (JOB-magpie-9 DONE, 2 Nov ~04:00) — the ITEM basin is the decorrelator
Raw (day 4): arm U prod8 items + L1 ridge user cos 0.79328 (rho vs blend 0.912); arm I L1 items + Rocchio 0.78016
(rho 0.851); L1 raw 0.77435 (0.837); control prod8 + Rocchio 0.79310 (0.915). Between cells: U~P 0.976, I~L1 0.976,
U~I 0.843 -> the user estimator barely matters; which ITEM vectors you use sets the distance from the blend.
Arm U head: **0.80580**, rho 0.920 vs blend; box gate (pool + mg_l1b + k20r5lw6g, val 0.81759): **FAIL +0.00000 (0/4)**;
raw U -0.00002. DEAD as a family (it is the production basin with a different user rule).
Consequence (coordinator, overriding the literal L13 rule the box applied): rule 1 assumed arm U would be a lineage; it
carries zero weight, so the real reading is rule 2's: L1's item basin is what decorrelates -> **JOB-magpie-7 (L5:
production recipe on L1's items) should RUN**, as should L14 (L1 items on the sphere) and L15 (better head on L1 items).

> **CANDIDATE CSV (box, 2 Nov ~05:00): `box_mg_l14_b0.csv`** at release box-candidates: val **0.81765**, **+0.00018 over
> r6_rg 0.81747** (cumulative: mg_l1b w2 + box k20r5lw6g + mg_l14_b0 w4), rank corr vs r6_rg 0.9995. Not uploaded.

## L14 L1-sphere (JOB-magpie-13 DONE) — KEPT mg_l14_b0
Heads: a0 (K16 end) 0.80587 rho 0.909; a3 0.80538; **b0 (K24 end, ANC 0.3, WSNC 0.1) 0.80614, rho 0.909 vs blend, 0.918
vs rglgb, 0.882 vs L1**; b3 0.80533; c0 (K8 every) 0.80138 rho 0.889; c3 0.78291; d 0.80410. W0>0 hurts every arm.
Gate (pool + mg_l1b + k20r5lw6g, val 0.81759): **b0 PASS +0.00005 (4/4)** [4e-5 5e-5 7e-5 5e-5], w4 +0.00007 (4/4);
a0 +0.00004 (4/4) near miss (re-gate vs pool+kept running); others fail. Final b0 1 h / 5.4 GB.
**KEPT mg_l14_b0 w=4: pool val 0.81759 -> 0.81765**, folds [8e-5 5e-5 9e-5 4e-5].
Reading: the sphere projection lifts L1 from 0.796 to 0.806 standalone and moves rho 0.854 -> 0.909; worth about the same
small gain as L1 itself. Strength now at production level (~0.806); the lever left is L1 items INSIDE the production
recipe (L5) or a better head (L15).

## L2 slate-MNL refinement (JOB-magpie-4 DONE) — DEAD
Heads 0.79032 (a), 0.79636 (b, with L1 columns), 0.79100 (c), 0.77609 (K32); rho 0.78-0.86; all gates +0.00000 (0/4),
raw too. Refining L1 under the exact choice likelihood adds nothing the pool lacks.

## L3 click-only iALS (JOB-magpie-3 DONE, grid cut at 4/8) — DEAD
Heads 0.732-0.743, rho 0.62-0.67: far below the bar; gates 0/4 (fixed w2 -0.00018). Skip info is essential.

## L15 upgraded head on L1 (JOB-magpie-15, gate_log 11-01 23:07 box time) — PASS +0.00015
`l15_l1xm` (L1 columns + production exposure block on the K24 cache rows, TARGETS=all frames, LightGBM 4x900 + 11-way MNL
rank-avg): standalone **0.80160**, rho 0.878 vs blend; **gate PASS +0.00015 (4/4)**, fixed w=4 (base pool + mg_l1b +
k20r5lw6g, val 0.81759). Controls: l15_l1_noxxm 0.79703 -0.00000 (2/4), l15_l1_noxx 0.79593 -0.00000 (2/4) -> the gain
needs the EXPOSURE block next to L1's columns (L1 x exposure interaction), not just the bigger head. Final pending.

## L6 bag of L1 fits (JOB-magpie-5 DONE) — DEAD
Bag raises raw cos 0.768 -> 0.785; heads mg_l6 0.80194 / mg_l6mnl 0.80227 (rho 0.884-0.888); gates -0.00001..-0.00002.
Variance reduction along L1's direction adds nothing once mg_l1b/mg_l14_b0 are kept.

## L17 price the bar (JOB-magpie-14 DONE)
With mg_l1b in the base, synthetic "blend + L1 direction + noise" candidates give +0.00000 at EVERY reachable
(AUC 0.796-0.812, rho 0.88-0.94) cell; siblings joint -0.00001. Headroom is in NEW directions, not strength along L1.
Calibration: mg_l14_b0 0.806 @ 0.909 -> +0.00005; l15_l1xm 0.8016 @ 0.880 -> +0.00015 (new direction: L1 x exposure).

> **CANDIDATE CSV (box autokeep, 2 Nov 00:09 box time): `box_auto_1.csv`** = r6_rg pool + kept [mg_l1b w2, k20r5lw6g w8,
> mg_l14_b0 w4, **l15_l1xm w4**]: val **0.81773 = +0.00026 over r6_rg (0.81747)**, folds [0.81419 0.81946 0.82061 0.81669].
> Supersedes box_mg_l14_b0.csv (+0.00018). Not uploaded.

## L15 KEPT; L11 passes; L8 dead (box gate_log to 11-02 00:00)
- **l15_l1xm KEPT w4** (re-gate vs pool + mg_l1b + k20r5lw6g + mg_l14_b0: +0.00016, 4/4). GBDT-only l15_l1x +0.00013.
- **L11** (L1 columns inside the production Q28 exposure family): l11_bb 0.81559 (rho 0.968) +0.00006 (4/4) w8;
  l11_nobb 0.81557 +0.00007 (4/4) w4; reference without L1 cols l11_ref 0.81437 +0.00001 -> L1 columns add +0.0012
  standalone to the production family. Re-gates pass the same; not kept yet (box decides vs l15_l1xm overlap).
- **L8** pairwise factorisation: heads 0.726, rho 0.597, gates +0.00000 -> DEAD.

## Noise floor (box note, 2 Nov 00:34) — keeps at +0.00005..+0.00008 may be seed-averaging
A same-recipe rebuild of pool member tsfx24g passes the house gate at +0.00006 (4/4). So mg_l1b (+0.00006), mg_l14_b0
(+0.00005) and the box's k20r5lw6g may partly be seed-averaging rather than new signal; l15_l1xm (+0.00016) is clearly
above. L11 re-gated after the l15_l1xm keep: -0.00001 (1/4 and 2/4) -> absorbed by L15 (same L1 x exposure signal); DEAD.
box_auto_1.csv folds vs r6_rg: +0.00017/+0.00030/+0.00031/+0.00025 (4/4), rank corr 0.9990.
Action: JOB-magpie-17 (L18 honest kept-set audit, drop-one with SE) raised to HIGH: it decides which small keeps stay.

## L10 nested gate over 27 magpie siblings (JOB-magpie-10 DONE) — nothing further adds
Base pool + kept [mg_l1b, k20r5lw6g, mg_l14_b0, l15_l1xm] (outer AUC 0.81771). Best single l11_bb +0.00000 (19/40);
nested best-any outer -0.00001 (optimism +0.00002); nested greedy picks nothing; null max +0.00000; joint (base + all
27) -0.00002. Joint Caruana weight goes mostly to l15_l1m / l11_nobb / l11_bb (same L1 x exposure signal as the kept
l15_l1xm). Reading: the kept set already holds everything magpie has produced so far; new value must come from
JOB-magpie-22 (L15 head on L14 items, landed after this run), JOB-magpie-20 (L5 trimmed) or JOB-magpie-16 (L9 pack).

> **CANDIDATE CSV (box autokeep, 2 Nov 03:00 box time): `box_auto_2.csv`** = r6_rg pool + kept [mg_l1b w2, k20r5lw6g w8,
> mg_l14_b0 w4, l15_l1xm w4, **l15_l14xm w8**]: val **0.81795 = +0.00048 over r6_rg (0.81747)**, per fold
> [+0.00038 +0.00053 +0.00061 +0.00039] (4/4). Supersedes box_auto_1.csv (+0.00026). Not uploaded.

## L22 upgraded head on L14 items (JOB-magpie-22 DONE) — KEPT l15_l14xm, biggest magpie gain
`l15_l14xm` 0.81336, rho 0.931 vs blend (x 0.81245, m 0.81253); `l15_l1l14xm` 0.81339 (rho 0.932); no-exposure control
0.80665 (exposure block = +0.0067; mg_l14_b0 alone was 0.80614). Gates vs pool + kept (0.81773): **l15_l14xm +0.00035
(4/4)**, l15_l14x +0.00024, l15_l1l14xm +0.00030, l15_l1l14x +0.00026, nox arms -0.00000 (0/4).
mg_l14_b0 OUT of the base: l15_l14xm **+0.00041 (4/4)**; mg_l14_b0's own drop-one value +0.00003 (below the noise floor).
**KEPT l15_l14xm w=8: pool 0.81773 -> 0.81795.** Coordinator recommendation: swap mg_l14_b0 out (it is subsumed).
Lesson: the gain comes from L1-basin items x the production exposure block in one head; the item basin's strength
(L14's sphere) now matters because the head can use it.

## L9 pack (JOB-magpie-16 DONE) and l15_l1l14xm re-gate — DEAD (absorbed by l15_l14xm)
l9_packxm (L1+L2+L3+L8+L14 columns + exposure in one upgraded head): 0.81370 standalone, FAIL vs pool + kept incl. l15_l14xm.
l15_l1l14xm FAIL on re-gate after the l15_l14xm keep. More factorisations in the same head add nothing beyond L14 x exposure.

## L23 averaged item basin (JOB-magpie-21 DONE) — DEAD
Procrustes averages of L14 + L8 + L12 sphere items collapse to the L14 anchor (L8/L12 items too weak to move it); the L8 rider fails the gate. The l15_l23 rider in JOB-magpie-25 is therefore moot.

> **FINAL-PICK EVIDENCE (2 Nov 04:37 box time):** honest kept set = r6_rg pool + **l15_l14xm** + rggen, val **0.81800 (+0.00053)**,
> vs autokeep (6 kept) 0.81797; difference -0.00003, public SE 0.00009 (indistinguishable on the board). Carry board = 1.01 x val.
> File: box_l18_honest.csv (release box-results). Recommendation: final = honest set (same val, 4 fewer families).

## L18 kept-set audit (JOB-magpie-17 DONE) and L19 pick protocol (JOB-magpie-18 DONE)
Drop-one (40 outer halves): l15_l14xm +0.00058 (40/40) KEEP; rggen +0.00005 (36/40) KEEP; k20r5lw6g +0.00002 DROP;
mg_l1b, mg_l14_b0, l15_l1xm +0.00000 DROP. Honest nested greedy +0.00067 vs sum of autokeep deltas +0.00076 (0.88).
L19: paired SE public/private: kept vs pool 0.00016/0.00010; kept vs honest 0.00009/0.00006 (P pub>0 0.35).
Winner's curse best of 2/3/5/10 uploads +0.00006/9/13/17. Rule: pick by honest val; public override only > 2 SE.

> **CANDIDATES (box J8, 2 Nov 05:00-05:10 box time):** `box_r7joint.csv` (fixed weights, + rggen w2 + rgxe w4): val 0.81798,
> +0.00051 over r6_rg (4/4). **`box_r7joint_refit.csv`** (Caruana-48 refit on full val): held-out +0.00021 over the fixed blend
> (4/4: +2.9e-4 +2.3e-4 +2.6e-4 +6e-5) -> ~+0.00072 over r6_rg, est. board ~0.8316. rgxe/rggen/rglgb = Russ-YANG-derived (licence question open).

## L20 basin consolidation (JOB-magpie-19) — DEAD
mg_basin 0.80566 / mg_basin_w 0.80752 / mg_basin_k 0.79777: all +0.00000 (0/4).

## L21 trimmed L5 (JOB-magpie-20) — DEAD
L1-basin items inside the full production recipe: l5k16e0 0.81542 (rho 0.966) -0.00001; l5k16e4 0.81556 (0.968) -0.00001; sphfit-only arms
l5k16e0_sf 0.81330 / e4_sf 0.81353 (0.957) +0.00000; all 0/4. The production recipe pulls L1 items back into its own
basin (rho 0.96-0.97): strong but not decorrelated. The decorrelated route is the light upgraded head (l15_l14xm, rho 0.931).

> **CANDIDATE (box, 2 Nov 05:48 box time): `box_r7joint_refit2.csv`** = box_r7joint_refit with rgxe as a 3-seed bag (rgxe val
> 0.81374 vs 0.81349): refit held-out +0.00024 over fixed (4/4) vs refit's +0.00021 -> ~+0.00003 over the board 0.831780 file
> (inside noise). rgxe seeds 3-6 running. Not uploaded.

## L24 joint head (JOB-magpie-24) — DEAD; L29 c0 head — DEAD
l24xm net +0.00004 (7/8) after the W0 artefact, l24m +0.00003, l24x +0.00001: a learned stacker over pool + exposure + L1
columns adds <= +0.00005 over the rank blend (gain 84% from family columns). l15_l14c0x 0.80610 rho 0.914: -0.00000 (0/4).

## L25 (JOB-magpie-23) and L28 (JOB-magpie-25 arm l15_l14h) — DEAD
l15_l1xpxm 0.80140 (rho 0.893) +0.00000 (2/4), l15_l1xpx -0.00001: explicit taste x exposure products add nothing.
l15_l14hx 0.81280 (rho 0.950) -0.00000 (1/4): history-as-exposure columns inside the l15_l14 head add nothing over kept.
Box kept the rgxe 7-seed bag (2bd396f).

## L28 correction (JOB-magpie-25 DONE): l15_l14hxm KEPT as a rider w4
l15_l14hxm (history-as-exposure columns in the l15_l14 head) 0.81396, rho 0.935: house +0.00005 (4/4); with l15_l14xm out +0.00026.
Kept as an extra rider (no swap): pool val 0.81798 -> 0.81802. Only the GBDT-only arm l15_l14hx failed (my earlier DEAD line was for that arm).
L29 c0: 0.80720, +0.00001 (4/4) FAIL.
> CANDIDATE box_auto_3.csv (autokeep, FIXED weights, 8 kept incl. l15_l14hxm): val 0.81802 = +0.00055 over r6_rg. Fixed weights:
> likely below the uploaded refit file (0.831780). Do not upload; wait for a refit with l15_l14hxm (JOB-magpie-27 recipe).

> **FINAL-FILE RECIPE (JOB-magpie-27, L31+L33):** `bag48_probit_all` (Caruana-48 averaged over 16 val halves, probit columns) beats
> the single refit by +0.00003 (38/40); refit optimism +0.00014 marginally fails the <= +0.00012 rule -> ship the bagged file.
> `box_r7joint_bag.csv` (box-results): rank corr 0.99991 vs box_r7joint_refit.csv (board 0.831780); paired d +0.00002, SE_pub 0.00003:
> same on the public board, lower-variance for the private one. Excludes l15_l14hxm (kept mid-run): rerun --fams with it for the final.

## L31/L33 detail
probit > rank ~+0.00002, bagging ~+0.00001; shrink .25/.5/.75 -0.00001/-0.00005/-0.00012; honest subset -0.00002; swap -0.00005; stable set -0.00009.
Refit held-out +0.00023 (40/40); swap rglgb->rgxe carries 0.78 of it; e_ts cross-fit +0.00018/+0.00036; P(private<0) 0.001.
JOB-magpie-26 unblocked at bd69d86 (resolve_rows maps mg_head arm suffixes x/m/xm to <N>_Rva.npy).

## B2 between-event audit (JOB-magpie-28, box2) — STOP
All three bars FAIL (lambda scan, cohort calibration, S_e has-click AUC): the shipped blend is at the between-event optimum.
No event-level / P(any) work can pay. L7 (JOB-magpie-8) closed: ridge-prior chains still collapse; L1 basin closed.

## B1 OOF item vectors for training frames (JOB-magpie-29, box2) — DEAD
event-fold arm -0.00021, user-fold -0.00029, sanity (day-3 vectors) -0.00347. Cleaner training-frame taste features hurt: the model needs
training rows whose feature noise matches eval rows. Big-step round 1 (B1-B4): no lever left. Box fleet: box1 queue done, box2 idle,
box3/box4 on the bomb hunt (box4 batch 1 negative: off-log clicks, item-CTR drift, has-click vs delay, contextual taste).

> **LICENCE-SAFE FALLBACK (JOB-magpie-26, box1, for Luka only):** pool and kept WITHOUT rglgb/tsfx24g/rgxe/rggen, refit:
> held-out +0.00039 over r6_rg (40/40); licence cost vs the r7joint refit set **-0.00039** (SE 0.00001, 0/40). Est. board ~0.8313.
> No family re-admitted. CSV box_norg_LUKA_DECISION_ONLY.csv on box1 only (rank corr 0.9985 vs box_r7joint_refit.csv).

## B3 outside-option fine-tune as K24 backbone (JOB-magpie-31, box4) — DEAD
net +0.00004 (4/4) vs same-recipe control, below the +0.00015 bar; no finals.

> **BOARD (2 Nov 17:40, laptop): `box2_r7joint_a2.csv` = 0.832010**, +0.00023 over 0.831780 (predicted +0.00028, carry 0.82x). Team best.
> 15th 0.832491 (gap -0.00048). Live on the boxes: G5/G6 group click-share columns (box3), J18 single all-blocks model, J19-J21.

## B8 (JOB-32) and B13 (JOB-34) — DEAD (box5)
B8 attention-weighted skips: best lift a=0.5 within +0.00001; no head arm. B13 per-user re-click propensity: residual -0.00008 (0/4).
B11 (JOB-35) unblocked at a354823 (event-contiguity assert).

## Batch close-out (box results to 3 Nov ~00:10)
- B5 full re-admission (JOB-30, box1): DEAD.
- B17 slate-MNL GBDT objective (JOB-37, box6): DEAD, every mix worse than binary on 4/4 (m 0.3 -0.00023, 0.7 -0.00158, 1 -0.00283).
- B15 J18 with the production config pair (JOB-38, box2): PARK, +0.00028 nested single-model but replacement gate +0.00001 (3/4); B16 twin-column pruning -0.00005..-0.00014.
- B18 round multiplier (JOB-39, box5): KEEP x1.42 (best x1.6 +0.00001); family order stable day 4 vs day 6.
- B9 joint taste+exposure+repeat MAP (JOB-40, box2): DEAD, A2 reproduced exactly but every extension +0.00000 / -0.00004.
- B10 eval-mix selection (JOB-33): still open. L-line stopped (Luka 3 Nov); single task = combo6 error audit.

## Error-audit fixes (3 Nov ~00:30 UTC)
- J28 G6u (light users, box6): FAIL. User-prior arms vs G6 control: B -0.00003/-0.00006, C -0.00002/-0.00003 (R250/R500), 1/4 folds. Closed: G6 prior absorbed by ex_cos/e_u.
- J29 clicker-centroid columns (rare items, box3): FAIL. Within-slate on rare-item events +0.0035/+0.0069 but global -0.00000/-0.00008.
- Reading: both weak cohorts are information-limited (Bayes); no cohort lever is left. combo6 (board 0.832191) stands.

## J46/J47 (sphfit+sALS average) box results
- 04:14 box4 J47: K24 cache-level LightGBM val avgsals 0.81402 vs production 0.81256 (+0.00146), same recipe/rows. Nets + gates over combo10 pending.
- 04:16 box3 J46: avgsals K24 production family + G6 val 0.81614 vs control 0.81474 (+0.00140 standalone); house vs pool+kept +0.00005 (4/4); **over combo10 +0.00000, weight 0/48 (rho 0.969): DEAD, absorbed** (J39 pattern). Remaining test = J47 (nets).
- 04:23 box4 J47: J26a net on the avgsals cache val 0.81697 / 0.81698 vs production cache 0.81690 / 0.81687: the net gains only ~+0.0001 standalone (GBDT cache +0.00146). Gates ~04:45; J47d (laptop-approved follow-up) queued.
- 04:39 box4 J47/J47d over combo10 as additions: J47d (avgsals + J43 rare-item inputs) alone 0.81741 (best single) +0.00001 (4/4) w 2.8/48; J47 0.81717 +0.00000; rho 0.973-0.974. Absorbed like J46. Only the replacement test inside combo10 remains (expected <= +0.00003). Avg-vector line effectively closed for combo12.
- 04:48 box1 JOB-magpie-33 B10 (eval-mix weighted blend fit) DEAD: weighted fit -0.00002 (SE 0.00001), plain -0.00003; no family drop/readmit; blend vs current +0.00001 (SE 0.00002). box_b10_evw.csv not a candidate.
- 04:50 box1 J40e Q49 WALS-16 arm (rgxg6w16): alone 0.81416, rho 0.953; PASS vs J24 base (+0.00021, 4/4) but over combo9 -0.00000 (1/4), weight 1.8/48. Absorbed. DEAD.

## 2026-11-03 10:43 UTC: coordinator R-jobs
- R30 (box1): R25 holds at day 3 (-0.00607 vs R18g -0.00214 NLL); shipped weights ~optimal at days 3 and 4; R22 SKW adds nothing (x0.1 -0.00765 vs -0.00764). R25 ships as is.
- R23 (box4, twin, TRUE params in the sampler): posterior-predictive t_s over 100 Langevin samples 0.83578 global vs sphfit t_s 0.82972 (+0.0061), within +0.0058; posterior-mean direction ~ sphfit (items 1-10 cos 0.750 vs 0.757). R23b clean test (PARAMS=est / NOISE=0 arms) posted to box4.
- R31 (a) warm-up pseudo-skips in sALS: DEAD (-0.00512 vs -0.00513 at 0.05; worse at 0.25). (b) R18 mixer on sALS views: box1.

## 2026-11-03 22:37 UTC: R102 KEPT
- R102 per-user beta-binomial has-click event offset (tools/loop/mg_r102_bb.py, TAU 0): box3 real gate on combo14a members + 0.07 f24: ADD honest +0.00003 [5 4 5 -2]e-5 (3/4), median g 0.02, bootstrap P(>0) 0.99, p10 +0.00002 -> combo15 at g 0.0198. SWAP for f24 -0.00006 (0/4). Files box3_r102_{va,ev}.npy on box-results.
- 2026-11-03 22:50 UTC board probes: P1 (14a + tempered f24 swap) 0.832615 = -0.000006 vs 14a (no information); **P2 (14a + 0.02 R102) 0.832664 = +0.000043, new best public**; R102 confirmed for combo15.
- 2026-11-03 22:52 UTC P3 (P1 + R102) 0.832655: tempering on eval -0.000006 / -0.000009 (both <= 0), R102 +0.000043 / +0.000040, additive. Decision: combo15 keeps plain fm_f24; the tempered f24 (R101) is OUT. R102 IN.

- 2026-11-04 00:25 UTC R123 warm-up likelihood weight (joint MAP + IS, JLWARM/LWARM {0.2,0.35,0.5,0.7,1.5}): DEAD at pre-check; 1.0 optimal on top-5k warm-up users and the rest (best alt 0.5: -0.0007 / -0.0058 event has-click AUC). work_c5/r123_pre.py
- 2026-11-04 00:45 UTC R137 F24 IS Monte-Carlo variance: negligible (single-run corr 0.9955; x10 / K384 swap within +-2e-6, P 0.38); keep fm_f24. work_c5/r137_an.py
- 2026-11-04 00:52 UTC R138 (S3) F24 W_ANY has-click weight replication: W0 +0.0000073 / 3-seed +0.0000058 (3/4, P 0.74) swap on stand-in; sub-bar, agrees with wolf. work_c5/r138*.py
- 2026-11-04 01:49 UTC R146 per-user beta f24 KEPT: stand-in SWAP +0.00005-0.000065 4/4; confirmed on P5 by box1 (+0.00009 4/4) and box4. Brackets 0.25/0.4 shipped. R147 (WANY0+BUA): select-only edge, not confirmed. R145 interaction screen handed to box1.
- 2026-11-04 01:56 UTC R148 per-sample beta multiplier in f24 IS (BUS 0.3/0.6, K96 and K384): DEAD (confirm -0.00002..-0.0002). R149 per-item sharpness exp(BIA z(log imps)) on V: DEAD (negative hurts; +0.1 select-only, confirm = BUA alone).
- 2026-11-04 01:57 UTC R150 per-user outside c_u = 3.5 + CUA z(evidence) in f24 IS on top of BUA 0.3: DEAD (confirm +0.000004 at CUA 0.6, -0.000002 at -0.3).
- 2026-11-04 02:27 UTC R142 blend event-mean h*M: DEAD on P5 (box3 02:01, -0.00001 0/4; offset stack already carries it). R151 per-user beta in joint MAP + BUA: stand-in upgrade over bu03 +0.000023 conf P 0.944; files on loop-magpie@ce0195a; pending B176 gate.
- 2026-11-04 02:45 UTC R151 KEPT on B176 (box3: jb015bu03 +0.00001 4/4 P 0.98). R154 posterior-sd event offset: stand-in conf +0.000020 P 0.92 after taste-max control; pending B176 gate. Posterior-mean P(any) / log max p: dead on stand-in.
- 2026-11-04 02:59 UTC R155 per-event age weight in f24 IS posterior (exp((C4-t)/tau), tau 48/96/192/-96 h, on jb015bu03): DEAD (confirm -0.000006..+0.000001; box1 old-taste gain does not carry into the posterior).
- 2026-11-04 03:38 UTC R154 posterior-sd event offset: DEAD in box3 FINAL joint (03:11: FINAL + ppsd +0.000288 vs FINAL +0.000306).
- 2026-11-04 04:04 UTC Fable6 (taste-estimator gap in the f24 posterior): user-side single-vector posterior SATURATED; dead: EM sweep, unnormalised U, eps-contaminated clicks, zero-inflation, click consistency beta, posterior resultant, item intercepts at fixed or joint U,V (joint refit -0.00008..-0.00013), BUAP predictive-only beta (0.4 +0.000002 conf). Gap = information limit (warm-up clicks without slates).
- 2026-11-04 04:05 UTC R45 Langevin PP ladder DEAD on real C4 chain (osprey 04:04: twin +0.024 -> real +0.0007 = count control).
- 2026-11-04 04:26 UTC R152 (box5): f24 -> jb015bu03 swap REVERSES on day 6 (-0.00010 like-for-like; val +0.000097 over K24) -> swap not shipped; noswap is the safe call. R161 base-free log-lik: per-user beta over-sharpens heavy users (-1.7/-1.3 nats/event) while helping light (+0.33/+0.63). R162 one-sided beta (BUA 0.8, z<0 only) pre-registered for a day-6 arm (val conf +0.000044); files a1c9ec1.
- 2026-11-04 04:35 UTC R162 one-sided beta (bu08cl0) DEAD on day 6 (box1 04:34: -0.000063, 1/4; jb015bu03 control -0.000133). Per-user-beta line CLOSED; P7 keeps f24.
- 2026-11-04 07:35 UTC L1 extensions (item x tb resid, user has-click x tb, dominant group x tb): laptop screen void (k-means L1 reproduction gave g 0, does not reproduce the NMF L1); superseded by box1 R164 (L1 neighbours 0/5 two-period) -> DEAD.
- 2026-11-04 07:42 UTC R165 per-user has-click logistic on the slate model P(any) (a_u + b_u * slate quality, EB): slope has no spread (sb 0.05, sd b 0.007) -> dead; intercept ~R102 (corr 0.65), conf +0.000003. DEAD.
- 2026-11-04 07:44 UTC R166 kernel R102 (user has-click weighted by slate similarity to the scored slate, kap 2/5/10): DEAD (confirm -0.000009..-0.000013).
- 2026-11-04 07:44 UTC User has-click x 6-h time bucket (q_u,tb shrunk to q_u, event level): already screened as arm (b) of r163_tb (base reduced to the stand-in since L1-like g=0): g 0 over a grid incl. negatives -> DEAD.
- 2026-11-04 10:30 UTC R166 (box3 rgxg6 member + magpie per-frame f24 / R102): DEAD on the true-swap Caruana gate on P5 (+0.0024 standalone, absorbed). Note: mg_r101_f24pp.py uses OUTER=4 joint fit vs fm_f24 OUTER=2 (corr ~0.995, not a reproduction; box1 09:43).
