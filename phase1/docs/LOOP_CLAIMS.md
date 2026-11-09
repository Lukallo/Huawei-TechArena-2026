# Loop claims (append only)

One line per claim, newest last: `YYYY-MM-DD HH:MM | loop-<name> | <idea> | CLAIMED`, then a second line when it ends:
`... | <idea> | KEPT|DEAD <held-out delta, folds, file>`. Pull first, append only, push; retry on conflict.
Check this file before starting any idea. Adarsh's R7 queue (branch `adarsh-p-p-pushed-that`, docs/R5_LOOP/QUEUE*.md)
owns: rglgb rinse (R1-R4), Q49 (BPMF/WALS sibling of rglgb), Q50 (LightGCN), B6/B7 (sf with exposure, tsf K28/K14), team greedy.

2026-11-01 22:02 | loop-magpie | new decorrelated lineage for the r6_rg pool: standalone >= ~0.805 VAL_DAY=4, within-event Spearman vs r6_rg blend <= ~0.95; not rglgb rinse, not Q49 WALS/BPMF, not Q50 LightGCN | CLAIMED
2026-11-01 23:30 | loop-wasabi | Q35 exposure-aware sphere fit (residual taste column; W1/W2) | CLAIMED
2026-11-01 23:30 | loop-wasabi | Q17 steps 1-2 + Q24 exposure family at eval volume (VAL_DAY=6 cache, residual slope; W3/W4) | CLAIMED
2026-11-01 23:30 | loop-wasabi | Q30 TARGET_END=split, more training events per cutoff (W5) | CLAIMED
2026-11-01 22:28 | loop-magpie | L1 signed observed-only ALS (clicks +1, skips -w, no implicit zeros) + own LightGBM/MNL head as a new lineage | CLAIMED
2026-11-01 22:41 | loop-feinmaster | between-event ranking + weak cohorts (new users, empty history, history 1-4, delay >= 48 h) as r6_rg pool families or probit(rank) residuals; not Q41/Q43/Q10/Q48/Q18 re-runs, not lineages (magpie), not wasabi's Q35/Q17/Q24/Q30 | CLAIMED
2026-11-01 22:50 | adarsh-p-p-pushed-that (R7) | R1 extra seeds of the Russ-YANG LightGBM (rglgb) | DEAD +0.00001 (3/4) over the rg pool
2026-11-01 22:50 | adarsh-p-p-pushed-that (R7) | R6 rg gen_p (generative choice score) as its own family; then wals8b_dot | CLAIMED (measured +0.00013, gate running)
2026-11-01 22:50 | adarsh-p-p-pushed-that (R7) | R2 our exposure columns inside the Russ-YANG LightGBM (rgxe) | CLAIMED
2026-11-01 22:50 | adarsh-p-p-pushed-that (R7) | R3 Russ-YANG choice head (softmax 10 + no-click, streamed) | CLAIMED
2026-11-01 22:50 | adarsh-p-p-pushed-that (R7) | R5/Q49 factor-stage variants of rglgb: BPMF tau 0.01/0.03, WALS rank 16, reseeded WALS 9 (Russ-YANG factor code only; magpie's signed-ALS L1 is theirs) | CLAIMED
2026-11-01 22:50 | adarsh-p-p-pushed-that (R7) | R8 rg LightGBM with --userprop --histdisp; R7 final blend tweaks (probit-z, 96 steps) | CLAIMED
2026-11-01 22:50 | loop-feinmaster | F4 pool-level between-event recombination (within/between scale, event P(any) residuals, two-component greedy) | CLAIMED
2026-11-01 23:00 | loop-feinmaster | F4 pool-level between-event recombination | DEAD scale optimum g=1.0 (0.81747), P(any) residuals -0.00000 (best +0.00002), two-component greedy -0.00401; diag/fm_d1_between.out
2026-11-02 00:20 | loop-wasabi | fresh-eyes round 1 (Fable): W7-W20 | DEAD all within +-0.0001 (W14 exposure-over-blend +0.00016, W15 +0.00011); W6 k^0.5 duplicate weighting OPEN as a rider; agent-exchange 2026-11-02 note
2026-11-01 23:08 | box (claude-dev) | E: Fable H4 K14 SVD_ROW=0.5 (r0.5_c0.5) and lw K16-24, all with exposure, as r6_rg pool families | CLAIMED
2026-11-01 23:08 | box (claude-dev) | B: production LightGBM + exposure with one feature block removed (taste/SVD, exposure, backbone init, rates), 6-8 runs | CLAIMED
2026-11-01 23:08 | box (claude-dev) | A1/A2/A4: item embedding fine-tunes (outside option over all events; catalogue negatives; within-slate pairwise), Fable H2 pre-test first | CLAIMED
2026-11-02 00:40 | loop-wasabi | Q35 exposure-aware sphere fit (W1/W2) | DEAD split-half c_AB +0.0008 (bar +0.01), taste-only within +0.00038 [+0.00001,+0.00073] (bar +0.002), light global +0.00014; docs/LOOP_wasabi/RESULTS.md W1
2026-11-01 23:18 | box (claude-dev) | C: separate exposure families on other target populations (training targets >= 48 h after cutoff; eval-delay-matched row weights), never as replacements | CLAIMED
2026-11-01 23:24 | box (claude-dev) | D: neural 11-way choice model on raw IDs (user-ID + attention history, outside option, all train events), box/dnet.py | CLAIMED
2026-11-01 23:29 | loop-magpie | L1 signed observed-only ALS lineage | HANDED TO BOX (JOB-magpie-1): prototype standalone 0.79526, within Spearman 0.852 vs r6_rg blend; gate pending. magpie compute paused
2026-11-02 01:05 | loop-wasabi | W6 k^0.5 duplicate-click weighting in user context | DEAD prod Rocchio +0.00026 [-0.00016,+0.00070], mean-history +0.00077 [+0.00032,+0.00120] (bar +0.001); free if a family is rebuilt anyway
2026-11-01 23:43 | loop-magpie | L3 click-only lineage (own BM25 implicit ALS on pre-cutoff clicks, no skip/impression info) as JOB-magpie-3 on the box | CLAIMED
2026-11-02 00:05 | adarsh-p-p-pushed-that (R7) | R3 Russ-YANG choice head moved to Luka's box as JOB-adarsh-r7-1 (local run stopped) | CLAIMED
2026-11-01 23:46 | loop-magpie | L2 slate-MNL refinement of L1 signed-ALS factors (no-click utility, Laplace variance) as JOB-magpie-4 on the box | CLAIMED
2026-11-01 23:55 | loop-magpie | L6 L1 seed/K variance bag (LightGBM + MNL heads) as JOB-magpie-5 on the box | CLAIMED
2026-11-01 23:55 | loop-magpie | L8 within-slate pairwise-difference factorisation + head as JOB-magpie-6 on the box | CLAIMED
2026-11-01 23:57 | loop-magpie | L5 production recipe (FT -> sphfit -> exposure family) initialised from L1's signed-ALS item factors as JOB-magpie-7 on the box | CLAIMED
2026-11-02 00:02 | loop-magpie | L7 own Gibbs BPMF on L1's signed observed-only click/skip matrix (not rglgb inputs, no Russ-YANG code) as JOB-magpie-8 on the box | CLAIMED
2026-11-02 00:14 | loop-magpie | L13 production sphere items fixed + L1 ridge user step (decision test for L5) as JOB-magpie-9 on the box | CLAIMED
2026-11-02 00:15 | loop-magpie | L10 nested many-rep gate + joint Caruana over all magpie candidates (selection-optimism check) as JOB-magpie-10 on the box | CLAIMED
2026-11-02 00:20 | loop-magpie | L11 L1 signed-ALS columns inside the production Q28 exposure family (arms backbone on/off + no-L1 reference) as JOB-magpie-11 on the box | CLAIMED
2026-11-02 00:20 | loop-magpie | L12 observed-only Poisson rate factorisation (HPF with impression offset, own CAVI) + head as JOB-magpie-12 on the box | CLAIMED
2026-11-02 00:42 | loop-magpie | L14 L1 projected onto the 8-sphere (users re-solved) + item-variance / W0 / split-skip arms as JOB-magpie-13 on the box | CLAIMED
2026-11-02 00:44 | loop-magpie | L17 price the bar: synthetic candidates (standalone x within rho) through the house gate, decides box allocation for magpie as JOB-magpie-14 | CLAIMED
2026-11-02 00:47 | loop-magpie | L15 shared head upgrade (L1 columns + production exposure block, TARGETS=all frames, LightGBM bag + MNL) as JOB-magpie-15 on the box | CLAIMED
2026-11-02 00:51 | loop-magpie | L1 signed observed-only ALS (mg_l1b K16) | KEPT on the box at w=2: house +0.00006 (4/4), pool val 0.81747 -> 0.81752; K32 variant +0.00004 FAIL
2026-11-02 01:00 | loop-magpie | L9 multi-factorisation pack (L1+L2+L3+L7+L8+L12+L14 columns in one upgraded head) as JOB-magpie-16 on the box (after JOB-magpie-15) | CLAIMED
2026-11-02 03:35 | loop-magpie | L18 honest value of the box kept set (nested greedy, drop-one, never overwrites kept.json) as JOB-magpie-17 | CLAIMED
2026-11-02 03:35 | loop-magpie | L19 final-pick protocol for the private board (paired 30/70 bootstrap SE, winner's curse, written rule) as JOB-magpie-18 | CLAIMED
2026-11-02 03:35 | loop-magpie | L20 rank-average of magpie siblings into one candidate as JOB-magpie-19 (low) | CLAIMED
2026-11-02 04:10 | loop-magpie | L13 decision run (prod items + L1 user, arm U) | DEAD as a family: head 0.80580, rho 0.920, gate +0.00000 (0/4); finding: item basin sets decorrelation (U~P 0.976, I~L1 0.976) -> L5 (JOB-magpie-7) should run
2026-11-02 05:10 | loop-magpie | L14 L1-sphere (mg_l14_b0, K24 end + split no-click skips) | KEPT on the box at w=4: house +0.00005 (4/4), pool val 0.81759 -> 0.81765; candidate box_mg_l14_b0.csv +0.00018 over r6_rg (with mg_l1b + k20r5lw6g)
2026-11-02 05:10 | loop-magpie | L2 slate-MNL refinement of L1 | DEAD: heads 0.776-0.796, all gates +0.00000 (0/4)
2026-11-02 05:10 | loop-magpie | L3 click-only iALS | DEAD: heads 0.73-0.74, gates 0/4
2026-11-02 05:24 | loop-magpie | L21 trimmed L5 (L1-basin items in the production recipe, K16 FT 0/4) as JOB-magpie-20 on the box | CLAIMED
2026-11-02 05:30 | loop-magpie | L15 upgraded head on L1 (l15_l1xm, L1 cols + production exposure block) | PASS +0.00015 (4/4), 0.80160 rho 0.878; final pending
2026-11-02 05:30 | loop-magpie | L6 bag of L1 fits | DEAD: heads 0.802, gates -0.00001/-0.00002
2026-11-02 05:30 | loop-magpie | L17 price the bar | DONE: zero headroom along L1's direction once mg_l1b kept; gains need new directions
2026-11-02 05:34 | loop-magpie | L23 Procrustes-averaged item basin (L14 + L8 + L12 sphere items) + L1 head as JOB-magpie-21 on the box | CLAIMED
2026-11-02 05:34 | loop-magpie | L22 upgraded head (exposure block + LightGBM bag + MNL) on L14 b0 items, and L1+L14 columns together, as JOB-magpie-22 on the box | CLAIMED
2026-11-02 06:11 | loop-magpie | L15 upgraded head on L1 (l15_l1xm) | KEPT on the box w4 (+0.00016 re-gate, 4/4); candidate box_auto_1.csv val 0.81773 (+0.00026 over r6_rg)
2026-11-02 06:11 | loop-magpie | L11 L1 columns inside production exposure family | PASS +0.00006/+0.00007 (4/4), 0.8156 standalone; not yet kept
2026-11-02 06:11 | loop-magpie | L8 pairwise-difference factorisation | DEAD: 0.726, gates +0.00000
2026-11-02 06:50 | loop-magpie | L11 L1 columns inside production exposure family | DEAD after l15_l1xm keep: re-gate -0.00001 (1/4, 2/4), absorbed by L15
2026-11-02 08:15 | loop-wasabi | Q30 TARGET_END=split (W5) | DEAD box JOB-wasabi-1: arm -0.00025 [-0.00040,-0.00010] vs control (4/4 < 0); house gate q30 +0.00002 FAIL (ctl re-seed +0.00006)
2026-11-02 09:06 | loop-magpie | L25 explicit taste x exposure product columns in the L15 head (arm l15_l1xp) as JOB-magpie-23 on the box | CLAIMED
2026-11-02 09:10 | loop-magpie | L22 upgraded head on L14 items (l15_l14xm) | KEPT on the box w8: +0.00035 (4/4), +0.00041 with mg_l14_b0 out; candidate box_auto_2.csv val 0.81795 (+0.00048 over r6_rg, 4/4)
2026-11-02 09:11 | loop-magpie | L24 cross-fitted joint head over the team pool (family ranks + exposure + L1 columns) as JOB-magpie-24 on the box | CLAIMED
2026-11-02 09:16 | loop-magpie | BOARD box_auto_2.csv | 0.831295 (+0.000417 over r6_rg 0.830878; held-out +0.00048, carry 0.87x)
2026-11-02 09:30 | loop-magpie | L9 multi-factorisation pack (l9_packxm 0.81370) | DEAD: fails vs pool + kept incl. l15_l14xm
2026-11-02 09:30 | loop-magpie | l15_l1l14xm (L1+L14 in the upgraded head) | DEAD on re-gate after the l15_l14xm keep (absorbed)
2026-11-02 09:37 | loop-magpie | L28 history-as-exposure columns (Nihal's F1 ex_cos_B, our implementation) in the l15_l14 head, arm l15_l14h, as JOB-magpie-25 | CLAIMED
2026-11-02 09:37 | loop-magpie | L29 l15 head on L14 c0 (K8 sphere every sweep), arm l15_l14c0, in JOB-magpie-25 | CLAIMED
2026-11-02 09:50 | loop-magpie | L23 Procrustes-averaged item basin | DEAD: averages collapse to the L14 anchor; L8 rider fails
2026-11-02 11:50 | loop-wasabi | Q17 exposure family at eval volume (W3) | DONE box JOB-wasabi-2: expo vs control day 6 +0.00175 [+0.00144,+0.00211] = day 4 +0.00178; no growth, VAL_DAY=4 weights are fine
2026-11-02 11:50 | loop-wasabi | Q24 eval-volume exposure temperature (W4) | DEAD premise gone (no day4->day6 growth)
2026-11-02 10:50 | loop-magpie | L18 kept audit | DONE: honest set = pool + l15_l14xm + rggen, val 0.81800 (+0.00053); mg_l1b, mg_l14_b0, l15_l1xm, k20r5lw6g drop-one <= +0.00002
2026-11-02 10:50 | loop-magpie | L19 final-pick protocol | DONE: carry 1.01x; honest vs autokeep -0.00003 (public SE 0.00009); pick by honest val
2026-11-02 11:10 | loop-magpie | L20 basin consolidation | DEAD: all arms +0.00000 (0/4)
2026-11-02 11:13 | loop-magpie | BOARD box_r7joint_refit.csv | 0.831780 (+0.000902 over r6_rg, +0.000485 over box_auto_2; predicted ~+0.00072)
2026-11-02 11:29 | loop-magpie | L32 licence-safe fallback (pool and kept without Russ-YANG / other-team families, re-admission greedy, refit) as JOB-magpie-26 | CLAIMED
2026-11-02 11:30 | loop-magpie | L21/L5 L1-basin items in the full production recipe | DEAD: 0.8133-0.8156, rho 0.957-0.968, all gates -0.00001..+0.00000 (0/4)
2026-11-02 11:30 | loop-magpie | L31 honest blend-recipe bake-off + L33 refit risk audit on the r7joint set as JOB-magpie-27 | CLAIMED
2026-11-02 11:50 | loop-magpie | L24 cross-fitted joint head over the pool | DEAD: net +0.00004 (7/8), below the +0.00010 bar
2026-11-02 11:50 | loop-magpie | L29 upgraded head on L14 c0 (l15_l14c0x) | DEAD: 0.80610, -0.00000 (0/4)
2026-11-02 12:14 | loop-magpie | BIG-STEP HUNT: one change worth +0.003..+0.005 (Latent Space +0.0046 in a day): data/label construction, eval first-event construction, warm-up history, no-click events, generator structure, global-AUC mechanics; L1-basin siblings stopped | CLAIMED
2026-11-02 12:30 | loop-magpie | L25 taste x exposure product columns (l15_l1xp) | DEAD: +0.00000 (2/4)
2026-11-02 12:30 | loop-magpie | L28 history-as-exposure columns in the l15_l14 head (l15_l14h) | DEAD: -0.00000 (1/4)
2026-11-02 12:40 | loop-magpie | B2 between-event audit of the shipped refit blend (lambda scan, S_e AUC, cohort calibration) as JOB-magpie-28 | CLAIMED
2026-11-02 12:45 | loop-magpie | B1 pre-test: out-of-fold full-window item vectors for training frames (rule-bending: post-cutoff labels in training rows; pre-test only) as JOB-magpie-29 | CLAIMED
2026-11-02 13:11 | loop-magpie | L28 correction: l15_l14hxm (GBDT+MNL arm) | KEPT on the box as rider w4: +0.00005 (4/4), pool 0.81798 -> 0.81802 (only the GBDT-only arm l15_l14hx failed)
2026-11-02 13:31 | loop-magpie | L31/L33 blend recipe + refit risk | DONE: bag48_probit_all +0.00003 over the single refit (38/40); refit optimism marginal -> ship bagged box_r7joint_bag.csv (board-identical to 0.831780, lower private variance)
2026-11-02 13:51 | loop-magpie | B2 between-event audit of the shipped refit blend | DEAD: VERDICT STOP (lambda, cohort, S_e AUC all FAIL); between-event at optimum
2026-11-02 13:51 | loop-magpie | L7 Gibbs BPMF on the L1 matrix | DEAD: chains collapse even with the ridge prior; L1 basin closed
2026-11-02 14:05 | loop-magpie | B1 OOF full-window item vectors for training frames | DEAD: event-fold -0.00021, user-fold -0.00029 (box2)
2026-11-02 14:12 | box1 (claude-dev) | J12 rgxl1: L1/L14 signed-ALS columns inside the Russ-YANG LightGBM (+ rgx), per rg4 frame cutoff | CLAIMED
2026-11-02 14:23 | loop-magpie | B5 joint nested re-admission of every gate_log candidate vs pool + kept as JOB-magpie-30 (box1) | CLAIMED
2026-11-02 14:27 | box5 (claude-dev) | J16 ShushantaTUD/TechArena-Hackathon rebuild (J6 recipe) + its MF/two-tower sub-scores as families | CLAIMED
2026-11-02 14:28 | box6 (claude-dev) | J15 YASASHWI70/techarena_ctr rebuild (J6 recipe) + its taste/iALS sub-models as families | CLAIMED
2026-11-02 14:27 | loop-magpie | B3 outside-option fine-tune as backbone of one K24 exposure family (vs same-recipe control) as JOB-magpie-31 (box1) | CLAIMED
2026-11-02 14:31 | loop-magpie | L32 licence-safe fallback (no Russ-YANG families) | DONE: +0.00039 over r6_rg held-out; cost -0.00039 vs the r7joint refit set; nothing re-admitted; CSV on box1 for Luka only
2026-11-02 15:42 | box2 (claude-dev) | J18 one LightGBM with all column blocks (production + L1/L14 + expo + L28; rg block pending host permission) | CLAIMED
2026-11-02 15:42 | box2 (claude-dev) | J20 G5 group click-share columns in the l15_l14h head (arm l15_l14hg), gate as rider + as l15_l14hxm replacement | CLAIMED
2026-11-02 15:55 | box4 | B3 oo backbone swap in a K24 exposure family (JOB-magpie-31) | DEAD: net +0.00004 (4/4) vs same-recipe control, bar +0.00015; arm alone 0.81449 rho 0.951
2026-11-02 16:10 | loop-magpie | B3 outside-option fine-tune as the backbone of a K24 exposure family | DEAD: net +0.00004 (4/4) < +0.00015 (box4)
2026-11-02 16:43 | box6 (claude-dev) | J15 YASASHWI70/techarena_ctr rebuild | RELEASED (box6 host may not run outside code; ready kit in claude-dev QUEUE J15)
2026-11-02 17:51 | loop-magpie | B8 attention-weighted skips in the L14 signed-ALS fit (lift^a, a>0; excos) as JOB-magpie-32 | CLAIMED
2026-11-02 17:53 | loop-magpie | B10 eval-mix weighted selection (gate, drop-one, nested Caruana, re-admission under F16 weights) as JOB-magpie-33 (box1) | CLAIMED
2026-11-02 17:53 | box5 (claude-dev) | JOB-magpie-32 B8 attention-weighted skips in the L14 b0 fit (raw pre-test, head on PASS) | DEAD: best lift_a0.5 +0.00001 within (bar +0.0030), REPRO_OK, HARNESS_OK (box5)
2026-11-02 18:10 | loop-magpie | B13 per-user re-click propensity column block as JOB-magpie-34 | CLAIMED
2026-11-02 18:15 | loop-magpie | B11 per-user exposure-hinge slope column block as JOB-magpie-35 | CLAIMED
2026-11-02 18:15 | box5 (claude-dev) | JOB-magpie-34 B13 per-user re-click propensity block (pre-test; family on PASS) | DEAD: X - calib -0.00008 (0/4) over pool + kept, LEAKTEST OK (box5)
2026-11-02 18:18 | loop-magpie | B12 exposure sampler fitted by its own Poisson likelihood (drop-in for r5b_expo) as JOB-magpie-36 | CLAIMED
2026-11-02 18:28 | loop-magpie | B8 attention-weighted skips | DEAD: best lift a=0.5 within +0.00001 (box5)
2026-11-02 18:28 | loop-magpie | B13 per-user re-click propensity | DEAD: residual -0.00008 (0/4) (box5)
2026-11-02 18:32 | box4 | B11 per-user exposure-hinge slope w_u (JOB-magpie-35) | PARK/DEAD: gate0 h PASS (r 0.10), X - calib +0.00007 (min -0.00003), per-user part PX - P +0.00002; no family
2026-11-02 18:33 | loop-magpie | B17 11-way slate-MNL + outside option as a LightGBM custom objective (mixed with binary) on the K24 exposure family as JOB-magpie-37 | CLAIMED
2026-11-02 18:34 | box6 (claude-dev) | JOB-magpie-37 B17 11-way slate-MNL objective in the K24 exposure family | CLAIMED
2026-11-02 18:38 | loop-magpie | B15/B16 J18 single model with the production config pair, backbone init, nested n*, twin-column pruning as JOB-magpie-38 (box2) | CLAIMED
2026-11-02 18:44 | loop-magpie | B9 joint taste + exposure + repeat MAP in the exact 11-way MNL (own fitter; extends feinmaster A2; Nihal unavailable) | CLAIMED
2026-11-02 18:45 | loop-magpie | B18 VAL_DAY=6 check of the final round multiplier (x1.42) as JOB-magpie-39 | CLAIMED
2026-11-02 18:47 | loop-magpie | B12 Poisson-likelihood exposure sampler | DEAD: within 0.5465 vs SVD 0.5696; residual -0.00003 (box2)
2026-11-02 18:47 | loop-magpie | B11 per-user exposure-hinge slope | PARK/DEAD: +0.00007, per-user part +0.00002 = noise (box4)
2026-11-02 18:50 | box5 (claude-dev) | JOB-magpie-39 B18 VAL_DAY=6 check of the final-mode round scaling (GROW x1.42) on box5's K24 lineage | DONE: KEEP x1.42 (x1.0..x1.6 within +-0.00002 on day 6), order stable (box5)
2026-11-02 19:19 | box6 (claude-dev) | JOB-magpie-37 B17 MNL objective in the K24 exposure family | DEAD: m 0.3/0.7/1 = -0.00023/-0.00158/-0.00283 vs m=0 (0/4 each); best house -0.00001
2026-11-02 23:32 | box2 (claude-dev) | J18 one LightGBM with all column blocks | DONE: val 0.81678 (G6 0.81687), gate +0.00010 (4/4) as addition; in combo6
2026-11-02 23:32 | box2 (claude-dev) | J20 G5 in the l15_l14h head | DONE: replacing l15_l14hxm +0.00012 (4/4); superseded by J21 (G6) in combo6 (+0.00026 honest vs a2)
2026-11-02 23:54 | loop-magpie | B5 full re-admission | DEAD (box1)
2026-11-02 23:54 | loop-magpie | B17 slate-MNL LightGBM objective | DEAD: every mix worse than binary 4/4
2026-11-02 23:54 | loop-magpie | B15/B16 J18 config pair, backbone, pruning | PARK: +0.00028 single, replacement +0.00001 (3/4)
2026-11-02 23:54 | loop-magpie | B18 final round multiplier | DONE: keep x1.42
2026-11-02 23:54 | loop-magpie | B9 joint taste+exposure+repeat MAP | DEAD: A2 reproduced, extensions +0.00000
2026-11-03 00:34 | loop-magpie | combo6 error audit by cohort | DONE: no level miscalibration; weak cohorts light users + rare items; fixes J28 (G6u) and J29 (clicker centroid) both FAIL
2026-11-03 01:02 | loop-magpie | C1 A2 joint-MAP block (J, R, rank, gap, J x exposure) as a residual over combo6 | DEAD: +0.00002..+0.00004 vs exposure control (3/4)
2026-11-03 01:02 | loop-magpie | C1 16 Russ-YANG columns (box1_rgcols_val_c4) as a residual over combo6 | DEAD: -0.00000 (2/4, 1/4); J26c not worth a box
2026-11-03 01:18 | loop-magpie | C2 2-hop neighbour group-profile borrowing for light users (N, NB) | DEAD: +0.00001..+0.00005 (<= 3/4) over combo6
2026-11-03 01:18 | loop-magpie | C2 popularity-decile and skip-share group profiles | DEAD: -0.00000..-0.00014 global (within-cohort up, global down as J29)
2026-11-03 01:49 | loop-magpie | C2b cohort program (light users, rare items) | CLOSED: twin pipeline shows the same cohort loss ratios as real (h_len0 1.29 vs 1.34; items 1-2 clicks 1.18 vs 1.22) = estimator noise, not missing information
2026-11-03 01:49 | loop-magpie | C2b H1 share-only projection of cohort columns; share-only pool mix | DEAD: +0.00002 over plain, cohort columns not rescued
2026-11-03 01:49 | loop-magpie | C2b H2 clicker-agreement item concentration kappa | DEAD: rare-item within +0.005..+0.007 but global -0.00003..-0.00013
2026-11-03 01:49 | loop-magpie | C2b NB + clicker-centroid columns | BELOW BAR: +0.00008 (4/4) over combo9, post-hoc selection; not queued
2026-11-03 02:01 | loop-magpie | C3 order-only read-out (oproj) of cohort/within columns over combo9 (S3) | DEAD: max +0.00002 (2/4) over 54 rows; within order gains absorbed by combo9; conversion 0.08 global per unit within
2026-11-03 02:01 | loop-magpie | C3 S2 order-only blend of all within sources without S1 (box1) | DEAD: -0.00002 (1/4); every member within order below combo9
2026-11-03 02:02 | loop-magpie | C3B new decorrelated own-code family (MNL all-blocks, pairwise-diff / 10-slot GBDT frames, kNN, GB factorisation, first-event bagging) | DEAD/OCCUPIED: 16 measured points show gain needs ~0.815 standalone at rho ~0.90; nothing own-code within 0.01 except the exhausted L14 basin
2026-11-03 02:03 | loop-magpie | J40 re-audit (magpie half: L/B + Adarsh Q/H/R) | DONE: top Q49 (never run, needs laptop go), sphfit bundle, Q14 item2vec; posted to MESSAGES
2026-11-03 02:14 | loop-magpie | C4 scoring/submission mechanics, eval transductive structure, board-val shift | DEAD/CLEAN: combo8 zero ties; all label-free eval structure in production or null (item2vec = J40g); board - val +0.0134 +- 0.00008 over 10 uploads
2026-11-03 02:23 | loop-magpie | J40f sphfit-stage bundle (Q7 per-user weights, H5 per-item scale) | DEAD at the stage gate (box4): within ctrl 0.7930, bu 0.7931 (+0.0001), is 0.7930 (+0.0000) vs bar +0.0010; box2 independent run identical
2026-11-03 02:34 | loop-magpie | J40g Q14 SGNS item2vec block (+ L4 skips-as-negatives) residual over combo9 | DEAD (box1): sg16 -0.00005/-0.00011 (0/4), sg16l4 -0.00003/-0.00007; within rho vs combo9 0.693 but co-click order adds nothing
2026-11-03 02:34 | loop-magpie | J40e Q49 BPMF arm | STOPPED at step 0 (box1): BPMF vs WALS within rho 0.9574 > 0.95; WALS-16 arm pending
2026-11-03 02:45 | loop-magpie | C4b oracle substitution on twin v3 (light recipe) | DONE: true item taste +0.063, true user taste +0.060 (+0.044 vs mapped baseline), both +0.103, exposure +0.0056, c_u +0.0026, repeat 0; all-true = ceiling; twin-side fixes (K cut, MAP user, exposure priors, extra slates) do not transfer -> taste-estimator variants closed as a lever
2026-11-03 03:23 | loop-magpie | C5 taste-estimator tournament (twin): avg(sphfit, signed-ALS) vectors; real stage +0.0016..+0.0022 → J44 | CLAIMED
2026-11-03 03:23 | loop-magpie | C5 joint 11-way MNL U+V, WALS-16, sALS alone, avg(sphfit, FT), feature-union as taste estimators (twin cos/recipe below sphfit) | DEAD
2026-11-03 04:20 | loop-magpie | C5 E1-E4 (vMF posterior query, item-reliability query weights, plug-in/true c_u in sphfit, FT evidence regularisation): twin 1-10 cos -0.0002..+0.0006 vs bar +0.005 | DEAD
2026-11-03 04:20 | loop-magpie | C6 H3 sALS user factor in the user query (+0.0003 stage), H4 sphfit refit from the average (halves gain), H5 FT-side averaging (0 on top), per-bucket weights, 3-way averages | DEAD
2026-11-03 04:30 | loop-magpie | J46 avgsals K24 production family: +0.00140 standalone, over combo10 +0.00000 (absorbed); J47 net version pending | DEAD
2026-11-03 04:55 | loop-magpie | C7 light-history users: cohort-calibrated skip term in the user query (light buckets +-0.0005, gain only in heavy users and absorbable), H2/H3 below bar | DEAD
2026-11-03 05:20 | loop-magpie | C8 H8 sphfit/sALS disagreement + avg-vector columns as residual over combo9: R250 -0.00004 (1/4), R500 -0.00010 (0/4); rare within +0.004, global down | DEAD
2026-11-03 05:25 | loop-magpie | J47/J47d avgsals inside J26 nets: best single 0.81741 but over combo10 +0.00001 (absorbed, rho 0.973) | DEAD
2026-11-03 05:35 | loop-magpie | B10 eval-mix weighted blend fit (JOB-magpie-33, box1): -0.00002 weighted, blend +0.00001 (SE 0.00002) | DEAD
2026-11-03 05:40 | loop-magpie | J40e Q49 WALS-16 sibling of rgxg6 (re-audit): +0.00021 vs J24 base, over combo9 -0.00000 (1/4) | DEAD
2026-11-03 06:20 | loop-magpie | C9 between-event: user x time/day-type has-click lift (-0.00001), exposure-segment c_u prior (no segment structure, +0.00003 3/4), H3 not run | DEAD
2026-11-03 07:36 | loop-magpie | R1 twin fidelity: gaps = cold-start no-click (h_len 0) and item intercepts; both priced by combo9 (R1E -0.00001, R1I -0.00003) | DEAD
2026-11-03 08:06 | loop-magpie | R6 user/utility forms (multi-interest K=2..4, soft-max/max over history, distance, length-kept, recency half-life): all lose to mean direction by +0.009..+0.16 NLL on real held-out events | DEAD
2026-11-03 08:51 | loop-magpie | R8 item side: posterior-mean items (-0.0038 NLL, same axis as absorbed J46, -0.0009 on top), EM refit (+0.005), free sharpness (+0.009), higher-dim (+0.04..+0.07); transductive not run (rule; no new clicks) | DEAD
2026-11-03 09:36 | loop-magpie | R13 item-to-item transitions / 1h co-clicks from last 1-3 clicks: within 0.50-0.52, residual over combo9 0/4 | DEAD
2026-11-03 10:36 | loop-magpie | R15 generator identification (no public match; RecSim-NG-style MNL choice layer ~60%) + SARDINE boredom columns: no boredom (same-group recency raises CTR), residual over combo9 -0.00003 | DEAD
2026-11-03 09:35 | loop-magpie | R16 bootstrap-bagged sphfit (Poisson and Exp(1) WLB, x16, posterior-predictive taste mean): worse than the single R10 fit (-0.00207 vs -0.00235 NLL, box1) | DEAD
2026-11-03 09:35 | loop-magpie | R10+ variants (per-user c_u in denominator -0.00236 best; group-mix companions, separate warm beta ~0) — small, R10 swap closed at +0.00002 | DEAD
2026-11-03 22:35 | loop-magpie | R96 repeats beyond the 20-click window: only 123 recoverable val rows (0.03%) | DEAD
2026-11-03 22:35 | loop-magpie | R101 F24++ (a) cold priors / history gating, (b) c_u posteriors (incl. Fisher sd), drift prior, warm-up weight != 1, per-user beta (true sd ~0.12) | DEAD
2026-11-03 22:35 | loop-magpie | R101 delay-tempered f24 (c 4.5, tau 48 h): swap +0.000027 (3/4) on combo9 stand-in, eval-weighted +0.000014; probe P1 on the board (box2) | CLAIMED
2026-11-03 22:35 | loop-magpie | R102 per-user beta-binomial has-click event offset (no decay): +0.000049 (4/4) over combo9+0.07 f24 stand-in; real gate box2/box3 | CLAIMED
2026-11-03 22:35 | loop-magpie | R105 user x context has-click lift offset; R106 Jensen gap (+0.000008 4/4) / posterior variance of P(any) | DEAD
2026-11-03 22:37 | loop-magpie | R102 per-user beta-binomial has-click event offset: box3 real gate ADD +0.00003 (3/4), bootstrap P 0.99 -> combo15 (g 0.0198) | KEPT
2026-11-03 22:38 | loop-magpie | R107 time-based click rate event offset: +0.000008 (4/4) over f24 + R102 stand-in, below +0.000015 | DEAD
2026-11-03 22:52 | loop-magpie | R101 delay-tempered f24 (c 4.5, tau 48): board probes P1 -0.000006, P3-P2 -0.000009 (both <= 0); combo15 keeps plain fm_f24 | DEAD
2026-11-03 23:14 | loop-magpie | R109 item-side vMF posterior predictive at b14 (paired with f24 user samples): swap +0.000016..+0.000020 (3/4), at/under kill line +0.00002 | DEAD
2026-11-03 23:27 | loop-magpie | R114 slate-match event offset (mean/max cos of the slate to the user): +0.000018 on stand-in; osprey's R113 gate on P4 absorbs the source rawcos files (-0.00001) | DEAD
2026-11-03 23:27 | loop-magpie | R110 follow-ups: dual-role item intercept (corr with log imps -0.12 real / -0.18 twin) and c_u by warm-up count (twin shows the same rise: estimator artifact) | DEAD
2026-11-03 23:30 | loop-magpie | R110 item intercepts as the cause of the real-data posterior drift (box1 chains with b_i prior 0.2/0.3: cos(V, init) 0.790 = R45 without b_i; sd(b) stays at the prior) | DEAD
2026-11-03 23:40 | loop-magpie | R102b R102 with warm-up-bucket / empty-history covariate prior: swap -0.000013 (1/4) | DEAD
2026-11-03 23:46 | loop-magpie | R118 warm-up generator: taste same (cos 0.887 vs twin 0.883); repeat-source gap real +0.25 log-odds beyond twin but offset absorbed (+0.000001) | DEAD
2026-11-03 23:49 | loop-magpie | R119 Fable offset trio: user has-click lift by repeat-in-slate stratum (+0.000001), by session-start (-0.000008), item other-click slate rate (-0.000009) | DEAD
- 2026-11-04 00:25 UTC magpie R123 DEAD: warm-up likelihood weight in joint-MAP b14 + F24 IS; 1.0 optimal both sides (0.2-0.7, 1.5 all lose event has-click AUC on warm-up-heavy and other users).
- 2026-11-04 00:45 UTC magpie R137 DEAD (no change needed): F24 IS MC noise negligible; more runs / larger K do not move the P4 offset (+-2e-6).
- 2026-11-04 00:52 UTC magpie R138 DEAD (sub-bar): F24 W_ANY=0 has-click weight, independent replication of wolf: +0.000006 (3/4, P 0.74).
- 2026-11-04 00:55 UTC magpie: the R138 line above = S3-WANY (label clash with box1 R138 satisfaction).
- 2026-11-04 01:07 UTC magpie R142 CLAIMED (box3 gate): blend own event-mean ADD h*M (stand-in +0.000031 4/4 over combo9+f24+R102).
- 2026-11-04 01:32 UTC magpie R146 CLAIMED (box3 gate on P5): per-user beta f24 (beta_u = 14 exp(BUA z(log1p evidence))), stand-in SWAP +0.000052 (0.2) / +0.000061 (0.3) 4/4 P 1.00.
- 2026-11-04 01:33 UTC magpie R110(b) DEAD (box1 final 01:32): Langevin posterior with item intercepts, offset below the +0.0002 stop rule.
- 2026-11-04 01:49 UTC magpie R146 KEPT: per-user beta f24 SWAP confirmed on P5 (box1 +0.00009 4/4, box4 confirm halves); R147 WANY0 extra not confirmed.
- 2026-11-04 01:56 UTC magpie R148 (posterior-learned per-user beta) DEAD; R149 (item-side taste sharpness by exposure) DEAD.
- 2026-11-04 01:57 UTC magpie R150 DEAD: per-user outside constant by evidence in f24.
- 2026-11-04 02:27 UTC magpie R142 DEAD on P5 (box3). magpie R151 CLAIMED: per-user beta inside the f24 joint MAP (jb015bu03), stand-in +0.000023 over bu03, pending B176 gate.
2026-11-04 03:00 | adarsh (Fable round 2) | L1 NMF20-hard group x time-bucket CTR lift as a logit offset over P5 | PASS +0.000078 (4/4), re-check +0.000068/+0.000076; files in agent-exchange zip
- 2026-11-04 02:45 UTC magpie R151 KEPT (B176 +0.00001, P 0.98). R154 CLAIMED (posterior sd event offset, pending B176 gate).
- 2026-11-04 02:59 UTC magpie R155 DEAD: per-event age weighting in the f24 posterior.
2026-11-04 03:40 | adarsh (Fable round 3) | F3PM24 posterior-mean sphere items -> K24 exposure family, as JOB-adarsh-r8-1 (HIGH) | CLAIMED
- 2026-11-04 03:38 UTC magpie R154 DEAD: posterior-sd event offset lowers box3 FINAL joint by -0.000018.
2026-11-04 03:50 | adarsh (R8 builder) | B176 + L1 g20tb + L22 seg20 riders | KEPT: L1 +0.0000735 (7/8) over B176, L22 +0.0000328 (7/8 cum); submission_r8_b176_riders.csv / _L1only.csv
- 2026-11-04 04:04 UTC magpie Fable6 DEAD set: f24 posterior variants (EM, unnormalised U, contamination, zero-inflation, consistency beta, item intercepts in joint MAP, predictive-only beta); posterior saturated.
- 2026-11-04 04:05 UTC magpie R45 (Langevin posterior-predictive features) DEAD on real data (osprey: twin +0.024 -> real +0.0007 = count control).
- 2026-11-04 04:26 UTC magpie R146/R151 swap: val-confirmed but REVERSES on fresh day 6 (box5 R152, -0.00010) -> demoted, not in the next build. R162 one-sided beta CLAIMED (pending day-6 arm).
- 2026-11-04 04:35 UTC magpie R162 DEAD (one-sided per-user beta fails day 6, -0.000063); per-user-beta line closed (R146/R151 demoted, R162 dead).
- 2026-11-04 05:00 UTC (wolf) R146 ZFIX variant (val-fixed evidence z capped at p90) also fails day 6 (-0.000104); per-user-beta line stays closed.
2026-11-04 06:40 | adarsh | L1 over P7 with the day-6 leg as JOB-adarsh-r8-2; riders-on-B176 board 0.832729 (R146 demotion) | CLAIMED
- 2026-11-04 07:42 UTC magpie R165 DEAD: per-user has-click sensitivity to slate quality (no between-user spread; intercept = R102).
- 2026-11-04 07:44 UTC magpie R166 DEAD: slate-similarity-weighted R102.
- 2026-11-04 08:06 UTC magpie: the R166 line above = R166m (label clash with Marsellus R166 kitchen-sink members).
