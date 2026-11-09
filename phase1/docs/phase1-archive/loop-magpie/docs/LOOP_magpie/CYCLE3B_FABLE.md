# CYCLE 3B / Fable (magpie-fresh-eyes, 3 Nov 2026 ~02:30 UTC): is there a NEW strong-and-different FAMILY?

Board combo8 0.832342; combo9 val 0.81893 (18 families). Target 0.833 by 06:45 UTC = +0.0007..+0.0009 honest val over combo9.
Question for this cycle: a model trained end to end (not a column block) at >= ~0.810 standalone with within-event rho <= ~0.92 vs
combo9, the way rglgb was. Read-only: INSTRUCTIONS; box/{BRIEF,README,RESULTS,QUEUE J1-J40,MESSAGES,OSPREY,pretest.py,family.py,
gate.py,osprey_famw.py,easetest.py} and research_notes (fable R2, box3 fable5, osprey singles, literature scans 1-2) on claude-dev;
LOOP_CLAIMS on main; Adarsh's R5 RESULTS (Q45, Q9, Q14, H1, R7, rounds 14-15) and QUEUE Q49/Q50; local BIGSTEP/PANEL/CYCLE1-3/AUDIT/
error audit; RESEARCH_LOG §2-3. No compute, no git writes. Cycle 3 (order-only projection H1-H3) is NOT duplicated here.

## 0. Verdict first
**The corner is empty for own-code builds, and the record proves it rather than suggests it.** Every model in the team's history
that reached >= 0.810 standalone sits at within-event rho 0.95-0.98 vs the blend (same taste basin, same columns), and every model
at rho <= 0.92 is <= 0.806 standalone. The two exceptions came from one external pipeline (rglgb 0.8115/0.906, rggen 0.797/0.90) and
from one own-code estimator change (signed observed-only ALS -> l15_l14xm 0.813/~0.90, +0.00035), whose basin is now exhausted
(L2-L14, B9, B12, J33 "L14 absorbed by G6"). None of the seven family styles in the brief is both new and plausible at P >= 0.1;
the only item tonight with P >= 0.2 of a structural step is J15 (YASASHWI70 rebuild, running on box1), which is not mine. Below:
the gain law that makes this a theorem (§1), each proposed family against the record (§2), three long shots with exact specs
(§3), and what to do with the compute instead (§4).

## 1. The gain law, from the team's own (standalone, rho, gain) pairs
Within-event rho vs the base; gain = house/held-out delta when added to the base named. Base rises over time, so later rows face a
harder test; the pattern is the same at every base.

| family | alone | rho | base | gain | source |
|---|---|---|---|---|---|
| rglgb (Russ-YANG WALS+gen LGB) | 0.8115 | 0.906 | kl24 pool | **+0.0014** | R5 H1; binormal model predicted +0.00147 |
| rggen (gen_p alone) | 0.797 | 0.90 | rg pool | +0.00012 | R7 R6 |
| rggeng6 (gen head on G6, 7 seeds) | 0.806 | 0.898 | combo9 | -0.00001 | pretest_log 3 Nov |
| l15_l1xm (L1 signed ALS + expo head) | 0.8016 | 0.878 | pool+kept | +0.00016 | L15 |
| l15_l14xm (L14 sphere-ALS + expo head) | ~0.813 | ~0.90 | pool+kept | **+0.00035** | L22 (the one own-code structural step) |
| atu40 (ATU exp-40 full chain) | 0.8119 | 0.943 | pool+kept | +0.00000 | J6 |
| rgch (Russ-YANG choice head) | 0.8126 | 0.950 | pool+8 kept | +0.00001 | J14 |
| b3oo24 (outside-option FT backbone) | 0.8145 | 0.951 | pool+8 kept | +0.00004 net | B3 |
| rgxg6 (rg LGB + our expo + G6) | 0.8142 | 0.955 | pool+kept | +0.00014 add / +0.00022 replacing rgxe | J24 |
| J26 K24 (all-blocks MNL net) | 0.8171 | 0.966 | kept | +0.00026 first; K20 twin 0/48 in combo9 | J26/J30 |
| J18 (all-blocks GBDT) | 0.8168 | 0.968 | pool+kept | +0.00010; 2/48 in combo8 | J18/J39 |
| J13 (rg cols in our K24 bag) | 0.8166 | 0.969 | pool+8 kept | +0.00002 | J13 |
| J39 xm (MNL on the J18 frame, best single) | 0.8174 | 0.98 | combo8 | +0.00000 | osprey |
| q45 seq / knn / dae | 0.56 / 0.63 / 0.68 | 0.07 / 0.20 / 0.40 | tsfx24g pool | 0 (weight 0) | R5 Q45 |
| EASE / RP3beta (12k items), Riaz experts, H1di | 0.54-0.55 / 0.55-0.76 / 0.53-0.72 | 0.03-0.75 | pool | 0 | easetest, J6 |

Readings. (a) At rho 0.94-0.95 a family needs PARITY to add anything (atu40 at -0.006: 0; rgch at -0.005: 0). (b) At rho 0.966-0.98 even
+0.0005 of strength adds 0 once one member of that basin is in (J39, J13, J37/J38 seed bags). (c) The only rho <= 0.91 rows above 0.80 are
rglgb/rggen (external) and l15_l1/l14 (ALS-type item estimator with closed-form block solves; SGD fine-tunes from the SVD init never
leave the basin: A1/A2/A4 rho 0.97-0.98, D/q45seq/random inits 0.54-0.59). (d) To get +0.0007 from ONE family you need ~0.815 at
rho ~0.90, or two independent families at ~0.812 / 0.92. No own-code object has ever been within 0.01 of that point, and the Q45
reading explains why: strength needs the denoised low-rank taste geometry, and everything that estimates it well estimates the same
thing. Decorrelation at parity = a *different estimator path to the same geometry*, and the record now holds: SVD-init SGD softmax
(production), signed observed-only ALS (L1/L14), implicit-zero WALS (rg), joint MAP (A2/B9), logistic/Poisson/BPMF/pairwise/
click-only/HPF (dead at 0.73-0.80), exposure-likelihood (B12 dead), attention-weighted (B8 dead), frequency-scaled reg (B14 small).

## 2. The brief's seven family styles against the record
| # | style | what the record already says | rho expected | P(>= +0.0003 over combo9) |
|---|---|---|---|---|
| F1 | other public-pipeline styles (ideas only, no code) | rebuilding needs their code (J6 rule); every known repo is done or in flight: ATU/Riaz/H1di dead, Ife-Ojo blocked, **J15 YASASHWI70 running box1** (iALS start with clicks +/skips -, event-softmax with learned skip-mean multiple, per-user temperature, idg/tierw/fit: the one genuinely different estimator path tonight), J16 Shushanta blocked on permissions/licence. From the IDEA alone (no code) we cannot reproduce a pipeline faithfully enough to land in a different basin; our own rebuild of "WALS + choice head" = Q49/R5 (Adarsh) and rgch (0.950, 0) | n/a | J15 0.2 (+0.0001..+0.0004 if it lands at 0.812/0.94: see law (a)); anything else 0 |
| F2 | GBDT on pairwise within-slate differences as rows | a learner/objective swap on the same columns: lambdarank +0.00004, xendcg -0.00093 (r14), B17 11-way objective -0.0002..-0.0028, CatBoost/linear-tree rho 0.953 (J19). A pairwise frame discards every between-event pair (99.998% of AUC pairs), so it is an ORDER engine, and the only honest read-out is cycle 3's oproj; its within order will sit at rho ~0.97 vs combo9's | 0.96-0.98 | 0.05 (as a family); as a cycle-3 engine see §3 L2 |
| F3 | event-level rows, 10 slots as features | IIA holds (Q25, T1, b4 b2 crowding +0.0002 within); slate aggregates over 76 columns as a residual +0.00004 (Q9); EV block (max/lse/mean/rank/gap) is in every GBDT; a slot model has no weight sharing across slots, so it is strictly weaker than row-wise + EV. With a canonical slot order (sorted by a base score) it becomes an order-only re-ranker (cycle 3 territory) | 0.95-0.97 | 0.05-0.08; spec in §3 L1 as a hand-off |
| F4 | MNL/attention net over the 10 items with ALL blocks | **done**: J26 = r5b MNL exposure net with expo 51 + G6 35 + L14 b0 70 cols + cache taste features (0.8171, rho 0.966, largest combo9 weights); J39 = mg_head MNL on J18's 345-col frame (0.8174, rho 0.98, +0.00000 on combo8); osprey p1/p2: width/EMA/dropout/taste x exposure products <= 1e-4; the exposure branch being additive is NOT the ceiling. The nets do not use a subset any more | 0.97-0.98 | 0 |
| F5 | gradient-boosted factorisation | (a) high-cardinality ID categoricals in LightGBM = target encoding (OE/UCU/RATES/i_ctr in; b3 b1 36 raw counts -0.0001..-0.0003); (b) factorising a GBDT's residuals needs train-row OOF scores (none exist for any family: osprey's note) and at ~7 in-window clicks/user, 16/item the residual is the estimation noise the twin reproduces (C2b H0); (c) alternating MF <-> GBDT stages = residual ALS / anchored refinement (dead, RL §3, BIGSTEP area 5) | 0.95+ | 0.03 |
| F6 | kNN / memory-based at scale | q45knn 0.629 (item-item co-click cos within 0.61, user-kNN in click and exposure space; LightGBM on top); SGNS 0.746 within (Q14 near miss as a column); EASE/RP3beta 0.545 within on the 12k most-covered items (a J40 (b) proxy death, but the covered items are the popular ones where item-item should do best, and Riaz's EASE failed independently; coverage cannot close a 0.26 gap); clicker-centroid (item-kNN view) J29 dead; user-kNN in taste space is its user-side twin and the user side is at the exact-Bayes limit (T2). ~16 clicks/item is below what memory-based methods need | 0.2-0.6 | 0.02 (J40 owns the full-scale EASE re-test) |
| F7 | first-event-per-user targets with heavy bagging | first-only training -0.00029 as a replacement (R5 r8); eval-mix weights -0.00040; delay-matched targets 0 (BOX C); **osprey p4 OSPW=first is running exactly this as a separate family** on the K24 exposure frame (plus nc:0.3 / nc:3 / skip:0.3 / clickonly). Same columns -> rho ~0.96-0.97 (law (b)); seed bags of one recipe add +0.00001..+0.00003 (R7 R1, J37) | 0.96-0.97 | 0.05; not duplicated |

Also considered and not proposed (one line each, so the next cycle does not re-derive them): label augmentation "skipped now but
clicked by the same user within the frame window" as the training target (legal, train labels only; same columns -> rho ~0.97; every
target-design change measured -0.0003..0: r8, r14, W5; worth <= +0.0001 as a rider, not a family); local low-rank / LLORMA by exposure
group (generator is globally 8-D low-rank, T12: local models add variance; G6 already holds the nonparametric group view); choice-based
low-rank MNL with free U/V (= A2/B9, dead); BPR / view-enhanced eALS (= A1/A4/A2 basins, rho 0.97); FFM / GBDT-leaf LR (L24 +0.00004);
Procrustes-pooled multi-cutoff vectors (R2 1d: <= +0.0007 within = ~+0.0003 global at best, and J10's 3-fit average inside the head
gave 0); twin pre-training (twin knows nothing about real V); distillation of combo9 (teacher's information, no train-row scores);
no-click-event-only models (no positives; P(any) side at its ceiling, B2/T6/F4).

## 3. Three long shots with exact specs (ranked by EV x P; none is worth delaying an upload for)

### L1 (P 0.08, +0.0000..+0.00015 over combo9): slot-frame re-ranker, read out order-only -> HAND TO CYCLE 3 as an engine
- **Mechanism.** One row per event; the 10 candidates sorted by a canonical per-row key present on train and val (the cache's
  `postU_pclick` backbone column, or combo9's val values at scoring time only); features = the 10 sorted rows' top ~30 columns
  (taste sph_*/post*, ex_cos, G6 share/lift, in_hist_*, i_clk, ui_imp) + explicit differences slot_k - slot_1 for k = 2..10; label =
  sorted index of the clicked row (0-9) or 10 (no click). LightGBM multiclass-11, 7-15 leaves, lr 0.05, 300-600 rounds. Per-row score
  p = P(class = its sorted slot). What is new: joint features of all 10 rows enter one model with the permutation problem solved by
  the canonical order; everything else (Q9 aggregates, EV block, IIA tests) was row-wise with slate summaries.
- **Why it could differ.** Its within-event order is learned from cross-slot interactions the row-wise GBDT can only approximate
  through max/lse columns. Why it probably does not: IIA holds, so the generator's within-event order IS row-wise.
- **Pre-test (box1 or box4, ~20 min).** Frames = K24 caches days 1-3 (box4 `box/work/k24/v_Xtr.npy`, `v_cols.txt`, `v_Rtr.npy`,
  `v_ytr.npy`; ~1.6M rows -> ~160k events), val = `v_Xva.npy` rows (pool va_rowidx after the usual Rva alignment). Build the event
  frame with `np.argsort` per 10-row block on the key column, `X.reshape(-1, 10, F)[:, order]`, flatten + differences. Train 11-class
  LightGBM (`objective=multiclass`, `num_class=11`), write per-row `slot_va.npy` in pool order and `slot_Rva.npy`. Read-outs: (i)
  `python box/pretest.py --name slot --val slot_va.npy --val-rows slot_Rva.npy --base box/work/combo9/combo9_va.npy` (standalone
  will be ~0.80: the no-click class is weak between events; the house line is what counts); (ii) cycle 3's `oproj(combo9 values,
  order = slot_va)` on the same rows with the promotion/demotion count. **PASS: house >= +0.00010 (4/4) or oproj >= +0.00010 (4/4)
  with promotions > demotions. DEAD: both < +0.00005.** Leak: cache columns are as-of-cutoff; labels of the training frame only.

### L2 (P 0.05, +0.0000..+0.00010): pairwise-difference GBDT as the engine behind cycle 3's order-only projection
- **Mechanism.** Rows = every (clicked j, skipped i) pair of a clicked training-frame event, both orientations (x_j - x_i, 1) and
  (x_i - x_j, 0), on the same K24 cache columns (+ |diff| copies); binary LightGBM, 7 leaves, lr 0.03, 300 rounds. Score a val row by
  s_i = mean_j f(x_i - x_j) over its 9 slate partners; order only. It is the antisymmetric sibling of cycle 3's H3 (conditional-logit
  residual): H3 keeps combo9's log-shares as init and fits the within residual; L2 fits the full within order from scratch with
  pairwise interactions, which is what lambdarank does implicitly (and lambdarank was +0.00004).
- **Pre-test (box1, ~15 min; same inputs as L1).** Pairs from `v_ytr` blocks with one click (~1.0M pairs x 2); write `pw_va.npy`
  (= s_i) + `pw_Rva.npy`; read out ONLY via oproj (standalone is meaningless without S_e) and via `p = S0 * softmax_e(s)` through
  pretest.py (S0 = combo9's calibrated event sums as cycle 3 computes them). **PASS: oproj >= +0.00010 (4/4). DEAD otherwise;
  then F2 closes with H3's own result.** Leak: as L1.

### L3 (P 0.03, +0.0000..+0.0001; J40 owns it): full-catalogue EASE/EDLAE with a [clicks | skips] input block as a raw scorer
- Literature scan 1 idea 1 was only ever run on 12k items on the laptop (easetest.py docstring). On a box: X = 54,456 x 100,000
  ([clicks < C4 incl. histories | shown-not-clicked < C4]), target = clicks, B = (X'X + lam I)^-1 with zero diagonal on the click block
  (100k x 100k dense = 80 GB float64; use float32 + the Woodbury/Gram form on the 50k click block with the skip block as side
  features, ~25 GB), lam in {300, 2000, 10000}. Score = sum over the event's history items of B[h, candidate]. Read-out = Fable H2 bar
  on the 30,145 clicked pool events (`box/embtest.py` style): **PASS within >= 0.788 AND rho <= 0.93 vs the production sphere score,
  then mg_head (`LIN=<adapter>`) -> pretest.py.** Expected within 0.55-0.65 (q45knn's item-item cos 0.61 is the same object).
  Listed only because J40 flagged the 12k-item run as a proxy death; the P reflects that the proxy was on the easy items.

## 4. What to do with the compute instead (the honest allocation for 0.833 by 06:45)
1. **J15 gate vs combo9 the moment it lands** (box1; pretest.py on `yasashwi_va.npy`, then its sub-models: i12t/i12tf/i12t1, i12u, the
   raw iALS dot). It is the only object tonight with P >= 0.2 of landing in the corner, and law (a) says it needs ~0.812 at rho <= 0.94
   to be worth +0.0001..+0.0004. If its raw iALS dot shows rho <= 0.90 vs the sphere score on clicked events, run it through mg_head
   as an L-lineage (our head, their estimator basin) before gating their stack: that is how l15_l14xm got +0.00035 out of a 0.79 raw score.
2. **Cycle 3's H1 (oproj over the 2b arms) and H2's within-swap table** are the only tests tonight that can move combo9 by +0.0001..
   +0.0003 without a new basin; L1/L2 above are alternative engines for its H3 if H1 passes, not independent families.
3. Everything else in the family space (F2-F7, the §2 one-liners) is priced at <= +0.0001 x P <= 0.1; at 4 h to a gated final it cannot
   reach the board by 06:45 even on a PASS. Executors' idle cores are better spent on J40's few genuine proxy deaths (A1 oo e48
   0.7875/0.942 as a FULL K24 family with mg_head rather than a backbone swap; H5 per-item scale) and on the L19/L30 pick protocol.
4. Write into QUEUE J36: "new-family corner (>= 0.810, rho <= 0.92) closed for own code: 16 (alone, rho, gain) points, §1 CYCLE3B;
   reopen only for an external estimator basin (J15/J16) or a rho <= 0.90 raw score at within >= 0.788".

## 5. Leak and ownership notes
L1-L3 use cache columns as-of-cutoff, training-frame labels only, pool val labels only inside the house gate: the same status as
every gate. L1/L2 are handed to cycle 3 (order-only read-out is theirs); L3 to J40 (box3). F7 is osprey's p4; F1 is box1's J15.
Nothing here touches Adarsh's owned items (Q49 WALS/BPMF sibling, Q50 LightGCN, rglgb rinse) or any other team's code or files.
