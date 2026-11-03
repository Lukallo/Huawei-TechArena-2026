# osprey (box6): single-model strength, running notes (3 Nov)

Base: J26 all-blocks MNL net (r5b_slatenet_expo.py via box/box3_mnlx.py; exposure branch = expo 51 + G6 35 + L14 b0 70 = 156 cols),
box6 K20 caches, val seed 0 = 0.81690 (seed 1 0.81689: seed noise ~2e-5 at a fixed config, so single-seed arm comparisons are fine).

## p1: capacity / regularisation (box/drivers/osprey_p1.sh) — SATURATED
Per-epoch val (8 epochs) and final:
| arm | per-epoch val | final | vs ctl |
|---|---|---|---|
| control (D 64, drop 0.1) | .81588 .81655 .81684 .81677 .81691 .81703 .81686 .81690 | 0.81690 | |
| EMA 0.999 | .81060 .81562 .81667 .81703 .81712 .81713 .81707 .81701 | 0.81701 | +0.00011 |
| D 128 + EMA | .81268 .81597 .81673 .81700 .81707 .81707 .81702 .81697 | 0.81697 | +0.00007 |
| DROP 0.2 | .81609 .81652 .81691 .81673 .81698 .81704 .81693 .81694 | 0.81694 | +0.00004 |
| D 128 | .81550 .81637 .81668 .81665 .81691 .81680 .81679 .81685 | 0.81685 | -0.00005 |
Reading: width, dropout and averaging move the net by <= 1e-4; every arm peaks at epoch 5-6 and gives back 1e-4 by epoch 8
(OneCycle schedule anneals to the end, so the last epochs overfit slightly). The ceiling is not capacity.
Structural note: in SlateNet the exposure inputs go through their own MLP whose scalar is ADDED to the candidate logit, so the
exposure / G6 / L14 block cannot interact with the cache taste features. p2 tests explicit taste x exposure products.

## p2: taste x exposure interaction block (box/osprey_inter.py, box/drivers/osprey_p2.sh) — DEAD; EMA + 6 epochs +0.00023
+30 cols on the exposure branch: 5 taste (sph_full, ft_full, svd_full_cos, mf_score, postU_pclick) x 3 exposure (ex_cos, ex1_17,
g_lpi), standardised on train, raw and event-centred products.
| arm | per-epoch val | final | vs ctl 0.81690 | vs its no-x twin |
|---|---|---|---|---|
| e6 = EMA 0.999, 6 epochs | .81114 .81579 .81676 .81706 .81714 .81713 | **0.81713** | **+0.00023** | |
| xe6 = x + EMA, 6 epochs | .81254 .81608 .81678 .81700 .81707 .81707 | 0.81707 | +0.00017 | -0.00006 vs e6 |
| xe = x + EMA, 8 epochs | ... .81708 .81707 .81702 .81694 | 0.81694 | +0.00004 | -0.00007 vs EMA (p1) |
| x | .81589 .81607 .81615 .81666 .81685 .81684 .81680 .81679 | 0.81679 | -0.00011 | -0.00011 vs ctl |
Reading: explicit taste x exposure products cost 6-11e-5 in every pairing, so the additive exposure branch is NOT the ceiling
(the slate encoder already gets what it needs from the cache taste cols). The one gain is EMA with the run ended at the p1
peak (6 epochs): +0.00023 seed 0, +0.00013 seed 1 (0.81702 vs 0.81689): ~+0.00018, 25% less compute.

## J39 = J18m (box3 Fable-5 pick 1): mg_head MNL arm on the J18 all-blocks frame — strongest single, DEAD on combo8
box6 K24 J18 worktree (loop-magpie@d874297; J22b frame + expoBg6: 345 cols, 3.16M rows), MNL=1 MNL_SEEDS=3 NSEED=1 NR=600, 6 min,
23.3 GB. Val: x 0.81658, **m 0.81701** (bar 0.8160 ok), **xm 0.81736** (+0.00078 over x; bar +0.0005 ok): the best single model
we have (J26 K20 0.81710, J18g6 4-seed 0.81682). Gates on the exact combo8 set (16 families from box2_combo8_repro.zip, every file
md5-checked against its md5.tsv; box/drivers/box6_gate.sh, house refit):
| candidate | base | alone | rho vs base | house |
|---|---|---|---|---|
| m  | pool + combo8 (16) | 0.81704 | 0.977 | +0.00000 (2/4) |
| xm | pool + combo8 (16) | 0.81739 | 0.982 | +0.00000 (3/4) |
| m  | combo8 - box2_j18g6x (15) | 0.81704 | 0.976 | +0.00000 (3/4) |
| xm | combo8 - box2_j18g6x (15) | 0.81739 | 0.981 | +0.00000 (2/4) |
| box2_j18g6x (reference) | combo8 - box2_j18g6x (15) | 0.81691 | 0.979 | -0.00000 (1/4) |
**Reading (the important one): combo8 has absorbed the all-blocks feature space.** J18g6 itself is worth 0 to its own combo (weight 2/48),
and +0.0005 of single-model strength in that space (J39 xm) still adds 0. So "stronger single -> combo" fails once the single's
rho vs the combo is >= ~0.975; what moves combo8 is information it lacks (rho vs combo8 <~0.96), not strength.
Implication for osprey: stop polishing J18/J26 (p1, p2, J39 all say the same); look for models that rank differently.

## Pivot (laptop 01:45): 'strong but DIFFERENT' = alone >= 0.810 AND within rho <= 0.95 vs combo9. Screens use a local, md5-checked
copy of the exact combo9 set (18 fam, box2_combo9_repro.zip) via box/drivers/box6_gate.sh.

## p3: objective on the same J26 inputs (box/drivers/osprey_p3.sh) — DEAD
EMA 0.999, 6 epochs, seeds 0/1, J26 K20 arm-a inputs.
| arm | val s0 / s1 | 2-seed alone | rho vs combo8 | house on combo8 |
|---|---|---|---|---|
| LOSS=bce | 0.81648 / 0.81646 | 0.81661 | 0.980 | +0.00000 (0/4), weight 0/48 |
| LOSS=bce + JRC=1 (11-way term) | 0.81348 / 0.81357 | 0.81369 | 0.980 | -0.00001 (0/4) |
Reading: on identical inputs the loss barely changes the ranking (rho 0.98 to the combo either way). Decorrelation has to come
from what the model sees or how rows are weighted, not from the loss. -> p4.

## p4: data weighting / training populations on the production K24 exposure family (box/osprey_famw.py) — DEAD
family.py unchanged + a rows/weights hook; SEEDS 1,2; reference = plain family on the same cache (mg_b17_m0) 0.81436. Gated ADDED
to the exact combo9 set (pool val there 0.81825 fixed-weight).
| arm | rows | bag val | n* | alone | rho vs combo9 | house on combo9 |
|---|---|---|---|---|---|---|
| no-click slates w 0.3 | all | 0.81269 | 600/140 | 0.81272 | 0.970 | +0.00000 (0/4), w 0 |
| no-click slates w 3 | all | 0.81265 | 130/160 | 0.81269 | 0.966 | +0.00000 (0/4), w 0 |
| in-slate skips w 0.3 | all | 0.81239 | 70/100 | 0.81243 | 0.965 | +0.00000 (0/4), w 0 |
| first event per user per frame | 1.27M of 3.16M | 0.81416 | 260/280 | 0.81420 | 0.968 | +0.00000 (0/4), w 0 |
Reading: reweighting costs ~0.0017 of strength and only reaches rho 0.965; the eval-population subset keeps the strength on 40% of
the rows (0.81420 vs 0.81436) but ranks the same. Same as box3's J40c (delay48 rho 0.942 but weak; evalw rho 0.951, weight 0).

## Synthesis after p1-p4 + J39 (3 Nov ~02:25 UTC)
Every model on OUR feature frame ranks like combo9 (rho 0.965-0.98) whatever its learner, capacity, loss, weighting or target
population; at that rho even +0.0005 of single-model strength is worth 0 to the combo. combo9's diversity came from inputs, not
learners: L1/L14 signed-ALS (rho ~0.85 alone), exposure / G6 blocks, and the outside Russ-YANG lineage (rglgb rho ~0.91; rgxg6 the
best recent swap). So the remaining structural lever is NEW INFORMATION, i.e. an input block or lineage combo9 doesn't contain:
- the outside YASASHWI70 lineage (J15: built and prepared, blocked only on Luka's permission to run outside code on some box);
- a new estimator of the user/item vectors that is not ALS/SVD/sphere-FT (the WALS lesson again), screened by rho vs combo9
  BEFORE a family is built.

## p5 = J41: graph propagation on the signed click/skip graph (box/osprey_graph.py) — STOP at the screen
Training-free GF-CF / linear-LightGCN form, graph as of C4 (clicks: histories + clicked train rows < C4, deduped, binary, 737,954
edges; skips: shown-not-clicked train rows < C4, capped at 3, 3,653,151 edges), symmetric degree normalisation, 3-hop item-item
scores per val row; 82 s, 1.6 GB. Base = combo9 val (box2_combo9_va.npy; within 0.8067, AUC 0.81893).
| column | within-slate AUC | AUC | within rho vs combo9 |
|---|---|---|---|
| g_cc (co-clickers clicked i) | 0.5940 | 0.5959 | +0.263 |
| g_cs (co-clickers skipped i) | 0.5471 | 0.5501 | +0.059 |
| g_sc (co-skippers clicked i) | 0.5685 | 0.5611 | +0.078 |
| g_ss | 0.5311 | 0.5197 | +0.018 |
| g_sig = z(cc) - z(cs) | 0.5332 | 0.5302 | +0.063 |
Residual over combo9 (cross-fitted LightGBM from combo9's calibrated init, gate folds): g_cc+rk -0.00002 / -0.00004 (R250/500),
signed block -0.00005 / -0.00010, all graph cols -0.00005 / -0.00009.
Reading: decorrelated (rho 0.02-0.26) but far too weak (within 0.59 vs the 0.80 bar). The click graph is sparse (~15 clicks per
item), so item-kNN neighbourhoods are noise at this depth; propagating further smooths toward the low-rank (SVD/ALS) view combo9
already has, and a trained LightGCN is MF with a graph prior. STOP per the screen rule; no family build.

## p6: impression-aware user profiles in fixed bases (box/osprey_profiles.py; laptop 02:29 lead, cheap version) — DEAD
box3_g6.py bases exec'd unchanged (L1 taste Qn K16 at C4; exposure-SVD Fi K24). Profiles from pre-C4 clicks (98% of users) and
skips (92%); 109 s, 2.2 GB.
| column | within | AUC | rho vs combo9 |
|---|---|---|---|
| ta_c (taste click profile) | 0.7737 | 0.7707 | +0.816 |
| ta_s (taste SKIP profile) | 0.4797 | 0.4806 | -0.062 |
| ta_cs (click - skip) | 0.7702 | 0.7566 | +0.819 |
| ex_c (exposure click profile) | 0.5774 | 0.5877 | +0.177 |
| ex_s / ex_cs | 0.5558 / 0.5561 | | +0.144 / +0.106 |
Residual over combo9: taste skip block -0.00008 / -0.00017 (R250/500), exposure click block -0.00010 / -0.00019, all -0.00005 / -0.00014.
Reading: in a fixed basis the skip set carries no taste signal (0.48) and subtracting it hurts; the signed ALS already takes the
useful part. The TRAINED version (user = mean clicked vecs + learned multiple of the skip mean, 11-way softmax, per-user temperature)
is J15's YASASHWI70 taste model: osprey gates it (J15 step 5) when box1's final lands; box/osprey_yasmap.py maps its saved outputs to
rowids without running their code.

## J15 step 5: YASASHWI70 sub-models gated vs combo9 (osprey) — all DEAD
Inputs: box1's VAL world (box-results box1_yas_v4_<variant>_1737676800_0.npy, data_v4 frame = pool val rows). Mapped without their
cache or code: their World orders rows by event (train events first); data_v4/evaluation.csv is event-contiguous, so eval row r sits
at World index n_train_rows + r (checked: indices are exactly 3,928,310 + [0, 479,089], unique); then data_v4/val_rowids.csv -> pool
va_rowidx. Gate: box/drivers/box6_gate.sh vs the exact combo9 set.
| variant | alone | rho vs combo9 | house | weight |
|---|---|---|---|---|
| stack8 | 0.80921 | 0.927 | -0.00000 (0/4) | 0.2 |
| i12tf / i12t / i12t1 (tier + degree [+ refit]) | 0.80474 / 0.80408 / 0.80407 | 0.910 / 0.910 / 0.909 | -0.00000..-0.00001 | 0.5 |
| i12l / i12u / i12s2 / i12a / i13u | 0.8026-0.8033 | 0.905-0.909 | -0.00001 | 0.2-0.5 |
| i12b / i12c | 0.80179 / 0.80071 | 0.900 / 0.899 | -0.00000 / +0.00000 | 0.5 / 0 |
| t7a / i11u / t3c / d12a / d12drop | 0.7902-0.7980 | 0.876-0.892 | ~0 | 0-0.2 |
| n40 | 0.77913 | 0.828 | +0.00000 | 0 |
| iaf / iafu / iaf2 (iALS dot) | 0.77701 / 0.77565 / 0.77321 | 0.812 / 0.811 / 0.804 | ~0 | 0-0.2 |
Reading: the outside lineage IS decorrelated (iALS dot rho 0.80, the most different families screened tonight) but 0.004-0.04 weaker
than combo9's members, and at that strength the refit gives them <= 0.5/48. Same lesson from the other side: 'different' without
'strong' is absorbed too. Nothing tonight met both bars (alone >= 0.810, rho <= 0.95).

## J44: J40d rare-item cols (clicker centroids + full 50k EASE) in the J21 G6 head — FAIL as a replacement (absorbed)
box5_j40d_cols.py unchanged on box6 K24 (LAM 1000; 7 cutoffs, ~5 min / 20 GB each), merged with expoBg6 (42 + 7 = 49 extra cols),
J21 head recipe (box2_jg_head.sh: LIN=l14, NSEED 6, MNL_SEEDS 3) in osprey's K24 worktree, 11 min val.
Val: x 0.81546, m 0.81657, **xm 0.81669 (J21 xm 0.81423: +0.0025 standalone)**. Gates on the exact combo10 set (18 fam, md5-checked):
| candidate | base | alone | rho vs base | house |
|---|---|---|---|---|
| J44 xm | combo10 - J21 (17) | 0.81672 | 0.972 | +0.00002 (4/4), w 6.2 |
| J44 m  | combo10 - J21 (17) | 0.81659 | 0.968 | +0.00004 (3/4), w 7.5 |
| J21 itself (reference) | combo10 - J21 (17) | 0.81426 | **0.946** | +0.00001 (2/4), w 4.8 |
| J44 xm | combo10 (18) | 0.81672 | 0.973 | +0.00001 (3/4) |
Net replace = +0.00001 (xm) / +0.00003 (m), under the +0.00005 ship-instead bar; no finals. Reading: combo10 already holds the J40d
information (box5_j40dk16 at 16/48), and adding it to J21 moves combo10's most decorrelated heavy member (rho 0.946) toward the rest
(0.972): stronger alone, less useful in the mix. Cross-pollinating an already-included block is absorbed. Val files on box-results:
box6_j44_{l14hg6rxm_va, l14hg6rm_va, l14hg6r_Rva}.npy (K24 v_Rva rows).

## p7: light users' impressions as weak negatives in a per-user taste solve (box/osprey_lightneg.py; box3 R3 suggestion) — DEAD
Item vectors fixed = box6 K24 sphfit sphere-8 at C4; per-user closed-form ridge u = (C + WS S + LAM I)^-1 (c - WS A s) over pre-C4
clicks (828,387, deduped) and skips (3,681,091); 9 s, 4.4 GB. Within-slate AUC by history length (clicked val events: h1-4 3,560,
h5-9 5,989, h0 243, all 30,145); combo10: h1-4 0.7373, h5-9 0.7855, h0 0.5711, all 0.8066.
Best per LAM (h1-4 / h5-9 / all): LAM 3 clicks-only 0.7257 / 0.7743 / 0.7929; LAM 3 WS 0.1 A 0.3 0.7248 / 0.7748 / 0.7939;
LAM 1 WS 0.1 A 0.3 0.7250 / 0.7744 / 0.7919; strong skips (WS 0.3, A 1) 0.6816-0.7073 in h1-4.
Reading: skips never help the light-user cohort (best = clicks-only) and strong skip weight hurts; even the best solve is -0.0116
under combo10 in-cohort (bar +0.002). Confirms R3's caveat: light users are at the Bayes limit of their own data (clicks AND
impressions). No residual gate run (fails the in-cohort bar by 0.014).
