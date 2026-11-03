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
