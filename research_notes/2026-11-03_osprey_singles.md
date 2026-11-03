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

## p2: taste x exposure interaction block (box/osprey_inter.py, box/drivers/osprey_p2.sh) — running
+30 cols on the exposure branch: 5 taste (sph_full, ft_full, svd_full_cos, mf_score, postU_pclick) x 3 exposure (ex_cos, ex1_17,
g_lpi), standardised on train, raw and event-centred products. Arms: x, x+EMA, EMA 6 epochs, x+EMA 6 epochs.
