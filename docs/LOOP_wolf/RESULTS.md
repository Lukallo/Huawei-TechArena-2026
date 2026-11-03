# loop-wolf results (newest last). Screen = diag/wolf_screen.py on the fixed P2 val side (house halves, 1000-event bootstrap).

## W0 harness check (23:10)
R102 on combo14a: +0.0000297 [4.8 3.8 5.0 -1.7] 3/4, g 0.02, P 0.988, p10 +1.95e-5 = box3's formal gate. F24 rebuilt here
(joint MAP b14 from sphfit_c1737676800_k24_r10 start, mg_r101_f24pp.py): row corr 0.993 with fm_f24, on P2 g -> 0 (sanity).
F24 itself as a swap (P2 - 0.07 F24 base): +0.0000825 [4.1 12.0 10.5 6.5] 4/4, g 0.07, P 0.994.

## W1 item-side posterior predictive (F24's mirror) — DEAD (23:25, diag/wolf_itempp.py)
Users at joint MAP, item v ~ vMF Laplace (kappa median 85), IS over the item's impressions < C4 + warm-ups (ESS median 45), MC
over slate item samples. Alone 0.78733 (plug-in 0.78632; F24 0.79109). Row corr F24 0.952, event corr 0.803.
On P2: ADD g 0 on all halves (+0.0000000); MEAN -0.0000058. As a SWAP for F24: -0.0000029 (2/4), P 0.785.
Reading: the user-side integration is what carries F24, item uncertainty adds nothing.

## W2 multi-click propensity — DEAD by construction
Every train event has 0 or 1 click (254,801 / 432,023 events): E[#clicks] = P(any) = R102.

## W3 per-user popularity / CTR slope over the MNL — DEAD (23:40, diag/wolf_popslope.py)
delta_u = shrunk Newton step of the user's slope on log(1+item clicks) / logit item CTR beyond the MAP MNL share, x within-slate
centred feature. sd(delta) 0.17 / 0.13. On P2 (neg grid allowed): lpop g 0 (3 halves), -0.0000051; lctr -0.0000130. Members have it.
