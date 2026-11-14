# Results: concentration check, fit 6 Jan -> test 8 Jan (run after PREREG.md was written)
Script: eval_conc.py (lane A seed bag 0,1,2; full run ~2 min, <1 GB). Raw output: RESULT.txt (copied below).
Inputs: cut/ (6 Jan feedback only, t < 1736208000) -> wt-appeal/venue/solution/prepare.py -> mk/, ex/.

## Verdict by the pre-registered bars: NO CHANGE
- No setting clears dV >= 2 SE vs alpha 0 (best: cap 10% +0.020 +- 0.017, z 1.2; cap 5% +0.013 +- 0.017, z 0.8).
- alpha 1 top items regress hard: retention (log-lift 8 Jan / log-lift 6 Jan) 0.37 plain, 0.42 dctr (< 0.5 bar).
  One item (..144fe6d73ecf, 23 impressions on 6 Jan, CTR 0.52) takes 91% (plain) / 97% (dctr) of rows; 8 Jan it is
  2/22 = 0.091 (lift 1.8x), below the alpha 0 offers' average (0.095).
- Within-slate AUC does favour the blend strongly (dctr a1 +0.027 +- 0.004, z 6.3), and CTR-ranked items as a group
  keep about 2/3 of their lift (top-50 by 6 Jan CTR: lift 3.2x -> 2.2-2.3x). Appeal is real; the argmax collapse onto
  1-3 thinly supported items is the problem, not the prior.

## Raw output
```
rows 33494 (8 Jan events), users 4998; clicked slates 4983; seeds [0, 1, 2]; base CTR 6 Jan 0.1312 8 Jan 0.0497
setting           V=ctr8          dV vs a0    AUC        dAUC vs a0   cov #items  top1 top10 imp8 med thin<20
a0                0.0946 +0.0000+-0.0000(z+0.0) 0.5846 +0.0000+-0.0000(z+0.0) 0.999    174 0.219 0.907       22   0.436
a0.5_plain        0.0790 -0.0156+-0.0434(z-0.4) 0.6086 +0.0240+-0.0040(z+6.0) 1.000      6 0.854 1.000       22   0.134
a1_plain          0.0830 -0.0116+-0.0465(z-0.3) 0.6080 +0.0234+-0.0043(z+5.4) 1.000      3 0.909 1.000       22   0.088
a0.5_dctr         0.0857 -0.0089+-0.0470(z-0.2) 0.6142 +0.0296+-0.0041(z+7.3) 1.000      6 0.918 1.000       22   0.062
a1_dctr           0.0893 -0.0053+-0.0500(z-0.1) 0.6120 +0.0274+-0.0043(z+6.3) 1.000      3 0.971 1.000       22   0.020
a1_dctr_cap5      0.1073 +0.0127+-0.0167(z+0.8) 0.6120 +0.0274+-0.0043(z+6.3) 1.000    343 0.050 0.500       23   0.373
a1_dctr_cap10     0.1149 +0.0203+-0.0168(z+1.2) 0.6120 +0.0274+-0.0043(z+6.3) 1.000     43 0.100 0.938       25   0.226

PERSISTENCE top 10 items by offer share, a1_plain (lift = CTR / that day's global CTR; raw CTRs)
  item          share  imp6   ctr6  lift6  imp8   ctr8  lift8
  144fe6d73ecf  0.909    23  0.522   3.98    22  0.091   1.83
  b4f4fce6d16a  0.088    24  0.500   3.81    15  0.000   0.00
  7805e1d9a3f8  0.003    28  0.464   3.54    26  0.115   2.32
  offer-weighted top-10: ctr6 0.520 (lift 3.96) -> ctr8 0.083 (lift 1.67); retention log-lift8/log-lift6 = 0.37

PERSISTENCE top 10 items by offer share, a1_dctr (lift = CTR / that day's global CTR; raw CTRs)
  item          share  imp6   ctr6  lift6  imp8   ctr8  lift8
  144fe6d73ecf  0.971    23  0.522   3.98    22  0.091   1.83
  b4f4fce6d16a  0.020    24  0.500   3.81    15  0.000   0.00
  7805e1d9a3f8  0.009    28  0.464   3.54    26  0.115   2.32
  offer-weighted top-10: ctr6 0.521 (lift 3.97) -> ctr8 0.089 (lift 1.80); retention log-lift8/log-lift6 = 0.42

PERSISTENCE top 10 items by offer share, a0 (lift = CTR / that day's global CTR; raw CTRs)
  item          share  imp6   ctr6  lift6  imp8   ctr8  lift8
  b4f4fce6d16a  0.219    24  0.500   3.81    15  0.000   0.00
  71ee20e9b17e  0.189    32  0.344   2.62    28  0.179   3.59
  144fe6d73ecf  0.189    23  0.522   3.98    22  0.091   1.83
  3bd70935daa9  0.084    36  0.306   2.33    15  0.133   2.68
  61b2f8074fbd  0.066    35  0.343   2.61    17  0.176   3.55
  1b945b916cc1  0.064    34  0.353   2.69    29  0.034   0.69
  81f1336e307f  0.057    35  0.343   2.61    23  0.087   1.75
  7805e1d9a3f8  0.021    28  0.464   3.54    26  0.115   2.32
  fb3ad2dc19d1  0.014    33  0.333   2.54    32  0.156   3.14
  1f275efdd66e  0.005    30  0.400   3.05    30  0.167   3.35
  offer-weighted top-10: ctr6 0.418 (lift 3.19) -> ctr8 0.095 (lift 1.91); retention log-lift8/log-lift6 = 0.56
top-10 by 6 Jan plain CTR: ctr6 0.472 (lift 3.60) -> ctr8 0.108 (lift 2.18), imp6 214 imp8 194
top-50 by 6 Jan plain CTR: ctr6 0.419 (lift 3.20) -> ctr8 0.114 (lift 2.29), imp6 987 imp8 877
top-10 by 6 Jan dctr CTR: ctr6 0.480 (lift 3.66) -> ctr8 0.123 (lift 2.48), imp6 198 imp8 162
top-50 by 6 Jan dctr CTR: ctr6 0.412 (lift 3.14) -> ctr8 0.108 (lift 2.17), imp6 1024 imp8 953
```
