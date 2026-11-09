#!/usr/bin/env python3
"""R157 box5 lane, DAY-6 gate = PREREG_R157 rule 2, committed BEFORE the d6 member prediction is read.
d6-P7 = REF + P7's components at C6, every g refit per house train half (coordinate ascent, 2 sweeps):
  REF = probit(rank(5-family d6 rank blend, box5_d6_blend5_va)); components (std; within ones demeaned): f24 (magpie_d6_f24), R102 (magpie_d6_r102),
  W6b (wolf_w6b_d6), gA5c (box1c_gA5comp_d6, x-multiplier grid), t_b14_max (box2_tb14max_d6), i_limp x i_ctr W (box1c d6), anti10c (box1c d6),
  cdm (jules d6). P7's r95 split offset has NO d6 version (rg-frame model) and is omitted (declared here, before the result).
M = probit(rank(member d6 prediction)), residualised on the fitted d6-P7 score of the same train half (the val gate's 'residual on P7'), z-scored;
ADD g * Z with g refit per train half on [-0.06, 0.06] step 0.0025 (rule 1's grid). Halves rng(0) on the d6 events, select {0,1}, confirm {2,3}.
PASS (rule 2) iff 4-half mean > 0 AND confirm-stitched 1000-event bootstrap P >= 0.85.
  python box/box5_r157_d6gate.py <member_d6_pred.npy>
"""
import sys

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

D = "box/work/box5_r152/"; M_ = "../box5_dl/d6/"; C = M_ + "clean/"
y = np.load(D + "box5_d6_y.npy").astype(int); N = len(y); NE = N // 10
pz = lambda c: norm.ppf(rankdata(np.asarray(c, np.float64).ravel()) / (N + 1))
REF = pz(np.load(D + "box5_d6_blend5_va.npy"))
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
std = lambda v: (v - v.mean()) / v.std()
ld = lambda f, within=False: std((lambda a: a - em(a) if within else a)(np.load(f).astype(np.float64).ravel()))
G = np.round(np.arange(-0.05, 0.4001, 0.01), 3); GR = np.round(np.arange(-0.05, 0.1001, 0.005), 4); GM = np.round(np.arange(-1.0, 3.01, 0.25), 2)
comps = [(ld(M_ + "magpie_d6_f24.npy"), G), (ld(M_ + "magpie_d6_r102.npy"), GR), (ld(M_ + "wolf_w6b_d6.npy"), G),
         (ld(C + "box1c_gA5comp_d6.npy"), GM * 0.02), (ld(M_ + "box2_tb14max_d6.npy"), GR), (ld(C + "box1c_gA_i_limp_x_i_ctr_W_d6.npy", True), GR),
         (ld(C + "box1c_anti10_add_d6.npy"), GR), (ld(M_ + "jules_cdm_meansim_d6.npy", True), GR)]
MZ = pz(np.load(sys.argv[1])); GG = np.round(np.arange(-0.06, 0.0601, 0.0025), 4)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(NE) < 0.5, 10); splits += [h, ~h]


def fitP7(tr):
    g = np.zeros(len(comps))
    for _ in range(2):
        for j, (c, grid) in enumerate(comps):
            rest = REF + sum(g[i] * comps[i][0] for i in range(len(comps)) if i != j)
            g[j] = max(grid, key=lambda v: AUC(y[tr], rest[tr] + v * c[tr]))
    return REF + sum(g[i] * comps[i][0] for i in range(len(comps)))


dl, gs, SA, SB = [], [], REF.copy(), REF.copy()
for k, tr in enumerate(splits):
    te = ~tr; A = fitP7(tr); b = np.polyfit(A[tr], MZ[tr], 1); Rz = MZ - np.polyval(b, A); Z = (Rz - Rz[tr].mean()) / Rz[tr].std()
    g = max(GG, key=lambda v: AUC(y[tr], A[tr] + v * Z[tr])); gs.append(float(g)); dl.append(AUC(y[te], A[te] + g * Z[te]) - AUC(y[te], A[te]))
    if k >= 2:
        SA[te] = A[te]; SB[te] = (A + g * Z)[te]
rb = np.random.default_rng(1); bs = np.array([(lambda i: AUC(y[i], SB[i]) - AUC(y[i], SA[i]))((e[:, None] * 10 + np.arange(10)).ravel())
                                              for e in (rb.choice(NE, NE) for _ in range(1000))])
p = (bs > 0).mean(); ok = np.mean(dl) > 0 and p >= 0.85
print(f"R157 box5 DAY-6 ADD on d6-P7 (5-family base): select [{dl[0]:+.6f} {dl[1]:+.6f}] | confirm [{dl[2]:+.6f} {dl[3]:+.6f}] | 4-half {np.mean(dl):+.6f}; "
      f"g {gs}; confirm-stitched boot P {p:.3f} p10 {np.percentile(bs, 10):+.6f} -> {'PASS (d6)' if ok else 'FAIL'}", flush=True)
