#!/usr/bin/env python3
"""R157 d6 SWAP read (pre-declared box5 05:20): d6-P7 (box5_r157_d6gate.py's base: 5-family d6 rank blend + P7's components at C6, g's refit
per house train half) + g * z(pr(new) - pr(old)), pr = probit(rank), g on [0, 0.3] step 0.01 per train half; select {0,1} / confirm {2,3};
confirm-stitched 1000-event bootstrap. Reported as the day-6 analogue of the val swap; PASS = both confirm > 0 and P >= 0.85.
  python box/box5_r157_d6swap.py <new_d6_pred> <old_d6_pred>
"""
import sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
src = open("box/box5_r157_d6gate.py").read().split("MZ = pz(")[0]; exec(src)
new, old = pz(np.load(sys.argv[1])), pz(np.load(sys.argv[2])); Z = (new - old); Z = (Z - Z.mean()) / Z.std()
GS = np.round(np.arange(0, 0.3001, 0.01), 3)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(NE) < 0.5, 10); splits += [h, ~h]
dl, gs, SA, SB = [], [], REF.copy(), REF.copy()
for k, tr in enumerate(splits):
    te = ~tr; A = fitP7(tr) + 0.0; Ao = A  # the d6-P7 score of this train half
    g = max(GS, key=lambda v: AUC(y[tr], A[tr] + v * Z[tr])); gs.append(float(g)); dl.append(AUC(y[te], A[te] + g * Z[te]) - AUC(y[te], A[te]))
    if k >= 2:
        SA[te] = A[te]; SB[te] = (A + g * Z)[te]
rb = np.random.default_rng(1); bs = np.array([(lambda i: AUC(y[i], SB[i]) - AUC(y[i], SA[i]))((e[:, None] * 10 + np.arange(10)).ravel()) for e in (rb.choice(NE, NE) for _ in range(1000))])
p = (bs > 0).mean(); ok = dl[2] > 0 and dl[3] > 0 and p >= 0.85
print(f"R157 d6 SWAP (new - old member) on d6-P7: corr(new, old) {np.corrcoef(new, old)[0, 1]:.4f}; select [{dl[0]:+.6f} {dl[1]:+.6f}] | confirm [{dl[2]:+.6f} {dl[3]:+.6f}] | "
      f"4-half {np.mean(dl):+.6f}; g {gs}; boot P {p:.3f} p10 {np.percentile(bs, 10):+.6f} -> {'PASS' if ok else 'FAIL'}", flush=True)
