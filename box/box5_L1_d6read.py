#!/usr/bin/env python3
"""Independent d6 read of box4's L1 (JOB-adarsh-r8-2) on the 5-FAMILY rank-blend d6 base (box5 R152's d6-P7: blend5 + P7's components at C6,
all g's refit per house train half; box5_r157_d6gate.py's fitP7), ADD g * L1_d6 RAW (as box4: logit-scale lift, no z-score), g per train half on
the pre-registered grid [0, 0.4] step 0.01; select {0,1} / confirm {2,3}; confirm-stitched 1000-event bootstrap. Corroboration only (box4's read
on the single-family base is the gate of record).  python box/box5_L1_d6read.py <box4_L1_d6.npy>
"""
import sys
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
src = open("box/box5_r157_d6gate.py").read().split("dl, gs, SA, SB = ")[0]; exec(src)   # base + fitP7 (MZ there is computed from argv[1] and unused)
L = np.load(sys.argv[1]).astype(np.float64).ravel(); assert len(L) == N
GS = np.round(np.arange(0, 0.4001, 0.01), 3)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(NE) < 0.5, 10); splits += [h, ~h]
dl, gs, SA, SB = [], [], REF.copy(), REF.copy()
for k, tr in enumerate(splits):
    te = ~tr; A = fitP7(tr); g = max(GS, key=lambda v: AUC(y[tr], A[tr] + v * L[tr])); gs.append(float(g)); dl.append(AUC(y[te], A[te] + g * L[te]) - AUC(y[te], A[te]))
    if k >= 2:
        SA[te] = A[te]; SB[te] = (A + g * L)[te]
import os
_HE = [np.flatnonzero(~splits[h][::10]) for h in (2, 3)]
def _boot(sb, sa, BS):   # BOOTMODE=perhalf: AUC delta within each confirm test half on the resampled events, averaged (no cross-half score comparison)
    if os.environ.get("BOOTMODE", "stitched") != "perhalf":
        return np.array([(lambda i: AUC(y[i], sb[i]) - AUC(y[i], sa[i]))((e[:, None] * 10 + np.arange(10)).ravel()) for e in BS])
    rh = [np.random.default_rng(11 + h) for h in range(len(_HE))]   # resample len(ev) events WITHIN each half (fix: was NE draws = 2x the half)
    return np.array([np.mean([(lambda i: AUC(y[i], sb[i]) - AUC(y[i], sa[i]))((ev[r.integers(0, len(ev), len(ev))][:, None] * 10 + np.arange(10)).ravel())
                              for ev, r in zip(_HE, rh)]) for _ in BS])
rb = np.random.default_rng(1); bs = _boot(SB, SA, [rb.choice(NE, NE) for _ in range(1000)])
print(f"L1 d6 ADD on d6-P7 (5-family base, P7 comps refit per half): select [{dl[0]:+.6f} {dl[1]:+.6f}] | confirm [{dl[2]:+.6f} {dl[3]:+.6f}] | 4-half {np.mean(dl):+.6f}; "
      f"g {gs}; boot[{os.environ.get('BOOTMODE', 'stitched')}] P {(bs > 0).mean():.3f} p10 {np.percentile(bs, 10):+.6f}", flush=True)
