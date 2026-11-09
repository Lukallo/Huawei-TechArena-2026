#!/usr/bin/env python3
"""R157 box5 lane, VAL gate exactly as pre-registered (box/final/PREREG_R157.md rule 1), committed BEFORE the result is read:
SWAP-proxy on P7: S = probit(rank(P7_va)) + g * z(M - proj of M on P7), M = probit(rank(R157 4-seed member, pool va order)).
Projection target: P7's shipped val side (box2_PROBE_P7_va.npy) as the stand-in for P7's member blend (its member-blend val side is not
on a release; the residual of M on the full P7 score is the stricter version: it also removes what the offsets already carry).
g refit per house train half on [-0.06, 0.06] step 0.0025; halves rng(0), 2 reps x 2, events intact; SELECT {0,1}, CONFIRM {2,3}.
PASS iff both confirm deltas > 0 AND confirm-stitched 1000-event bootstrap P >= 0.85 AND p10 > 0.
  python box/box5_r157_gate.py <P7_va.npy> <member_va.npy>
"""
import sys

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); N = len(y); E = N // 10
pz = lambda c: norm.ppf(rankdata(np.asarray(c, np.float64).ravel()) / (N + 1))
REF = pz(np.load(sys.argv[1])); M = pz(np.load(sys.argv[2]))
b = np.polyfit(REF, M, 1); R = M - np.polyval(b, REF); Z = (R - R.mean()) / R.std()
G = np.round(np.arange(-0.06, 0.0601, 0.0025), 4)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
dl, gs, S = [], [], REF.copy()
for k, tr in enumerate(splits):
    te = ~tr; g = max(G, key=lambda v: AUC(y[tr], REF[tr] + v * Z[tr])); gs.append(float(g))
    dl.append(AUC(y[te], REF[te] + g * Z[te]) - AUC(y[te], REF[te]))
    if k >= 2:
        S[te] = (REF + g * Z)[te]
rb = np.random.default_rng(1); bs = np.array([(lambda i: AUC(y[i], S[i]) - AUC(y[i], REF[i]))((e[:, None] * 10 + np.arange(10)).ravel())
                                              for e in (rb.choice(E, E) for _ in range(1000))])
p, q10 = (bs > 0).mean(), np.percentile(bs, 10); ok = dl[2] > 0 and dl[3] > 0 and p >= 0.85 and q10 > 0
print(f"R157 box5 SWAP-proxy on P7: corr(M, P7) {np.corrcoef(M, REF)[0, 1]:.4f}; select [{dl[0]:+.6f} {dl[1]:+.6f}] | confirm [{dl[2]:+.6f} {dl[3]:+.6f}] | "
      f"4-half {np.mean(dl):+.6f}; g {gs}; confirm-boot P {p:.3f} p10 {q10:+.6f} -> {'PASS (val)' if ok else 'FAIL'}", flush=True)
