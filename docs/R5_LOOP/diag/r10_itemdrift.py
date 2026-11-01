# Discoverer round 10: item appeal drift. Item CTR residual (day d vs the item's other days, leave-both-out),
# correlated at lags 1..5; under static appeal the correlation is flat in the lag. Real vs twin v3. Fresh rows.
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *
R = load_real(); cand, Yr, eu, ets, hoff, hitem = (R[k] for k in ('cand', 'Y', 'eu', 'ets', 'hoff', 'hitem')); del R
REPr, _ = rep_flags(cand, hoff, hitem); del hitem, hoff
TW = np.load('data/twin_v3/twin.npz')
W = {'real': (cand, Yr.astype(bool), REPr), 'twin': (TW['C'], TW['y'].astype(bool), TW['rep'])}; del TW
for wn, (C, Y, REP) in W.items():
    fr = ~REP.ravel(); fi = C.ravel()[fr]; fy = Y.ravel()[fr].astype(float); ft = np.repeat(ets, 10)[fr]
    ok = ft >= T0; fi, fy, ft = fi[ok], fy[ok], ft[ok]; b = ((ft - T0) // DAY).astype(np.int64); NB = 7
    n = np.bincount(fi * NB + b, minlength=NI * NB).reshape(NI, NB).astype(float)
    c = np.bincount(fi * NB + b, weights=fy, minlength=NI * NB).reshape(NI, NB)
    nt, ct = n.sum(1), c.sum(1); dm = c.sum(0) / n.sum(0)
    out = []
    for lag in range(1, 6):
        num = den1 = den2 = 0.0; npairs = 0
        for d in range(NB - lag):
            e = d + lag; mm = (n[:, d] >= 30) & (n[:, e] >= 30) & (nt - n[:, d] - n[:, e] >= 60)
            rc, rn = ct - c[:, d] - c[:, e], nt - n[:, d] - n[:, e]
            base = (rc[mm] + 1) / (rn[mm] + 1 / 0.057)
            # standardised residuals: (obs - n*p_base*daymult) / sqrt(n p (1-p))
            p1 = base * dm[d] / dm.mean(); p2 = base * dm[e] / dm.mean()
            z1 = (c[mm, d] - n[mm, d] * p1) / np.sqrt(n[mm, d] * p1 * (1 - p1)); z2 = (c[mm, e] - n[mm, e] * p2) / np.sqrt(n[mm, e] * p2 * (1 - p2))
            num += (z1 * z2).sum(); den1 += (z1 ** 2).sum(); den2 += (z2 ** 2).sum(); npairs += mm.sum()
        out.append(f'lag {lag}: {num / np.sqrt(den1 * den2):+.4f} (pairs {npairs:,})')
    print(f'{wn}: item CTR residual autocorr ' + ' | '.join(out), flush=True)
log('done')
