# C7 H1: cohort-calibrated skip term in the scoring-time user query, on the J46 avg vectors (K24), real VAL_DAY=4.
# q_u = mean clicked v - a * ns/(ns+k) * mean skipped v ; within AUC by user click count bucket (incl. 0 clicks).
import numpy as np
src = open('work_c5/stage_real.py').read().split("F = np.load(")[0]
g = {}; exec(compile(src, 's', 'exec'), g)
unit, n_item, Lu, Li, Su, Si, NU, eu, C, Y, VE, user_sum = (g[k] for k in 'unit n_item Lu Li Su Si NU eu C Y VE user_sum'.split())
gg = n_item >= 10
R = unit(np.load('data/sphfit_c1737676800_k24_lw.npy').astype(float)); Q = unit(np.load('work_c5/real_sals16.npy').astype(float))
V = unit(0.65 * R + 0.35 * unit(Q @ np.linalg.lstsq(Q[gg], R[gg], rcond=None)[0]))
nc = np.bincount(Lu, minlength=NU).astype(float); ns = np.bincount(Su, minlength=NU).astype(float)
Qc = user_sum(Lu, Li, V) / np.maximum(nc, 1)[:, None]; Qs = user_sum(Su, Si, V) / np.maximum(ns, 1)[:, None]
ub = nc[eu[VE]]
B = [(0, 0), (1, 3), (4, 10), (11, 30), (31, 10**9)]
def within(U):
    S = np.einsum('nd,nkd->nk', U[eu[VE]], V[C[VE]]); yv = Y[VE]; s1 = S[yv][:, None]
    return (((S < s1) & ~yv).sum(1) + 0.5 * ((S == s1) & ~yv).sum(1)) / 9
def rep(name, w, base=None):
    cells = ' '.join(f'{lo}-{hi if hi < 10**9 else "+"}:{w[(ub >= lo) & (ub <= hi)].mean():.4f}' for lo, hi in B)
    d = '' if base is None else f'  d {(w - base).mean():+.5f} (SE {(w - base).std() / np.sqrt(len(w)):.5f})'
    print(f'{name:22s} all {w.mean():.5f} | {cells}{d}', flush=True)
print('events per bucket', [int(((ub >= lo) & (ub <= hi)).sum()) for lo, hi in B])
base = within(Qc); rep('clicks only', base)
prod = within(Qc - 0.8 * (ns / (ns + 50))[:, None] * Qs); rep('prod a0.8 k50', prod, base)
best = None
for a in (0.4, 0.8, 1.2, 1.6):
    for k in (0, 5, 20, 50, 200):
        w = within(Qc - a * (ns / (ns + k))[:, None] * Qs) if k else within(Qc - a * Qs)
        rep(f'a{a} k{k}', w, prod)
        if best is None or w.mean() > best[0]: best = (w.mean(), a, k)
print('best', best)
