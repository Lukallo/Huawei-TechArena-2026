# Discoverer round 2: is the user's exposure state static or drifting? Per-user mean impression factor (impression
# SVD, k=KF) on each day; correlation between day d and day d+lag across users, per factor, vs a same-day split
# (odd/even events) ceiling. Usage: python docs/R5_LOOP/diag/expo_drift.py
import os, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA = os.environ.get('DATA_DIR', 'data'); KF = int(os.environ.get('KF', 12)); T0 = 1737331200
T = np.load(f'{DATA}/train.npz'); meta = np.load(f'{DATA}/meta.npz'); NU = int(meta['n_users']); NI = int(meta['n_items'])
rev = T['r_ev']; y = T['r_click'].astype(bool); eu = T['e_user'].astype(np.int64); ri = T['r_item'].astype(np.int64)
day = ((T['e_ts'] - T0) // 86400).astype(int)
key = np.unique(eu[rev] * NI + ri); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu)), (Lu, Li)), shape=(NU, NI)); r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel()
_, s, Vt = svds(sp.diags(1 / np.maximum(r, 1) ** .4) @ M @ sp.diags(1 / np.maximum(c, 1) ** .35), k=KF, random_state=0)
F = Vt[np.argsort(-s)].T
nr = ~y  # skipped impressions only (label-free in spirit, avoids click contamination)
ue, it, dd, par = eu[rev[nr]], ri[nr], day[rev[nr]], rev[nr] % 2
def prof(m):
    n = np.bincount(ue[m], minlength=NU); P = np.stack([np.bincount(ue[m], weights=F[it[m], k], minlength=NU) for k in range(KF)], 1)
    return P / np.maximum(n, 1)[:, None], n
D = [prof(dd == d) for d in range(7)]
print('factor  same-day split | lag1  lag2  lag4  lag6  (corr of per-user daily exposure means, users >=30 skips each)')
for k in range(min(KF, 8)):
    out = []
    for d in [1]:
        a, na = prof((dd == d) & (par == 0)); b, nb = prof((dd == d) & (par == 1)); m = (na >= 15) & (nb >= 15)
        out.append(np.corrcoef(a[m, k], b[m, k])[0, 1])
    for lag in [1, 2, 4, 6]:
        cs = []
        for d in range(7 - lag):
            (a, na), (b, nb) = D[d], D[d + lag]; m = (na >= 30) & (nb >= 30)
            if m.sum() > 200: cs.append(np.corrcoef(a[m, k], b[m, k])[0, 1])
        out.append(np.mean(cs))
    print(f'  f{k + 1:<2d}   {out[0]:.3f}          | ' + '  '.join(f'{v:.3f}' for v in out[1:]))
