import sys, numpy as np
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
I = '/home/user/work/in'; O = '/home/user/work/bond7'
Tz = np.load('/home/user/cdev/data/train.npz'); T = {k: Tz[k] for k in ('r_ev', 'r_user', 'r_item', 'r_click', 'e_ts')}
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
dm = lambda v: (v.reshape(-1, 10) - v.reshape(-1, 10).mean(1, keepdims=True)).ravel()
def knn(V, k=10, bs=2000):
    out = np.zeros((NI, k), np.int64)
    for s in range(0, NI, bs):
        S = V[s:s + bs] @ V.T; S[np.arange(len(S)), np.arange(s, s + len(S))] = -9; out[s:s + bs] = np.argpartition(-S, k, axis=1)[:, :k]
    return out
for side in sys.argv[1:]:
    cut = T0 + {'va': 4, 'd6': 6, 'ev': 7}[side] * DAY
    V = np.load(f'{I}/wolfin_joint_b14_c4.npz' if side != 'ev' else f'{I}/wolfin_joint_ev_b14_c7.npz')['V'].astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True).clip(1e-12)
    if side == 'va': R = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; su, si = T['r_user'][R].astype(np.int64), T['r_item'][R].astype(np.int64)
    elif side == 'd6': R = np.load('/home/user/work/d6/magpie_d6_rows.npy'); su, si = T['r_user'][R].astype(np.int64), T['r_item'][R].astype(np.int64)
    else: E = np.load('/home/user/cdev/data/eval.npz'); su, si = E['r_user'].astype(np.int64), E['r_item'].astype(np.int64)
    m = (T['e_ts'][T['r_ev']] < cut) & (T['r_click'] == 0); nu_, ni_ = T['r_user'][m].astype(np.int64), T['r_item'][m].astype(np.int64)
    # (a) negative centroid
    C = np.zeros((NU, 8)); np.add.at(C, nu_, V[ni_]); nrm = np.linalg.norm(C, axis=1, keepdims=True); C = np.where(nrm > 0, C / np.maximum(nrm, 1e-12), 0)
    a = (V[si] * C[su]).sum(1)
    # (b) kNN negative exposure counts, residualised on the exact item
    key, cnt = np.unique(nu_ * NI + ni_, return_counts=True)
    def look(q):
        p = np.searchsorted(key, q); p = np.minimum(p, len(key) - 1); return np.where(key[p] == q, cnt[p], 0)
    NN = knn(V); nb = NN[si]                                   # (rows, 10)
    b = np.log1p(look((su[:, None] * NI + nb).ravel()).reshape(nb.shape).sum(1).astype(np.float64))
    ex = np.log1p(look(su * NI + si).astype(np.float64))
    ad, bd, ed = dm(a), dm(b), dm(ex); beta = (bd @ ed) / max(ed @ ed, 1e-12); br = bd - beta * ed
    np.save(f'{O}/negcent_{side}.npy', std(ad)); np.save(f'{O}/negknn_{side}.npy', std(br)); np.save(f'{O}/negexact_{side}.npy', std(ed))
    print(side, len(su), 'neg rows', int(m.sum()), '| users w/o negatives among scored', round(float((nrm[su[::10], 0] == 0).mean()), 4), '| beta(knn on exact)', round(beta, 3), '| corr(a,knn)', np.corrcoef(ad, br)[0, 1].round(3), flush=True)
