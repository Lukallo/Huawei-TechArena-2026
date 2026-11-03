# fit_sals.py (r19) generalised: DATA_DIR, WS, INIT (rand|svd) -> Q (NI,K). Same objective as mg_l1_sals.fit (BIAS 0).
# python sals_any.py <data_dir> <cut> <WS> <INIT> <out>
import sys, numpy as np, scipy.sparse as sp, time
D, CUT, WS, INIT, OUT = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
K, A, LAM, SW, seed = 16, 0.3, 3.0, 20, 0
t0 = time.time()
T = np.load(f'{D}/train.npz'); eu = T['e_user'].astype(np.int64); ets = T['e_ts']
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
NU = 54456; NI = 50000
hoff = T['h_off']; hu = np.repeat(eu, np.diff(hoff)); ok = T['h_ts'] < CUT; pre = np.flatnonzero(ets < CUT)
k = np.unique(np.r_[hu[ok] * NI + T['h_item'][ok], np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]]); Lu, Li = k // NI, k % NI
sk = ~Y[pre]; s = np.unique(np.repeat(eu[pre], 10)[sk.ravel()] * NI + C[pre][sk]); s = s[~np.isin(s, k)]; Su, Si = s // NI, s % NI
del T, C, Y, hu
def _solve(Wm, WTm, F, lam):
    kk = F.shape[1]; G = np.empty((Wm.shape[0], kk, kk))
    for a in range(kk):
        Za = Wm @ (F[:, a:a + 1] * F[:, a:]); G[:, a, a:] = Za; G[:, a:, a] = Za
    b = np.asarray(WTm @ F); G[:, np.arange(kk), np.arange(kk)] += lam
    return np.linalg.solve(G, b[:, :, None])[:, :, 0]
U = np.r_[Lu, Su]; I = np.r_[Li, Si]; t = np.r_[np.ones(len(Lu)), -A * np.ones(len(Su))]; w = np.r_[np.ones(len(Lu)), WS * np.ones(len(Su))]
Wu = sp.csr_matrix((w, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((w * t, (U, I)), shape=(NU, NI)); Wi, WTi = Wu.T.tocsr(), WTu.T.tocsr()
rng = np.random.default_rng(seed); Q = rng.normal(0, 0.1, (NI, K))
if INIT == 'svd':
    from scipy.sparse.linalg import svds
    _, sv, vt = svds(WTu.astype(np.float64), k=K, random_state=seed); Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, K))
print(f'obs pos {len(Lu)} skip {len(Su)}', flush=True)
for it in range(SW):
    P = _solve(Wu, WTu, Q, LAM); Q = _solve(Wi, WTi, P, LAM)
np.save(OUT, Q.astype(np.float32)); print('saved', OUT, f'{time.time()-t0:.0f}s', flush=True)
