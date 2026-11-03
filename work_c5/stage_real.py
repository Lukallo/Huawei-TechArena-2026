# real-data stage check (leak-free: clicks/skips < C4; val = first event per user in [C4, C4+1d) with exactly 1 click)
import sys, numpy as np, scipy.sparse as sp, time
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, DAY, unit, user_sum, first_events
t0 = time.time()
T = np.load('data/train.npz'); eu = T['e_user'].astype(np.int64); ets = T['e_ts']
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
NU = int(eu.max()) + 1; NI = 50000
hoff = T['h_off']; hu = np.repeat(eu, np.diff(hoff)); ok = T['h_ts'] < C4; pre = np.flatnonzero(ets < C4)
k = np.unique(np.r_[hu[ok] * NI + T['h_item'][ok], np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]]); Lu, Li = k // NI, k % NI
sk = ~Y[pre]; s = np.unique(np.repeat(eu[pre], 10)[sk.ravel()] * NI + C[pre][sk]); s = s[~np.isin(s, k)]; Su, Si = s // NI, s % NI
n_item = np.bincount(Li, minlength=NI)
VE = first_events(eu, ets, C4, C4 + DAY); VE = VE[Y[VE].sum(1) == 1]
print(f'NU {NU} click cells {len(Lu):,} skip cells {len(Su):,} val events {len(VE):,} ({time.time()-t0:.0f}s)', flush=True)
def _solve(Wm, WTm, F, lam):
    kk = F.shape[1]; G = np.empty((Wm.shape[0], kk, kk))
    for a in range(kk):
        Za = Wm @ (F[:, a:a + 1] * F[:, a:]); G[:, a, a:] = Za; G[:, a:, a] = Za
    b = np.asarray(WTm @ F); G[:, np.arange(kk), np.arange(kk)] += lam
    return np.linalg.solve(G, b[:, :, None])[:, :, 0]
def sals(K=16, A=0.3, LAM=3.0, WS=0.25, SW=20, seed=0):
    U = np.r_[Lu, Su]; I = np.r_[Li, Si]; t = np.r_[np.ones(len(Lu)), -A * np.ones(len(Su))]; w = np.r_[np.ones(len(Lu)), WS * np.ones(len(Su))]
    Wu = sp.csr_matrix((w, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((w * t, (U, I)), shape=(NU, NI)); Wi, WTi = Wu.T.tocsr(), WTu.T.tocsr()
    Q = np.random.default_rng(seed).normal(0, 0.1, (NI, K))
    for _ in range(SW):
        P = _solve(Wu, WTu, Q, LAM); Q = _solve(Wi, WTi, P, LAM)
    return Q
def avg(R, X, wa=0.5):
    R = unit(R); X = unit(X); g = n_item >= 10; M = np.linalg.lstsq(X[g], R[g], rcond=None)[0]; return wa * R + (1 - wa) * unit(X @ M)
def stage(n, V):
    V = unit(np.asarray(V, float)); U = unit(user_sum(Lu, Li, V))
    S = np.einsum('nd,nkd->nk', U[eu[VE]], V[C[VE]]); yv = Y[VE]; sp_ = S[yv][:, None]
    w = (((S < sp_) & ~yv).sum(1) + 0.5 * ((S == sp_) & ~yv).sum(1)) / 9
    print(f'{n:18s} stage within {w.mean():.5f}', flush=True); return w.mean()
F = np.load('data/ft_c1737676800_k14_r0.4_c0.35_e16_lw0.3.npz')['V'].astype(float)
Q0 = np.load('data/mg_l1_PQ_K16_A0.3_L3.0_W0.1_B0_svd.npz')['Q'].astype(float)
stage('ftprod', F); stage('l1_PQ_W0.1svd', Q0); stage('avg_ft_l1PQ', avg(F, Q0))
Q = sals(); np.save('work_c5/real_sals16.npy', Q.astype(np.float32)); print(f'sals fit {time.time()-t0:.0f}s', flush=True)
stage('sals16', Q); stage('avg_ft_sals', avg(F, Q)); stage('wavg0.65_ft_sals', avg(F, Q, 0.65))
