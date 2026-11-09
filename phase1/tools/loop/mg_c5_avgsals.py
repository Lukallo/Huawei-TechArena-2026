# magpie cycle 5 (J44): sphfit (+) signed-ALS vector average, per cutoff.
# For each cutoff day d: fit L1 signed observed-only ALS (clicks +1 w1, skips -0.3 w0.25, ridge 3, K16, 20 sweeps) on
# click/skip cells strictly before c = T0 + d*DAY (logged history clicks with h_ts < c, slate clicks/skips of events < c);
# map its unit item vectors onto the sphfit space by least squares on items with >= 10 click cells before c; write
#   $DATA_DIR/sphfit_c{c}_k{K}{OUT_TAG}.npy = norm_S * unit(W * unit(S) + (1 - W) * unit(Q M))
# where S = $DATA_DIR/sphfit_c{c}_k{K}{IN_TAG}.npy (the production sphere vectors, row norms kept).
# Then pipeline.py with SPHFIT=1 SPHFIT_TAG={OUT_TAG} uses the averaged vectors in place of sphfit's.
#   DATA_DIR=data K=24 IN_TAG=_lw OUT_TAG=_avgsals DAYS=1,2,3,4,5,6,7 python -P tools/loop/mg_c5_avgsals.py
# Leak check: everything is < c; the val/eval slates never enter. W=0.65 picked on the twin AND on real VAL_DAY=4
# (stage-within +0.00158 +- 0.00039 over sphfit K14, 4/4 folds; docs/LOOP_magpie/CYCLE5_TOURNEY.md).
import os, time, numpy as np, scipy.sparse as sp

D = os.environ.get('DATA_DIR', 'data'); K = int(os.environ.get('K', 24)); IN_TAG = os.environ.get('IN_TAG', '_lw')
OUT_TAG = os.environ.get('OUT_TAG', '_avgsals'); W = float(os.environ.get('W', 0.65)); SEED = int(os.environ.get('SEED', 0))
DAYS = [float(x) for x in os.environ.get('DAYS', '1,2,3,4,5,6,7').split(',')]
T0, DAY, NI = 1737331200, 86400, 50000
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
def unit(X): return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

T = np.load(f'{D}/train.npz'); eu = T['e_user'].astype(np.int64); ets = T['e_ts']
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
assert (T['r_ev'][o].reshape(-1, 10) == np.arange(len(eu))[:, None]).all(), 'rows are not 10 per event in event order'
NU = int(eu.max()) + 1
hu = np.repeat(eu, np.diff(T['h_off'])); hi = T['h_item'].astype(np.int64); hts = T['h_ts']

def _solve(Wm, WTm, F, lam):
    k = F.shape[1]; G = np.empty((Wm.shape[0], k, k))
    for a in range(k):
        Za = Wm @ (F[:, a:a + 1] * F[:, a:]); G[:, a, a:] = Za; G[:, a:, a] = Za
    b = np.asarray(WTm @ F); G[:, np.arange(k), np.arange(k)] += lam
    return np.linalg.solve(G, b[:, :, None])[:, :, 0]

for d in DAYS:
    c = int(T0 + d * DAY); out = f"{os.environ.get('OUT_DIR', D)}/sphfit_c{c}_k{K}{OUT_TAG}.npy"
    if os.path.exists(out): log(f'exists, skip: {out}'); continue
    S = np.load(f'{D}/sphfit_c{c}_k{K}{IN_TAG}.npy').astype(np.float64)
    pre = np.flatnonzero(ets < c); ok = hts < c
    key = np.unique(np.r_[hu[ok] * NI + hi[ok], np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]])
    sk = ~Y[pre]; s = np.unique(np.repeat(eu[pre], 10)[sk.ravel()] * NI + C[pre][sk]); s = s[~np.isin(s, key)]
    U = np.r_[key // NI, s // NI]; I = np.r_[key % NI, s % NI]
    t = np.r_[np.ones(len(key)), -0.3 * np.ones(len(s))]; w = np.r_[np.ones(len(key)), 0.25 * np.ones(len(s))]
    Wu = sp.csr_matrix((w, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((w * t, (U, I)), shape=(NU, NI)); Wi, WTi = Wu.T.tocsr(), WTu.T.tocsr()
    Q = np.random.default_rng(SEED).normal(0, 0.1, (NI, 16))
    for _ in range(20):
        P = _solve(Wu, WTu, Q, 3.0); Q = _solve(Wi, WTi, P, 3.0)
    n_item = np.bincount(key % NI, minlength=NI); g = n_item >= 10
    Su, Qu = unit(S), unit(Q); M = np.linalg.lstsq(Qu[g], Su[g], rcond=None)[0]
    A = unit(W * Su + (1 - W) * unit(Qu @ M)) * np.linalg.norm(S, axis=1, keepdims=True)
    np.save(out, A.astype(np.float32))
    log(f'day {d:g}: cells +{len(key):,} / -{len(s):,}; mean cos(avg, sphfit) {(unit(A) * Su).sum(1).mean():.4f} -> {out}')
