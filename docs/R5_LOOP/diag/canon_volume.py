# Discoverer round 2: how many item dims are reproducible at the VAL_DAY=4 data volume vs the full (eval) volume?
# Same split-half canonical correlation as canon_splithalf.py, but clicks limited to before CUTDAY (warm-up clicks
# before the window are always included). Usage: CUTDAY=4 K=28 python docs/R5_LOOP/diag/canon_volume.py
import os, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA = os.environ.get("DATA_DIR", "data"); K = int(os.environ.get("K", 28)); CD = float(os.environ.get("CUTDAY", 7))
MINC = int(os.environ.get("MINC", 10))
T0 = 1737331200; C = T0 + CD * 86400
T = np.load(f'{DATA}/train.npz'); meta = np.load(f'{DATA}/meta.npz'); NU = int(meta['n_users']); NI = int(meta['n_items'])
rc = T['r_click'].astype(bool) & (T['e_ts'][T['r_ev']] < C); u_ev = T['e_user'].astype(np.int64)
cu = u_ev[T['r_ev'][rc]]; ci = T['r_item'][rc].astype(np.int64)
cnt = np.diff(T['h_off']); hu = u_ev[np.repeat(np.arange(len(cnt)), cnt)]; hi = T['h_item'].astype(np.int64)
hm = T['h_ts'] < C
cu = np.r_[cu, hu[hm]]; ci = np.r_[ci, hi[hm]]
key = np.unique(cu * NI + ci); cu = key // NI; ci = key % NI
rng = np.random.default_rng(0); half = rng.random(NU) < .5
def emb(h):
    m = half[cu] == h; X = sp.csr_matrix((np.ones(m.sum()), (cu[m], ci[m])), shape=(NU, NI))
    rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.maximum(rn, 1) ** 0.4) @ X
    cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.maximum(cn, 1) ** 0.35)
    _, s, Vt = svds(X, k=K, random_state=0); o = np.argsort(-s)
    return Vt[o].T, np.bincount(ci[m], minlength=NI)
A, sa = emb(0); B, sb = emb(1)
ok = (sa >= MINC) & (sb >= MINC)
orth = lambda M: np.linalg.qr(M - M.mean(0))[0]
cc = np.linalg.svd(orth(A[ok]).T @ orth(B[ok]), compute_uv=False)
print(f'{DATA} CUTDAY {CD} clicks {len(cu)} items(>= {MINC} per half) {ok.sum()}  dims>=0.75: {(cc >= .75).sum()}  >=0.5: {(cc >= .5).sum()}')
print('  canon corr', np.round(cc, 3))
