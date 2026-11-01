# Discoverer round 2: do label-free impressions (who is shown what) predict the click-fitted item vectors?
# If yes, rare items can borrow a per-item prior from impressions (15x more data than clicks).
# Usage (repo root): python docs/R5_LOOP/diag/impr_prior.py   [DATA_DIR=data_twin_x for the twin]
import os, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA = os.environ.get('DATA_DIR', 'data'); T0 = 1737331200; C = T0 + 4 * 86400
KG = int(os.environ.get('KG', 24))
T = np.load(f'{DATA}/train.npz'); meta = np.load(f'{DATA}/meta.npz'); NU = int(meta['n_users']); NI = int(meta['n_items'])
rev = T['r_ev']; y = T['r_click'].astype(bool); ets = T['e_ts']; eu = T['e_user'].astype(np.int64); ri = T['r_item'].astype(np.int64)
pre = ets[rev] < C
# impression embedding: user x item shown-matrix (all pre-cutoff impressions, clicked or not), normalised like the click SVD
key = np.unique(eu[rev[pre]] * NI + ri[pre]); iu = key // NI; ii = key % NI
X = sp.csr_matrix((np.ones(len(iu)), (iu, ii)), shape=(NU, NI))
rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.maximum(rn, 1) ** 0.4) @ X
cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.maximum(cn, 1) ** 0.35)
_, s, Gt = svds(X, k=KG, random_state=0); G = Gt[np.argsort(-s)].T
G = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
V = np.load(f'{DATA}/ft_c{C}_k14_r0.4_c0.35_e8.npz')['V'].astype(np.float64)
ncl = np.bincount(ri[pre & y], minlength=NI); nim = np.bincount(ri[pre], minlength=NI)
print(f'{DATA}: items with >=1 pre-cutoff impression {np.mean(nim > 0):.3f}; median imps {np.median(nim[nim>0]):.0f}, median clicks {np.median(ncl[nim>0]):.0f}')
# 1) R^2 of the ft vector (centred, PCA-rotated) from the impression embedding, on well-clicked items (cross-fitted)
rich = ncl >= int(os.environ.get("RICH", 10))
Vc = V - V[rich].mean(0); U_, S_, W_ = np.linalg.svd(Vc[rich], full_matrices=False); P = Vc @ W_.T
rng = np.random.default_rng(0); idx = np.flatnonzero(rich); rng.shuffle(idx); a, b = idx[::2], idx[1::2]
F = np.c_[G, np.ones(NI)]
lam = float(os.environ.get("LAM", 1.0))
coef = np.linalg.solve(F[a].T @ F[a] + lam * np.eye(F.shape[1]), F[a].T @ P[a])
pred = F @ coef
r2 = 1 - ((P[b] - pred[b]) ** 2).sum(0) / ((P[b] - P[b].mean(0)) ** 2).sum(0)
print('R2 of ft PC d from impression embedding (items >=RICH clicks, held-out half):', np.round(r2, 3))
for lo, hi in [(0, 2), (3, 9), (10, 39), (40, 10 ** 9)]:
    m = (ncl >= lo) & (ncl <= hi) & (nim > 0)
    cs = (P[m] * pred[m]).sum(1) / np.maximum(np.linalg.norm(P[m], axis=1) * np.linalg.norm(pred[m], axis=1), 1e-9)
    print(f'  clicks {lo}-{hi}: items {m.sum():6d}  mean cos(ft vector, impression prediction) {cs.mean():.3f}')
# 2) within-event test on first post-cutoff clicked events (targets in [day4, day7)), user query = mean V over history
fe = np.flatnonzero(ets >= C); fe = fe[np.unique(eu[fe], return_index=True)[1]]
ho = T['h_off']
first_row = np.full(len(ets), -1, np.int64); chg = np.r_[True, rev[1:] != rev[:-1]]; first_row[rev[chg]] = np.flatnonzero(chg)
R10 = first_row[fe][:, None] + np.arange(10)            # events are 10 contiguous rows
Y10 = y[R10]; keep = (Y10.sum(1) == 1) & (np.diff(ho)[fe] > 0); R10, Y10, fe2 = R10[keep], Y10[keep], fe[keep]
H = np.full((len(fe2), 20), -1, np.int64)
for j in range(20):
    p = ho[fe2] + j; ok = p < ho[fe2 + 1]; H[ok, j] = T['h_item'][p[ok]]
I10 = ri[R10]; seg = ncl[I10[Y10]]
def within(Vx):
    ok = H >= 0; q = (Vx[np.maximum(H, 0)] * ok[:, :, None]).sum(1) / ok.sum(1, keepdims=True)
    z = np.einsum('nd,nkd->nk', q, Vx[I10]); zp = z[Y10][:, None]
    return (((z < zp) + 0.5 * (z == zp)) * ~Y10).sum(1) / 9, seg
base, seg = within(V)
# map impression prediction back to ft space and shrink rare items towards it: v' = (n v + k pred)/(n + k)
predV = pred @ W_ + V[rich].mean(0)
print(f'within-event AUC (ft k14, mean-history query), {len(base)} events: base {base.mean():.4f}')
for k in [2, 5, 20]:
    w = (k / (ncl + k))[:, None]
    Vs = (1 - w) * V + w * predV * (np.linalg.norm(V, axis=1, keepdims=True) / np.maximum(np.linalg.norm(predV, axis=1, keepdims=True), 1e-9))
    al, _ = within(Vs)
    out = f'  shrink k={k:2d}: {al.mean():.4f} ({al.mean() - base.mean():+.4f})'
    for lo, hi in [(0, 4), (5, 19), (20, 10 ** 9)]:
        m = (seg >= lo) & (seg <= hi); out += f' | clicked-item clicks {lo}-{hi} n={m.sum()} {al[m].mean() - base[m].mean():+.4f}'
    print(out)
