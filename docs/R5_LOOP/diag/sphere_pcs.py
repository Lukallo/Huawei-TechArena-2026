# Discoverer round 2: which ft PCs are sampler (exposure) dims, and does the 8-sphere spend a dim on them?
# R^2 of each ft PC (all-item PCA, as pipeline.py's USE_SPH) from the impression embedding (label-free), then
# within-event AUC of a unit-sphere Rocchio-free mean-history score on different PC subsets.
# Usage: FT=data/ft_c1737676800_k20_r0.4_c0.35_e8_w0.5s1t0.npz python docs/R5_LOOP/diag/sphere_pcs.py
import os, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA = 'data'; T0 = 1737331200; C = T0 + 4 * 86400
FT = os.environ.get('FT', f'{DATA}/ft_c{C}_k20_r0.4_c0.35_e8_w0.5s1t0.npz')
T = np.load(f'{DATA}/train.npz'); NU, NI = 54456, 50000
rev = T['r_ev']; y = T['r_click'].astype(bool); ets = T['e_ts']; eu = T['e_user'].astype(np.int64); ri = T['r_item'].astype(np.int64)
pre = ets[rev] < C
key = np.unique(eu[rev[pre]] * NI + ri[pre]); iu = key // NI; ii = key % NI
X = sp.csr_matrix((np.ones(len(iu)), (iu, ii)), shape=(NU, NI))
rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.maximum(rn, 1) ** 0.4) @ X
cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.maximum(cn, 1) ** 0.35)
_, s, Gt = svds(X, k=24, random_state=0); G = Gt[np.argsort(-s)].T; G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
V = np.load(FT)['V'].astype(np.float64); Vc = V - V.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2]; P = Vc @ W.T
ncl = np.bincount(ri[pre & y], minlength=NI)
idx = np.flatnonzero(ncl >= 10); rng = np.random.default_rng(0); rng.shuffle(idx); a, b = idx[::2], idx[1::2]
F = np.c_[G, np.ones(NI)]; coef = np.linalg.solve(F[a].T @ F[a] + np.eye(F.shape[1]), F[a].T @ P[a]); pr = F @ coef
r2 = 1 - ((P[b] - pr[b]) ** 2).sum(0) / ((P[b] - P[b].mean(0)) ** 2).sum(0)
print(FT); print('R2 of each ft PC (all-item PCA) from impressions:', np.round(r2, 2))
expo = np.flatnonzero(r2 > 0.4); taste = np.flatnonzero(r2 <= 0.4)
print('exposure PCs', expo + 1, ' taste PCs', taste + 1)
# within-event on first post-cutoff clicked events
ho = T['h_off']; fe = np.flatnonzero(ets >= C); fe = fe[np.unique(eu[fe], return_index=True)[1]]
first_row = np.full(len(ets), -1, np.int64); chg = np.r_[True, rev[1:] != rev[:-1]]; first_row[rev[chg]] = np.flatnonzero(chg)
R10 = first_row[fe][:, None] + np.arange(10); Y10 = y[R10]; keep = (Y10.sum(1) == 1) & (np.diff(ho)[fe] > 0)
R10, Y10, fe2 = R10[keep], Y10[keep], fe[keep]
H = np.full((len(fe2), 20), -1, np.int64)
for j in range(20):
    p = ho[fe2] + j; ok = p < ho[fe2 + 1]; H[ok, j] = T['h_item'][p[ok]]
I10 = ri[R10]
def within(Vx):
    ok = H >= 0; q = (Vx[np.maximum(H, 0)] * ok[:, :, None]).sum(1) / ok.sum(1, keepdims=True)
    z = np.einsum('nd,nkd->nk', q, Vx[I10]); zp = z[Y10][:, None]
    return ((((z < zp) + 0.5 * (z == zp)) * ~Y10).sum(1) / 9).mean()
unit = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
sets = {'sphere PCs 1-8 (production)': np.arange(8), 'first 8 taste PCs': taste[:8], 'first 9 taste PCs': taste[:9],
        'all taste PCs': taste, 'PCs 1-14': np.arange(14), 'exposure PCs only': expo}
for nm, ix in sets.items():
    print(f'  {nm:30s} dims {len(ix):2d}  unit-sphere within AUC {within(unit(P[:, ix])):.4f}   raw {within(P[:, ix]):.4f}')
