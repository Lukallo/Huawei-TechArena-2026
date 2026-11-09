import numpy as np
import sph_user_exp as U
X, P, T, c, F32 = U.X, U.P, U.T, U.c, U.F32
Vs, ue, it = U.Vs, U.ue, U.it          # Vs = unit 8-dim sphere vectors (k12 base)
lu, li = X.lu, X.li
o = np.argsort(lu, kind="stable"); cu, ci = lu[o], li[o]
st = np.searchsorted(cu, np.arange(P.NU)); en = np.searchsorted(cu, np.arange(P.NU), side="right")
row_u = ue[X.ev_local]
n_r = (en - st)[row_u]
# flatten (row, clicked item) pairs
rep_idx = np.repeat(np.arange(len(row_u)), n_r)
offs = np.repeat(st[row_u], n_r) + (np.arange(n_r.sum()) - np.repeat(np.cumsum(n_r) - n_r, n_r))
hv = ci[offs]
cosv = np.einsum("pd,pd->p", Vs[hv], Vs[it[rep_idx]])
print(f"(row, click) pairs: {len(cosv):,}", flush=True)
print("--- single taste vs multi-interest scoring (within-event AUC) ---", flush=True)
mean_s = np.bincount(rep_idx, weights=cosv, minlength=len(row_u)) / np.maximum(n_r, 1)
print(f"mean cosine to clicks (= single taste direction) {X.within_auc(mean_s):.4f}", flush=True)
for kap in (2, 4, 8, 16, 32):
    mx = np.full(len(row_u), -np.inf); np.maximum.at(mx, rep_idx, kap * cosv)
    sc = np.bincount(rep_idx, weights=np.exp(kap * cosv - mx[rep_idx]), minlength=len(row_u))
    lse = (mx + np.log(np.maximum(sc, 1e-30)) - np.log(np.maximum(n_r, 1)))
    lse = np.where(n_r > 0, lse, 0)
    print(f"soft-max over clicks kappa={kap:>2} {X.within_auc(lse):.4f}", flush=True)
mxc = np.full(len(row_u), -2.0); np.maximum.at(mxc, rep_idx, cosv)
print(f"max cosine to any click               {X.within_auc(mxc):.4f}", flush=True)
# top-3 mean (nearest few clicks)
