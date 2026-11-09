# Lane-2 pre-test: does a map learned on warm users (first k clicks -> future taste) beat the plain posterior direction?
import sys, numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
D = sys.argv[1]; V = np.load(f"{D}/sphfit_c1737936000_k24_r172.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); NU = int(np.load(f"{D}/data/meta.npz")["n_users"])
ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets = T["e_ts"]
# clicked rows in time order per user
cu, ci, ct = ru[rc], ri[rc], ets[rev[rc]]
o = np.lexsort((ct, cu)); cu, ci, ct = cu[o], ci[o], ct[o]
starts = np.r_[0, np.flatnonzero(np.diff(cu)) + 1]; ends = np.r_[starts[1:], len(cu)]
# skipped rows per user (for the skip-aware baseline of the first-k posterior we only use clicks; skips need event alignment -> keep clicks-only, same for all methods)
rng = np.random.default_rng(0)
def cos(a, b): return np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
for k in (1, 2, 3):
    X, Y, G = [], [], []
    for s, e in zip(starts, ends):
        if e - s < k + 3: continue
        first = V[ci[s:s + k]]; fut = V[ci[s + k:e]]
        X.append(first.reshape(-1)); Y.append(fut.mean(0)); G.append(first.mean(0))
    X, Y, G = np.array(X), np.array(Y), np.array(G)
    n = len(X); idx = rng.permutation(n); tr, te = idx[: n // 2], idx[n // 2:]
    base = cos(G[te], Y[te])                                     # posterior direction = sum of first-k click vectors
    A = Ridge(alpha=1.0, fit_intercept=True).fit(X[tr], Y[tr]); lin = cos(A.predict(X[te]), Y[te])
    M = A.coef_[:, :8]; offdiag = np.abs(M - np.diag(np.diag(M))).mean() / np.abs(np.diag(M)).mean()
    nnb = NearestNeighbors(n_neighbors=50).fit(G[tr]); _, nb = nnb.kneighbors(G[te]); knn = cos(Y[tr][nb].mean(1), Y[te])  # fMF-leaf analogue
    gb = np.column_stack([HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15).fit(X[tr], Y[tr][:, d]).predict(X[te]) for d in range(8)]); gbc = cos(gb, Y[te])
    rnd = cos(rng.standard_normal(Y[te].shape), Y[te])
    se = lambda a: a.std() / np.sqrt(len(a))
    print(f"k={k}: warm users {n:,} (>= {k+3} train clicks); held-out cosine to FUTURE click mean:  plain first-{k} direction {base.mean():.4f} ± {se(base):.4f} | ridge 8x{8*k} map {lin.mean():.4f} | kNN-50 leaf {knn.mean():.4f} | GBDT {gbc.mean():.4f} | random {rnd.mean():.4f};  ridge map off-diagonal/diagonal ratio {offdiag:.3f} (0 = scalar multiple of identity)")
