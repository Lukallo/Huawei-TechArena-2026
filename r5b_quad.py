"""Is the sampler's exposure space a nonlinear function of 8-D taste (degree-2 harmonics vv^T)? CCA between
exposure item factors (k=24, impressions) and [linear v (8), quadratic vec(vv^T) (36)] of our sphere vectors."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
NU, NI = 54456, 50000; T = np.load("data/train.npz")
key = np.unique(T["r_user"].astype(np.int64) * NI + T["r_item"]); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu)), (Lu, Li)), shape=(NU, NI)); r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
_, s, Vt = svds(sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5), k=24, random_state=0)
o = np.argsort(-s); Fi = (Vt[o].T * np.sqrt(s[o]))
V = np.load("data/sphfit_c1737849600_k14_prod.npy"); V = V / np.linalg.norm(V, axis=1, keepdims=True)
iu = np.triu_indices(8); Q2 = (V[:, :, None] * V[:, None, :])[:, iu[0], iu[1]]
ok = cc >= 100
w = lambda X: np.linalg.svd(X - X.mean(0), full_matrices=False)[0]
for nm, G in (("linear v", V), ("quadratic vv^T", Q2), ("both", np.c_[V, Q2]), ("cubic-ish v*pop", V * np.log(cc)[:, None])):
    cc_ = np.linalg.svd(w(Fi[ok]).T @ w(G[ok]), compute_uv=False)
    print(f"{nm:16s} items {ok.sum():,} top canonical corr with exposure factors: " + " ".join(f"{x:.2f}" for x in cc_[:12]))
