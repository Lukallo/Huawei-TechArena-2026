"""Is the 8-D taste estimate contaminated by the slate sampler's own latent structure? Exposure item factors =
SVD (k=24) of the normalised user x item IMPRESSION matrix (non-clicked shown items, all users). R^2 of each estimated
taste dim on the exposure factors, for items with >= 50 impressions. Real vs twin (twin taste truth is independent
of exposure by construction only if our estimates were clean)."""
import sys
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA = sys.argv[1]; VF = sys.argv[2]; NU, NI = 54456, 50000
T = np.load(f"{DATA}/train.npz"); m = T["r_click"] == 0
key = np.unique(T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu)), (Lu, Li)), shape=(NU, NI)); r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.4) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.35)
_, s, Vt = svds(Mn, k=24, random_state=0); X = Vt.T
ok = cc >= 50
def load(f):
    if f.endswith(".npz"):
        Vf = np.load(f)["V"]; Vc = Vf - Vf.mean(0); return Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T
    return np.load(f)
for f in VF.split(","):
    V = load(f); A = np.c_[X[ok], np.ones(ok.sum())]; Y = V[ok]
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None); res = Y - A @ coef
    r2 = 1 - res.var(0) / Y.var(0)
    Z = np.random.default_rng(0).standard_normal(X[ok].shape); A0 = np.c_[Z, np.ones(ok.sum())]
    c0, *_ = np.linalg.lstsq(A0, Y, rcond=None); r20 = 1 - (Y - A0 @ c0).var(0) / Y.var(0)
    print(f"{f.split('/')[-1][:44]:44s} items {ok.sum():,} R2 on exposure factors: mean {r2.mean():.3f} per-dim {np.round(r2, 3).tolist()} (null {r20.mean():.4f})")
