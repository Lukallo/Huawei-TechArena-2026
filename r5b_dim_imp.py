"""Same split-half canonical correlations, on the IMPRESSION matrix (non-clicked shown items, unique user-item) and
on clicks restricted to the logged window. Does the slate sampler have latent structure of its own?"""
import sys
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA = sys.argv[1]; WHAT = sys.argv[2]; MINC = int(sys.argv[3]); K = 24; NU, NI = 54456, 50000
T = np.load(f"{DATA}/train.npz")
if WHAT == "skip":
    m = T["r_click"] == 0
else:
    m = T["r_click"] == 1
key = np.unique(T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]); Lu, Li = key // NI, key % NI
half = (Lu * 2654435761 % 1000003) % 2; F = []
for h in (0, 1):
    mm = half == h; M = sp.csr_matrix((np.ones(mm.sum()), (Lu[mm], Li[mm])), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** 0.4) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.35)
    _, s, Vt = svds(Mn, k=K, random_state=0); o = np.argsort(-s); F.append((Vt[o].T * s[o], cc))
ok = (F[0][1] >= MINC) & (F[1][1] >= MINC); A, B = F[0][0][ok], F[1][0][ok]; A -= A.mean(0); B -= B.mean(0)
w = lambda X: np.linalg.svd(X, full_matrices=False)[0]
print(f"{DATA:18s} {WHAT:5s} items {ok.sum():,}: " + " ".join(f"{x:.2f}" for x in np.linalg.svd(w(A).T @ w(B), compute_uv=False)))
