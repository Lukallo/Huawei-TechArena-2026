"""How many latent dimensions does the data really have? Split users in halves; SVD (k=24) of each half's
normalised user x item click matrix (all clicks); canonical correlations between the two halves' item factors on
items with >= MINC clicks in both. Signal dims replicate across halves, noise dims don't. Twin = exactly 8."""
import sys
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA = sys.argv[1]; MINC = int(sys.argv[2]) if len(sys.argv) > 2 else 15; K = int(sys.argv[3]) if len(sys.argv) > 3 else 24; NU, NI = 54456, 50000
T = np.load(f"{DATA}/train.npz"); E = np.load(f"{DATA}/eval.npz")
eu = T["e_user"]; nE = len(T["e_ts"]); h_ev = np.repeat(np.arange(nE), np.diff(T["h_off"]))
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))], T["r_user"][T["r_click"] == 1]]
hi = np.r_[T["h_item"], E["h_item"], T["r_item"][T["r_click"] == 1]]
key = np.unique(hu.astype(np.int64) * NI + hi); Lu, Li = key // NI, key % NI
half = (Lu * 2654435761 % 1000003) % 2
F = []
for h in (0, 1):
    m = half == h; M = sp.csr_matrix((np.ones(m.sum()), (Lu[m], Li[m])), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** 0.4) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.35)
    _, s, Vt = svds(Mn, k=K, random_state=0); o = np.argsort(-s); F.append((Vt[o].T * s[o], cc))
ok = (F[0][1] >= MINC) & (F[1][1] >= MINC)
A, B = F[0][0][ok], F[1][0][ok]; A = A - A.mean(0); B = B - B.mean(0)
def whiten(X):
    U, s, _ = np.linalg.svd(X, full_matrices=False); return U
cc = np.linalg.svd(whiten(A).T @ whiten(B), compute_uv=False)
print(f"{DATA:18s} items {ok.sum():,}  canonical corr: " + " ".join(f"{x:.2f}" for x in cc))
