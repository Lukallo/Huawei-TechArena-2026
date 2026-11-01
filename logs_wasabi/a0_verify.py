"""loop-wasabi A0 check: the local tsfx24g bag vs the pool's va_tsfx24g (rank correlation on the pool's va_rowidx rows)."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

z = np.load("data/pool/pool_r6_rg.npz")
ri, y = z["va_rowidx"], z["y_va"]
p = np.load("data/pt2tsx24g_pva_bag.npy"); R = np.load("data/pt2tsx24g_Rva.npy"); yv = np.load("data/pt2tsx24g_yva.npy")
R0 = np.load("data/spec/pt2tsn24_Rva.npy")
print("Rva == spec/pt2tsn24_Rva:", bool((R == R0).all()), "| rows", len(R), "pool rows", len(ri))
pos = {r: i for i, r in enumerate(R.tolist())}
miss = sum(r not in pos for r in ri.tolist()); print("pool rows missing from local Rva:", miss)
idx = np.array([pos[r] for r in ri.tolist()])
print("labels agree on pool rows:", bool((yv[idx] == y).all()))
q = z["va_tsfx24g"]
print(f"standalone AUC: local full-val {roc_auc_score(yv, p):.5f} | local on pool rows {roc_auc_score(y, p[idx]):.5f} "
      f"| pool va_tsfx24g {roc_auc_score(y, q):.5f}")
rho = spearmanr(p[idx], q).correlation
ev = (np.arange(len(ri)) // 10)
w = []
for a, b in ((p[idx], q),):
    A = a.reshape(-1, 10).argsort(1).argsort(1); B = b.reshape(-1, 10).argsort(1).argsort(1)
    w = np.mean([np.corrcoef(A[i], B[i])[0, 1] for i in range(0, len(A), 7)])
print(f"SPEARMAN global {rho:.5f} | mean within-event Spearman (every 7th event) {w:.4f} -> {'PASS' if rho >= 0.99 else 'FAIL'} (>= 0.99)")
