"""box4 J40f stage gate: compare sphfit_x arms at one cutoff. Bit-check the control vs the production file, print each arm's
within lines from its log, and split-half c_AB = mean per-item cos of the two user-half fits after orthogonal Procrustes,
over items with >= S pre-cutoff clicks in BOTH halves (S = 5, 10, 20).
  python box/box4_sf_cab.py <prod_sphfit.npy> <dir with {arm}.npy, {arm}_h0.npy, {arm}_h1.npy> <arm> [<arm> ...]
"""
import sys
import numpy as np
prod, d, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
C4 = 1737331200 + 4 * 86400
ck = (T["r_click"] == 1) & (T["e_ts"][T["r_ev"]] < C4); u = T["e_user"][T["r_ev"][ck]].astype(np.int64); i = T["r_item"][ck]
hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hm = T["h_ts"] < C4
u = np.r_[u, hu[hm]]; i = np.r_[i, T["h_item"][hm]]
key = np.unique(u * 50000 + i); u, i = key // 50000, key % 50000           # unique (user, item) click pairs before C4
h = ((u * 2654435761) >> 9) % 2
n0 = np.bincount(i[h == 0], minlength=50000); n1 = np.bincount(i[h == 1], minlength=50000)
P = np.load(prod)
for a in arms:
    full = np.load(f"{d}/{a}.npy")
    line = f"{a}: |full - prod| max {np.abs(full - P).max():.2e}" + ("  (BIT-IDENTICAL)" if np.array_equal(full, P) else "")
    A, B = np.load(f"{d}/{a}_h0.npy"), np.load(f"{d}/{a}_h1.npy")
    for S in (5, 10, 20):
        m = (n0 >= S) & (n1 >= S)
        U_, _, Vt = np.linalg.svd(A[m].T @ B[m]); R = U_ @ Vt                # A @ R ~ B
        cos = ((A[m] @ R) * B[m]).sum(1) / (np.linalg.norm(A[m], axis=1) * np.linalg.norm(B[m], axis=1) + 1e-9)
        line += f" | c_AB(S>={S}, {int(m.sum()):,} items) {cos.mean():.4f}"
    print(line, flush=True)
