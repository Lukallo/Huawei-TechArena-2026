import sys, itertools; sys.path.insert(0, "/root/w/s")
import numpy as np
from scipy.stats import rankdata
from wauc import Sc, E
L = lambda f: np.load(f).astype(np.float64).ravel()
u = lambda v: rankdata(v) / len(v)
u5 = u(L("/root/w/dl/box2_PROBE_P5_va.npy"))
Ds = {"P6": u(L("/root/w/dl/box2_PROBE_P6_va.npy")) - u5, "P9": u(L("/root/w/cand/box2_PROBE_P9_va.npy")) - u5, "P10": u(L("/root/w/dl/P10_va.npy")) - u5}
pub = {"P6": -16e-6, "P9": -39e-6, "P10": -48e-6}
K = list(Ds); one = np.ones(E); a0 = Sc(u5).auc(one)
pts, ys = [], []
for s in itertools.product([0, 0.5, 1.0], repeat=3):
    sc = u5 + sum(si * Ds[k] for si, k in zip(s, K)); pts.append(s); ys.append(Sc(sc).auc(one) - a0)
P, y = np.array(pts), np.array(ys)
# f = sum a_k s_k - sum_{j<=k} b_jk s_j s_k
cols = [P[:, i] for i in range(3)] + [P[:, i] * P[:, j] for i in range(3) for j in range(i, 3)]
X = np.column_stack(cols); coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
a_val = coef[:3]; q = coef[3:]; B = np.zeros((3, 3)); idx = 0
for i in range(3):
    for j in range(i, 3):
        if i == j: B[i, i] = -q[idx]
        else: B[i, j] = B[j, i] = -q[idx] / 2
        idx += 1
print("val fit rms resid e-6:", np.sqrt(np.mean((X @ coef - y) ** 2)) * 1e6)
print("val alpha e-6:", dict(zip(K, np.round(a_val * 1e6, 1)))); print("val curvature B e-6:\n", np.round(B * 1e6, 1))
a_pub = np.array([pub[k] + B[i, i] for i, k in enumerate(K)])
print("public-anchored alpha e-6:", dict(zip(K, np.round(a_pub * 1e6, 1))))
chk = lambda s: a_pub @ s - s @ B @ s
print(f"check RAY (s9=0.4): predicted {chk(np.array([0, 0.4, 0]))*1e6:+.1f} vs observed +37")
s_opt = 0.5 * np.linalg.solve(B, a_pub); print("unconstrained optimum s:", dict(zip(K, np.round(s_opt, 3))), f"f* {chk(s_opt)*1e6:+.1f}")
# constrained s >= 0 grid
best = max(((chk(np.array(s)), s) for s in itertools.product(np.arange(0, 1.01, 0.05), repeat=3)), key=lambda t: t[0])
print(f"best s>=0 on grid: {dict(zip(K, np.round(best[1], 2)))} f {best[0]*1e6:+.1f}e-6")
for k in K:
    i = K.index(k); s = np.zeros(3); s[i] = a_pub[i] / (2 * B[i, i]); print(f"single {k}: s* {s[i]:.2f} f* {chk(s)*1e6:+.1f}")
