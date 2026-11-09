#!/usr/bin/env python3
"""box1 R129b per-CANDIDATE source classes (Lee's note): each candidate row's (log1p item impressions < C4, cos(Rocchio user < C4, R25
item)) -> 2-D k-means (k 3) fitted on a sample of TRAIN rows < C4; candidate = P4 + a_c (one additive shift per class), a_c by
coordinate grid on the house TRAIN half, raw and shrunk halfway, test-half deltas + stitched bootstrap.  python box/box1_r129b_cand.py"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
C4 = 1737676800; NI = 50000
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; n = len(y); E = n // 10
T = np.load("data/train.npz"); r_ev, r_u, r_i, r_c, ets = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); pre = ets[r_ev] < C4
lpop = np.log1p(np.bincount(r_i[pre], minlength=NI).astype(float)); V = unit(np.load("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64))
hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hk = T["h_ts"] < C4
cu = np.r_[hu[hk], r_u[pre & (r_c == 1)]]; ci = np.r_[T["h_item"][hk].astype(np.int64), r_i[pre & (r_c == 1)]]
Us = np.zeros((int(max(cu.max(), r_u.max())) + 1, 8)); np.add.at(Us, cu, V[ci]); U = unit(Us)
f = lambda rows: np.c_[lpop[r_i[rows]], (U[r_u[rows]] * V[r_i[rows]]).sum(1)]
rng = np.random.default_rng(0); tr_rows = rng.choice(np.flatnonzero(pre), 1_000_000, replace=False); Ft = f(tr_rows); mu, sd = Ft.mean(0), Ft.std(0)
km = KMeans(3, n_init=10, random_state=0).fit((Ft - mu) / sd); cls = km.predict((f(vri) - mu) / sd); cent = km.cluster_centers_ * sd + mu
for c in range(3): m = cls == c; print(f"class {c}: log-pop {cent[c, 0]:.2f}, taste {cent[c, 1]:+.3f}, val share {m.mean():.3f}, CTR {y[m].mean():.4f}")
base = np.load("box/work/combo13/box2_PROBE_P4_va.npy").ravel().astype(float); G = [-0.15, -0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.15]
cand = lambda a: base + sum(a[c] * (cls == c) for c in range(3))
res = {"raw": [], "shrunk": []}; outs = {"raw": np.zeros(n), "shrunk": np.zeros(n)}; rng = np.random.default_rng(0)
for rep in range(2):
    half = np.repeat(rng.random(E) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr; a = [0.0, 0.0, 0.0]
        for _ in range(2):
            for c in range(3): a[c] = max(G, key=lambda g: roc_auc_score(y[tr], cand([g if k == c else a[k] for k in range(3)])[tr]))
        b0 = roc_auc_score(y[te], base[te])
        for nm, aa in (("raw", a), ("shrunk", [0.5 * v for v in a])):
            cc = cand(aa); res[nm].append(roc_auc_score(y[te], cc[te]) - b0)
            if rep == 0: outs[nm][te] = cc[te]
        print(f"rep {rep}: a {a} -> test raw {res['raw'][-1]:+.6f}, shrunk {res['shrunk'][-1]:+.6f}", flush=True)
def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); u_, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
g_ = np.random.default_rng(1); W_ = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
for nm in ("raw", "shrunk"):
    d = np.array(res[nm]); ds = np.array([wauc(outs[nm], w) - wauc(base, w) for w in W_])
    print(f"R129b {nm}: mean test delta {d.mean():+.6f} ({int((d > 0).sum())}/4) | bootstrap P>0 {(ds > 0).mean():.3f}, 10th pct {np.percentile(ds, 10):+.6f}")
