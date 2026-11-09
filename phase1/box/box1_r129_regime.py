#!/usr/bin/env python3
"""box1 R129 sampler-regime stratified calibration (Marsellus 00:33). Per event: pop_e = slate mean log1p(item impressions < C4),
taste_e = slate mean cos(Rocchio user (clicks < C4, R25 c4 items), item); 2-D k-means (k 3) on standardised (pop, taste) fitted on
a sample of TRAIN events < C4 (label-free), val events assigned. P4's event-level offset sum O_e = event mean of (0.07 f24 + 0.02 R102)
+ 0.147 m95 (m95 = event mean of std probit-rank(box5_r95clogit)). Candidate = P4 + (s_r - 1) O_e per regime r; s_r by coordinate grid
on the house TRAIN half, applied raw and shrunk halfway to 1 on the TEST half (2 reps x 2 halves) + stitched bootstrap.
  python box/box1_r129_regime.py
"""
import numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
C4 = 1737676800; NI = 50000; W = "box/work/combo13"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; n = len(y); E = n // 10
T = np.load("data/train.npz"); r_ev, r_u, r_i, r_c, ets = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
pre = ets[r_ev] < C4
imp = np.bincount(r_i[pre], minlength=NI).astype(float); lpop = np.log1p(imp)
V = unit(np.load("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64))
hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hk = T["h_ts"] < C4
cu = np.r_[hu[hk], r_u[pre & (r_c == 1)]]; ci = np.r_[T["h_item"][hk].astype(np.int64), r_i[pre & (r_c == 1)]]
NU = int(max(cu.max(), r_u.max())) + 1; Us = np.zeros((NU, V.shape[1])); np.add.at(Us, cu, V[ci]); U = unit(Us)
def feats(rows):   # rows: train row indices grouped in 10s by event
    p = lpop[r_i[rows]].reshape(-1, 10).mean(1); t = (U[r_u[rows]] * V[r_i[rows]]).sum(1).reshape(-1, 10).mean(1)
    return np.c_[p, t]
# train events < C4 (sample), rows grouped by event
o = np.argsort(r_ev, kind="stable"); evrows = o.reshape(-1, 10); trev = np.flatnonzero(ets < C4)
rng = np.random.default_rng(0); sel = rng.choice(trev, min(200_000, len(trev)), replace=False)
Ftr = feats(evrows[sel].ravel()); mu, sd = Ftr.mean(0), Ftr.std(0)
km = KMeans(3, n_init=10, random_state=0).fit((Ftr - mu) / sd)
assert (r_ev[vri].reshape(-1, 10) == r_ev[vri].reshape(-1, 10)[:, :1]).all()
Fva = feats(vri); reg = km.predict((Fva - mu) / sd)
cent = km.cluster_centers_ * sd + mu
print("regime centres (mean log-pop, mean taste cos) and val event shares:")
for r in range(3): print(f"  regime {r}: pop {cent[r, 0]:.3f}, taste {cent[r, 1]:+.3f}, val share {(reg == r).mean():.3f}, has-click {y.reshape(-1, 10).max(1)[reg == r].mean():.3f}")
zst = lambda v: (lambda q: (q - q.mean()) / q.std())(ndtri(rankdata(v) / (len(v) + 1)))
def load(path, rows=None):
    v = np.load(path).ravel().astype(float)
    if rows is None: return v
    r = np.load(rows); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    out = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)]); return np.where(np.isnan(out), np.nanmedian(out), out)
emean = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
f24 = load(f"{W}/fm_f24_va.npy"); r102 = load(f"{W}/box3_r102_va.npy"); z95 = zst(load(f"{W}/box5_r95clogit_va.npy", f"{W}/box5_r95clogit_Rva.npy"))
O = emean(0.07 * f24 + 0.02 * r102) + 0.147 * emean(z95)
base = np.load(f"{W}/box2_PROBE_P4_va.npy").ravel().astype(float); regr = np.repeat(reg, 10)
G = [0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]
def cand(s): return base + sum((s[r] - 1) * O * (regr == r) for r in range(3))
res = {"raw": [], "shrunk": []}; outs = {"raw": np.zeros(n), "shrunk": np.zeros(n)}; rng = np.random.default_rng(0)
for rep in range(2):
    half = np.repeat(rng.random(E) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr; s = [1.0, 1.0, 1.0]
        for _ in range(2):   # coordinate ascent over regimes
            for r in range(3):
                best = max(G, key=lambda g: roc_auc_score(y[tr], cand([g if k == r else s[k] for k in range(3)])[tr])); s[r] = best
        b0 = roc_auc_score(y[te], base[te])
        for nm, ss in (("raw", s), ("shrunk", [1 + 0.5 * (v - 1) for v in s])):
            c = cand(ss); res[nm].append((ss, roc_auc_score(y[te], c[te]) - b0))
            if rep == 0: outs[nm][te] = c[te]
        print(f"rep {rep}: s {s} -> test raw {res['raw'][-1][1]:+.6f}, shrunk {res['shrunk'][-1][1]:+.6f}", flush=True)
def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); u_, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
g_ = np.random.default_rng(1); W_ = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
for nm in ("raw", "shrunk"):
    d = np.array([x[1] for x in res[nm]]); ds = np.array([wauc(outs[nm], w) - wauc(base, w) for w in W_])
    print(f"R129 {nm}: mean test delta {d.mean():+.6f} ({int((d > 0).sum())}/4) | bootstrap P>0 {(ds > 0).mean():.3f}, 10th pct {np.percentile(ds, 10):+.6f}")
