#!/usr/bin/env python3
"""box1 (12:3x proposal): does J6's per-side evidence-z standardisation hurt out of period? On d6: (a) J6-n16 d6 as shipped (C6 per-side z
stats) vs (b) the same J6 with the C4 (va) z constants applied at C6 (box1_j6_zfix.py, ZMEAN 2.592193 / ZSD 0.919190), 16 seeds each.
Each as ADD (g per house train half) on A = probit(box5_d6_base) + f24 + R102 + W6b (g's refit per half). Primary read = d6 events NOT in
the C4 val pool (Marsellus 11:31); full d6 = record. (b) wins iff its primary 4-half mean exceeds (a)'s."""
import glob, numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
L = lambda p: np.load(p).astype(float).ravel(); zs = lambda x: (x - x.mean()) / x.std(); pr = lambda v: ndtri(rankdata(v) / (len(v) + 1))
T = np.load("data/train.npz"); d6 = np.load("box/work/combo13/box5_d6_rows.npy").astype(np.int64); yd = L("box/work/combo13/box5_d6_y.npy").astype(int)
pool_ev = np.unique(T["r_ev"][np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]]); keep = ~np.isin(T["r_ev"][d6], pool_ev)
print(f"d6 rows {len(d6):,}; not in C4 pool {keep.mean():.3f} ({keep.sum() // 10:,} events)", flush=True)
B0 = pr(L("box/work/combo13/box5_d6_base_va.npy"))
X6 = [zs(L("box/work/bu08/magpie_d6_f24.npy")), zs(L("box/work/bu08/magpie_d6_r102.npy")), zs(L("box/work/bu08/wolf_w6b_d6.npy"))]; GG = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27]
r = np.random.default_rng(0); E = len(yd) // 10; H = [np.repeat(r.random(E) < 0.5, 10) for _ in range(2)]; SP = [H[0], ~H[0], H[1], ~H[1]]
B6 = []
for tr in SP:
    g = [0.18, 0.0, 0.15]
    for _ in range(2):
        for j in range(3): g[j] = max(GG, key=lambda v: A(yd[tr], (B0 + sum((v if i == j else g[i]) * X6[i] for i in range(3)))[tr]))
    B6.append(B0 + sum(g[i] * X6[i] for i in range(3)))
G = np.round(np.arange(-0.05, 0.1001, 0.0025), 4)
cols = {"(a) per-side C6 z (shipped)": zs(L("box/work/j6b1/clx/box1_j6n16_d6.npy")),
        "(b) C4 z constants at C6": zs(np.mean([L(f) for f in sorted(glob.glob("box/work/j6b1/zfix/jcl_zfixva_b12_bua0.45*_d6.npy"))], 0))}
print(f"(b) seeds: {len(glob.glob('box/work/j6b1/zfix/jcl_zfixva_b12_bua0.45*_d6.npy'))}; corr(a, b) {np.corrcoef(*cols.values())[0, 1]:.5f}", flush=True)
for nm, c in cols.items():
    for tag, msk in (("PRIMARY (not in C4 pool)", keep), ("record (full d6)", np.ones(len(yd), bool))):
        d = []
        for k, tr in enumerate(SP):
            trm = tr & msk; te = ~tr & msk; b = B6[k]
            g = max(G, key=lambda gg: A(yd[trm], b[trm] + gg * c[trm])); d.append((g, A(yd[te], b[te] + g * c[te]) - A(yd[te], b[te])))
        print(f"{nm:30s} {tag:26s} g {[q[0] for q in d]} d {np.round([q[1] * 1e6 for q in d]).astype(int).tolist()}e-6 mean {np.mean([q[1] for q in d]):+.7f}", flush=True)
