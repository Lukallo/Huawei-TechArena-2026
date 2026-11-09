#!/usr/bin/env python3
"""box4 R167-W6b gate (pre-declared 09:40): SWAP P5's W6b for the 16-IS-seed rebuild at the shipped g 0.034, no refit of g.
VAL: base P5_va; new = P5_va - 0.034 * w6b_shipped + 0.034 * w6b16; 4 house halves (rng(0) x 2 reps), delta per test half; select {0,1} /
confirm {2,3}; PER-HALF bootstrap (declared 09:40): within each confirm half, 1000 event resamples of the AUC delta, averaged over the 2 halves.
D6: base = probit(box5_d6_base) + g_f24 f24 + g_r102 R102 + g_w W6b_shipped(d6) with g's refit per train half (coordinate ascent); new = same
g's with W6b16(d6) in place of W6b_shipped(d6); delta per test half; same bootstrap. Pass = val conf > 0, P >= 0.85 AND d6 4-half > 0."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
L = lambda p: np.load(p).astype(np.float64).ravel(); pr = lambda x: ndtri(rankdata(x) / (len(x) + 1))
def z(a): a = (a - a.mean()) / a.std(); lo, hi = np.percentile(a, [0.1, 99.9]); return np.clip(a, lo, hi)
def w16(side):
    p = np.mean([np.load(f"box/work/w6b16/w6_raw_bl5_sa0.5_s{s}{side}.npz.npy")[0].astype(np.float64) for s in range(16)], 0)
    l = np.log(p + 1e-9) - np.log(1 - p + 1e-9); return (l - l.mean()) / l.std()
def halves(n):
    r = np.random.default_rng(0); S = []
    for _ in range(2):
        h = np.repeat(r.random(n) < 0.5, 10); S += [h, ~h]
    return S
def boot_half(y, a, b, te, B=1000, seed=1):
    idx = np.flatnonzero(te); ev = idx.reshape(-1, 10); r = np.random.default_rng(seed); out = []
    for _ in range(B):
        k = ev[r.integers(0, len(ev), len(ev))].ravel(); out.append(A(y[k], b[k]) - A(y[k], a[k]))
    return np.array(out)
def report(name, y, base, new, S):
    d = np.array([A(y[~tr], new[~tr]) - A(y[~tr], base[~tr]) for tr in S]) if not isinstance(base, list) else \
        np.array([A(y[~tr], new[k][~tr]) - A(y[~tr], base[k][~tr]) for k, tr in enumerate(S)])
    bb = [boot_half(y, base[k] if isinstance(base, list) else base, new[k] if isinstance(new, list) else new, ~S[k], seed=k) for k in (2, 3)]
    bt = (bb[0] + bb[1]) / 2; P = (bt > 0).mean()
    print(f"{name}: [{' '.join(f'{x * 1e6:+.0f}' for x in d)}]e-6 sel {d[:2].mean():+.6f} conf {d[2:].mean():+.6f} 4-half {d.mean():+.6f} "
          f"per-half-boot P {P:.3f} p10 {np.percentile(bt, 10):+.6f}", flush=True)
# VAL
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); P5 = L("../box4_p5/chk_box2_PROBE_P5/box2_PROBE_P5_va.npy")
ws, wn = L("../box4_r98/r89/wolf_w6b_va.npy"), w16("_va"); new = P5 - 0.034 * ws + 0.034 * wn
print(f"VAL: corr(w6b16, shipped) {np.corrcoef(wn, ws)[0, 1]:.5f}; AUC w6b16 {A(y, wn):.5f} vs shipped {A(y, ws):.5f}", flush=True)
report("VAL SWAP@0.034", y, P5, new, halves(len(y) // 10))
# D6
D = "../box4_r98/d6"; y6 = L(f"{D}/box5_d6_y.npy").astype(int); b6 = pr(L(f"{D}/box5_d6_base_va.npy"))
f24, r102, wsd, wnd = z(L(f"{D}/magpie_d6_f24.npy")), z(L(f"{D}/magpie_d6_r102.npy")), z(L(f"{D}/wolf_w6b_d6.npy")), z(w16("_rows6"))
GG = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27]; S6 = halves(len(y6) // 10); Bs, Bn = [], []
for tr in S6:
    g = [0.18, 0.0, 0.15]; X = [f24, r102, wsd]
    for _ in range(2):
        for j in range(3): g[j] = max(GG, key=lambda v: A(y6[tr], (b6 + sum((v if i == j else g[i]) * X[i] for i in range(3)))[tr]))
    Bs.append(b6 + g[0] * f24 + g[1] * r102 + g[2] * wsd); Bn.append(b6 + g[0] * f24 + g[1] * r102 + g[2] * wnd)
print(f"D6: corr(w6b16_d6, shipped_d6) {np.corrcoef(wnd, wsd)[0, 1]:.5f}; AUC {A(y6, wnd):.5f} vs {A(y6, wsd):.5f}", flush=True)
report("D6 SWAP@refit-g", y6, Bs, Bn, S6)
