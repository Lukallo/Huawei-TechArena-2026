#!/usr/bin/env python3
"""box4 JOB-adarsh-r8-3 (a): H33 one-click budget rider on P5, 4-leg gate, declared before any read (per-half bootstrap form).
col = box4_evmass.col_from_p(cross_iso(base, ev, y), ev) (= fe/evmass.py @86a77bf6, T 0.7, event-level cross-fit, seed 3); added as w * z(col),
w >= 0 picked per house train half on GRID 0 .. 0.06 step 0.0025 (adarsh: w > 0, ~0.02).
VAL: base = P5_va (box2_PROBE_P5_va 6653aceb, probit scale). House halves rng(0) x 2: select {0,1} / confirm {2,3}. Reads: STANDARD (per-half boot,
1000 event resamples within each confirm half, averaged) + DELAY-weighted (vincent_delayw_va 0cdf0336) + ACTIVITY-weighted (butch_actw4d_fine_va
bd621b61, mia-cleared 13:23). D6: base = probit(box5_d6_base) + P5's offsets at C6 (0.07 f24 6f3a4afd + 0.02 R102 90894ee8 + 0.034 W6b a9416101
+ r95 in P5's form from box5_r95clogit_c6_va 6cf4c9a6); col cross-fit on that base with d6 labels; same halves on d6 events; 4-half mean + per-half boot.
Pass (adarsh's job + the 4-leg rule): standard conf > 0 with P >= 0.85, delay-wtd conf > 0, activity-wtd conf > 0, d6 4-half > 0."""
import hashlib, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as A
sys.path.insert(0, "box"); import box4_evmass as EM
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
L = lambda p: np.load(p).astype(np.float64).ravel(); zs = lambda v: (v - v.mean()) / v.std()
GRID = np.round(np.arange(0, 0.06 + 1e-9, 0.0025), 4)
def halves(n):
    r = np.random.default_rng(0); S = []
    for _ in range(2):
        h = np.repeat(r.random(n) < 0.5, 10); S += [h, ~h]
    return S
def wauc(y, s, w):
    o = np.argsort(s, kind="mergesort"); _, inv = np.unique(s[o], return_inverse=True)
    wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
def gate(lab, y, B, c, wts=None):
    S = halves(len(y) // 10); d, gs, st, sb, ws = [], [], {}, {}, {}
    for k, tr in enumerate(S):
        te = ~tr; g = GRID[int(np.argmax([A(y[tr], B[tr] + g * c[tr]) for g in GRID]))]; gs.append(float(g)); s = B + g * c
        d.append(A(y[te], s[te]) - A(y[te], B[te])); st[k], sb[k] = s, B
        for wn, w in (wts or {}).items(): ws.setdefault(wn, []).append(wauc(y[te], s[te], w[te]) - wauc(y[te], B[te], w[te]))
    d = np.array(d); bt = []
    for k in (2, 3):
        ev = np.flatnonzero(~S[k]).reshape(-1, 10); r = np.random.default_rng(k); b = []
        for _ in range(1000):
            ix = ev[r.integers(0, len(ev), len(ev))].ravel(); b.append(A(y[ix], st[k][ix]) - A(y[ix], sb[k][ix]))
        bt.append(np.array(b))
    bt = (bt[0] + bt[1]) / 2
    print(f"{lab}: [{' '.join(f'{x * 1e6:+.0f}' for x in d)}]e-6 sel {d[:2].mean():+.6f} conf {d[2:].mean():+.6f} 4-half {d.mean():+.6f} g {gs} "
          f"per-half-boot P {(bt > 0).mean():.3f} p10 {np.percentile(bt, 10):+.6f}", flush=True)
    for wn, v in ws.items(): v = np.array(v); print(f"   {wn}: [{' '.join(f'{x * 1e6:+.0f}' for x in v)}]e-6 conf {v[2:].mean():+.6f}", flush=True)
    return d
# ---- VAL
assert md5("../box4_p5/chk_box2_PROBE_P5/box2_PROBE_P5_va.npy") == "6653aceb"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); T = np.load("data/train.npz"); y = Z["y_va"].astype(int); ev = T["r_ev"][Z["va_rowidx"]]
B = L("../box4_p5/chk_box2_PROBE_P5/box2_PROBE_P5_va.npy"); col = zs(EM.col_from_p(EM.cross_iso(B, ev, y), ev).astype(np.float64))
DW, AW = L("../box4_r98/r174/vincent_delayw_va.npy"), L("../box4_r98/h33/butch_actw4d_fine_va.npy")
assert md5("../box4_r98/r174/vincent_delayw_va.npy") == "0cdf0336" and md5("../box4_r98/h33/butch_actw4d_fine_va.npy") == "bd621b61"
print(f"VAL: P5 AUC {A(y, B):.5f}; share of events with S_e > 0.7: {(col.reshape(-1, 10)[:, 0] < col.max() - 1e-9).mean():.3f}", flush=True)
gate("VAL STANDARD", y, B, col, {"DELAY-weighted": DW, "ACTIVITY-weighted": AW})
# ---- D6
D = "../box4_r98/d6"; y6 = L(f"{D}/box5_d6_y.npy").astype(int); r6 = np.load(f"{D}/box5_d6_rows.npy"); ev6 = T["r_ev"][r6]
x = L(f"{D}/box5_r95clogit_c6_va.npy"); z = norm.ppf(rankdata(x) / (len(x) + 1)); z = (z - z.mean()) / z.std(); m = np.repeat(z.reshape(-1, 10).mean(1), 10)
OFF6 = 0.07 * L(f"{D}/magpie_d6_f24.npy") + 0.02 * L(f"{D}/magpie_d6_r102.npy") + 0.034 * L(f"{D}/wolf_w6b_d6.npy") + 0.147 * m + 0.059 * (z - m)
B6 = norm.ppf(rankdata(L(f"{D}/box5_d6_base_va.npy")) / (len(y6) + 1)) + OFF6
col6 = zs(EM.col_from_p(EM.cross_iso(B6, ev6, y6), ev6).astype(np.float64))
print(f"D6: base AUC {A(y6, B6):.5f}", flush=True)
gate("D6", y6, B6, col6)
print("H33_GATE_DONE", flush=True)
