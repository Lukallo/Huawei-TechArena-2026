#!/usr/bin/env python3
# box4 generic two-period ADD gate (from box4_L1_gate.py): VAL base = P5_va, candidate CVA; D6 base = box5_d6_base + f24/R102/W6b refit (P5 analogue, no r95), candidate CD6. Raw column, g per train half on GRID (GMAX/GSTEP).
"""box4 JOB-adarsh-r8-2: two-period gate of Fable L1 (group x time-bucket CTR lift, raw logit offset) over P7, pre-registered rule
(as for P7's offsets): keep only if BOTH legs positive.
VAL leg: base = box2_PROBE_P7_va (a551ae0b); ADD g·L1, g per train half on GRID; house halves rng(seed) x 2 reps, select {0,1} /
  confirm {2,3}; seed 0 = decisive (stitched confirm-half 1000-event bootstrap), seeds 1-5 = the refit bag (mean of 4-half deltas).
D6 leg: y = box5_d6_y, base = probit(box5_d6_base) + P7's fixed rest (gA5_dm 0.0375, tb14max 0.0175, i_limp 0.01625, anti10 0.01875,
  cdm −0.0125; z own side + 0.1/99.9 clip) + f24 / R102 / W6b with g refit per train half (coordinate ascent, as vincent_member_gate);
  ADD g·L1_d6 per train half; same 2 x 2 halves on the d6 events; 4-half mean + stitched confirm bootstrap.
"""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A

L = lambda p: np.load(p).astype(np.float64).ravel(); pr = lambda x: ndtri(rankdata(x) / (len(x) + 1))
def z(a): a = (a - a.mean()) / a.std(); lo, hi = np.percentile(a, [0.1, 99.9]); return np.clip(a, lo, hi)
import os
GRID = np.round(np.arange(float(os.environ.get("GMIN", -0.2)), float(os.environ.get("GMAX", 0.4)) + 1e-9, float(os.environ.get("GSTEP", 0.01))), 3)   # GMAX / GSTEP: grid (0.4 cap bound at 04:4x run -> widened)
def halves(nev, seed):
    r = np.random.default_rng(seed); S = []
    for _ in range(2):
        h = np.repeat(r.random(nev) < 0.5, 10); S += [h, ~h]
    return S
def wauc(sc, y, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
def gate(y, B, c, S, boot=False):
    d, gs, st, sb = [], [], None, None
    st = np.zeros(len(y)); sb = np.zeros(len(y))
    for k, tr in enumerate(S):
        b = B[k] if isinstance(B, list) else B; te = ~tr
        g = GRID[int(np.argmax([A(y[tr], b[tr] + g * c[tr]) for g in GRID]))]; gs.append(float(g))
        d.append(A(y[te], b[te] + g * c[te]) - A(y[te], b[te]))
        if k >= 2: st[te] = (b + g * c)[te]; sb[te] = b[te]
    d = np.array(d); P = p10 = None
    if boot:
        nev = len(y) // 10; r1 = np.random.default_rng(1)
        bt = np.array([wauc(st, y, w) - wauc(sb, y, w) for w in (np.repeat(np.bincount(r1.integers(0, nev, nev), minlength=nev).astype(float), 10) for _ in range(1000))])
        P, p10 = (bt > 0).mean(), np.percentile(bt, 10)
    return d, gs, P, p10
fmt = lambda d: "[" + " ".join(f"{x * 1e6:+.0f}" for x in d) + "]e-6"
# ---------------- VAL
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); B7 = L("../box4_p5/chk_box2_PROBE_P5/box2_PROBE_P5_va.npy"); l1 = L(os.environ["CVA"])
print(f"VAL: P5 AUC {A(y, B7):.5f}; L1 sd {l1.std():.4f}, corr with P5 {np.corrcoef(l1, B7)[0, 1]:+.4f}", flush=True)
d, gs, P, p10 = gate(y, B7, l1, halves(len(y) // 10, 0), boot=True)
print(f"VAL seed 0 (decisive): {fmt(d)} sel {d[:2].mean():+.6f} conf {d[2:].mean():+.6f} 4-half {d.mean():+.6f} g {gs} confP {P:.3f} p10 {p10:+.6f}", flush=True)
bag = [d.mean()]
for s in range(1, 6):
    d, gs, _, _ = gate(y, B7, l1, halves(len(y) // 10, s)); bag.append(d.mean()); print(f"  seed {s}: {fmt(d)} 4-half {d.mean():+.6f} g {gs}", flush=True)
print(f"VAL refit bag mean (seeds 0-5) {np.mean(bag):+.6f}", flush=True)
# ---------------- D6
D = "../box4_r98/d6"; y6 = L(f"{D}/box5_d6_y.npy").astype(int); l6 = L(os.environ["CD6"])
G7 = {}
b6 = pr(L(f"{D}/box5_d6_base_va.npy")) + sum(g * z(L(f"{D}/{k}.npy")) for k, g in G7.items())
X6 = [z(L(f"{D}/magpie_d6_f24.npy")), z(L(f"{D}/magpie_d6_r102.npy")), z(L(f"{D}/wolf_w6b_d6.npy"))]; GG = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27]
S6 = halves(len(y6) // 10, 0); B6 = []
for tr in S6:
    g = [0.18, 0.0, 0.15]
    for _ in range(2):
        for j in range(3): g[j] = max(GG, key=lambda v: A(y6[tr], (b6 + sum((v if i == j else g[i]) * X6[i] for i in range(3)))[tr]))
    B6.append(b6 + sum(g[i] * X6[i] for i in range(3)))
print(f"D6: base AUC {A(y6, B6[0]):.5f}; L1_d6 sd {l6.std():.4f} (val {l1.std():.4f})", flush=True)
d, gs, P, p10 = gate(y6, B6, l6, S6, boot=True)
print(f"D6 ADD: {fmt(d)} sel {d[:2].mean():+.6f} conf {d[2:].mean():+.6f} 4-half {d.mean():+.6f} g {gs} confP {P:.3f} p10 {p10:+.6f}", flush=True)
print("L1_GATE_DONE")
