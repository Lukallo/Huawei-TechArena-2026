#!/usr/bin/env python3
"""box1 J6y gate (pre-registered 09:0x): seed-averaged jcl column of an ARM (std per side).
VAL: ADD on P5 (box2_PROBE_P5_va 6653aceb), g per house train half (grid -0.05..0.08 step 0.0025), sel {0,1} / conf {2,3}, stitched confirm
boot P (300 event resamples).  D6: ADD on probit(box5_d6_base) + f24 + R102 + W6b (magpie_d6_f24 / magpie_d6_r102 / wolf_w6b_d6, their g's
refit per train half, 2-pass coordinate ascent), then the column's g per half; within-part sign (the column is within-event by construction).
Candidate iff val conf > 0 with P >= 0.85 AND d6 4-half mean > 0.   ARM=D python box/box1_j6y_gate.py"""
import os, glob, numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
import re
ARM = os.environ["ARM"]; O = os.environ.get("ODIR", "box/work/j6b1/out"); PAT = os.environ.get("PAT")   # PAT: regex on the file name before _<mode>.npy
L = lambda p: np.load(p).astype(float).ravel(); zs = lambda x: (x - x.mean()) / x.std()
pr = lambda v: ndtri(rankdata(v) / (len(v) + 1))
def col(mode):
    if PAT: fs = sorted(f for f in glob.glob(f"{O}/jcl_*_{mode}.npy") if re.fullmatch(PAT, os.path.basename(f)[:-len(f"_{mode}.npy")]))
    else: fs = sorted(glob.glob(f"{O}/jcl_{ARM}_b12_bua0.45*_{mode}.npy"))
    return zs(np.mean([L(f) for f in fs], 0)), len(fs)
G = np.round(np.arange(-0.05, 0.0801, 0.0025), 4)
def halves(n):
    r = np.random.default_rng(0); E = n // 10; return [np.repeat(r.random(E) < 0.5, 10) for _ in range(2)]
def bootP(y, st, b):
    E = len(y) // 10; r = np.random.default_rng(1)
    def wauc(sc, w):
        o = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o], return_inverse=True)
        wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
        return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
    ds = [(lambda w: wauc(st, w) - wauc(b, w))(np.repeat(np.bincount(r.integers(0, E, E), minlength=E).astype(float), 10)) for _ in range(300)]
    return float((np.array(ds) > 0).mean())
def gate(y, bases, c):
    H = halves(len(y)); out = []; st = None
    for k, tr in enumerate([H[0], ~H[0], H[1], ~H[1]]):
        b = bases[k] if isinstance(bases, list) else bases; te = ~tr
        g = max(G, key=lambda gg: A(y[tr], b[tr] + gg * c[tr])); out.append((float(g), A(y[te], b[te] + g * c[te]) - A(y[te], b[te])))
        if k >= 2:
            if st is None: st = np.zeros(len(y)); bs = np.zeros(len(y))
            st[te] = (b + g * c)[te]; bs[te] = b[te]
    return out, bootP(y, st, bs)
cv, nv = col("va"); cd, nd = col("d6"); ce, ne = col("ev")
yv = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); P5 = L("box/work/combo13/box2_PROBE_P5_va.npy")
BADD = os.environ.get("BASEADD")   # "va_file,d6_file,g": e.g. J6-n16 at 0.025 -> the base becomes P10 (P5 + 0.025 J6-n16) on val and its d6 mirror
if BADD:
    _fv, _fd, _g = BADD.split(","); P5 = P5 + float(_g) * zs(L(_fv)); print(f"base + {_g} x {_fv} (P10 mirror)", flush=True)
ov, Pv = gate(yv, P5, cv)
yd = L("box/work/combo13/box5_d6_y.npy").astype(int); B0 = pr(L("box/work/combo13/box5_d6_base_va.npy"))
X6 = [zs(L("box/work/bu08/magpie_d6_f24.npy")), zs(L("box/work/bu08/magpie_d6_r102.npy")), zs(L("box/work/bu08/wolf_w6b_d6.npy"))]; GG = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27]
H6 = halves(len(yd)); B6 = []
for tr in [H6[0], ~H6[0], H6[1], ~H6[1]]:
    g = [0.18, 0.0, 0.15]
    for _ in range(2):
        for j in range(3): g[j] = max(GG, key=lambda v: A(yd[tr], (B0 + sum((v if i == j else g[i]) * X6[i] for i in range(3)))[tr]))
    B6.append(B0 + sum(g[i] * X6[i] for i in range(3)) + (float(BADD.split(",")[2]) * zs(L(BADD.split(",")[1])) if BADD else 0))
od, Pd = gate(yd, B6, cd)
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
wshare = 1 - em(cd).var() / cd.var()
dv = [q[1] for q in ov]; dd = [q[1] for q in od]
cand = np.mean(dv[2:]) > 0 and Pv >= 0.85 and np.mean(dd) > 0
print(f"ARM {ARM} (seeds va/d6/ev {nv}/{nd}/{ne}; ev finite {np.isfinite(ce).all()}): VAL g {[q[0] for q in ov]} d {np.round(np.array(dv) * 1e6).astype(int).tolist()}e-6 sel {np.mean(dv[:2]):+.7f} conf {np.mean(dv[2:]):+.7f} P {Pv:.3f} | "
      f"D6 g {[q[0] for q in od]} d {np.round(np.array(dd) * 1e6).astype(int).tolist()}e-6 mean {np.mean(dd):+.7f} P {Pd:.3f}, within-share {wshare:.3f} (within sign = total sign {'+' if np.mean(dd) > 0 else '-'}) -> {'CANDIDATE' if cand else 'not a candidate'}", flush=True)
for m, c in (("va", cv), ("d6", cd), ("ev", ce)): np.save(f"{O}/box1_j6y_{ARM}_{m}.npy", c.astype(np.float32))
