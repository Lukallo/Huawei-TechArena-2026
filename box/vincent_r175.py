#!/usr/bin/env python3
"""vincent R175 (pre-registered 13:0x): REMOVE / HALF each P5 offset, no refit; delta vs P5 on standard val, delay-weighted val
(0cdf0336) and d6 (box5_d6_base + P5's d6 offsets, events NOT in the C4 pool). r95 m / d = event mean / within part of the
std probit-rank of the r95 clogit score (verified == box2_r95m / r95d on val, corr 1.00000); d6 r95 from box5_r95clogit_c6_va."""
import sys; sys.path.insert(0, "box"); import numpy as np, pandas as pd
import vincent_gate as G
from scipy.special import ndtri
from scipy.stats import rankdata
L = lambda p: np.load(p).astype(np.float64).ravel(); d = "vin/r175/"; pr = lambda x: ndtri(rankdata(x) / (len(x) + 1))
def mdz(r):
    z = pr(r); z = (z - z.mean()) / z.std(); m = np.repeat(z.reshape(-1, 10).mean(1), 10); return m, z - m
GS = dict(f24=0.07, R102=0.02, r95m=0.147, r95d=0.059, W6b=0.034)
# ---- val
yv = G.y; P5 = L("vin/dl/box2_PROBE_P5_va.npy")
CV = dict(f24=L("vin/comp/fm_f24_va.npy"), R102=L(d + "box3_r102_va.npy"), r95m=L(d + "box2_r95m_va.npy"), r95d=L(d + "box2_r95d_va.npy"), W6b=L("vin/comp/wolf_w6b_va.npy"))
DW = L("vin/out/vincent_delayw_va.npy")
# ---- d6
T = np.load("data/train.npz"); R6 = np.load("vin/dl/box5_d6_rows.npy"); y6 = np.load("vin/dl/box5_d6_y.npy").astype(int)
z1 = lambda a: (a - a.mean()) / a.std()
m6, d6r = mdz(L(d + "box5_r95clogit_c6_va.npy"))
C6 = dict(f24=z1(L("vin/dl/magpie_d6_f24.npy")), R102=z1(L("vin/dl/magpie_d6_r102.npy")), r95m=m6, r95d=d6r, W6b=z1(L("vin/dl/wolf_w6b_d6.npy")))
B6 = pr(L("vin/dl/box5_d6_base_va.npy")) + sum(GS[k] * C6[k] for k in GS)
fresh = ~np.isin(T["r_ev"][R6], T["r_ev"][G.Z["va_rowidx"]]); print(f"d6 fresh events {fresh.sum() // 10} of {len(fresh) // 10}")
def fastboot(y, sa, sb, ev_ids, w=None, B=1000, seed=1):
    """event bootstrap of AUC(sa) - AUC(sb) with presorted scores; w = optional row weights"""
    u, inv = np.unique(ev_ids, return_inverse=True); r = np.random.default_rng(seed); w0 = np.ones(len(y)) if w is None else w
    def prep(s):
        o = np.argsort(s, kind="mergesort"); _, iv = np.unique(s[o], return_inverse=True); return o, iv
    pa, pb = prep(sa), prep(sb)
    def wauc(p, ww):
        o, iv = p; wo = ww[o]; yo = y[o]; wp = np.bincount(iv, wo * yo); wn = np.bincount(iv, wo * (1 - yo)); cn = np.cumsum(wn) - wn
        return ((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum())
    base = wauc(pa, w0) - wauc(pb, w0); bs = []
    for _ in range(B):
        mult = np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[inv]; ww = w0 * mult; bs.append(wauc(pa, ww) - wauc(pb, ww))
    bs = np.array(bs); return base, (bs > 0).mean()
evv = np.repeat(np.arange(len(yv) // 10), 10); ev6 = np.repeat(np.arange(len(y6) // 10), 10)
print(f"{'arm':12s} {'std val':>22s} {'delay-w val':>22s} {'d6 fresh':>22s}  candidate")
for k in GS:
    for nm, f in (("REMOVE", 0.0), ("HALF", 0.5)):
        dv = (f - 1) * GS[k]
        a, pa_ = fastboot(yv, P5 + dv * CV[k], P5, evv)
        b, pb_ = fastboot(yv, P5 + dv * CV[k], P5, evv, w=DW)
        c, pc_ = fastboot(y6[fresh], (B6 + dv * C6[k])[fresh], B6[fresh], ev6[fresh])
        ok = a >= 0 and b > 0 and c > 0
        print(f"{k + ' ' + nm:12s} {a*1e6:+9.1f}e-6 P {pa_:.2f}   {b*1e6:+9.1f}e-6 P {pb_:.2f}   {c*1e6:+9.1f}e-6 P {pc_:.2f}  {'YES' if ok else '-'}", flush=True)
