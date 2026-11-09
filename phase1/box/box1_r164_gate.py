#!/usr/bin/env python3
"""box1 R164 gate (pre-registered 07:2x): each variant V, residualised on L1 within its period (OLS + intercept, raw lift units), ADD on
  val base = P7_va + 0.4 L1_va (P9 pre-rank)   |   d6 base = pr(box5_d6_base) + 0.2 z(magpie_d6_f24) + P7 fixed adds (box1c d6) + 0.4 L1_d6
g per house train half on [-0.4, 0.4] step 0.02. PASS = val 4/4 > 0 AND val conf-boot P >= 0.85 AND d6 mean > 0, >= 3/4, same g sign,
d6 conf-boot P >= 0.85."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
L = lambda p: np.load(p).astype(float).ravel(); zs = lambda x: (x - x.mean()) / x.std(); pr = lambda v: ndtri(rankdata(v) / (len(v) + 1))
D = "box/work/r164"; W = "box/work/combo13"; G_ = "box/work/gAclean"
yv = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); yd = L(f"{W}/box5_d6_y.npy").astype(int)
BV = L("box/work/r163/dl/box2_PROBE_P7_va.npy") + 0.4 * L(f"{D}/box4_L1_va.npy")
BD = (pr(L(f"{W}/box5_d6_base_va.npy")) + 0.2 * zs(L("box/work/bu08/magpie_d6_f24.npy")) + 0.0375 * zs(L(f"{G_}/box1c_gA5comp_dm_d6.npy"))
      + 0.01875 * L(f"{G_}/box1c_anti10_add_d6.npy") + 0.01625 * L(f"{G_}/box1c_gA_i_limp_x_i_ctr_W_d6.npy") + 0.4 * L(f"{D}/box4_L1_d6.npy"))
GR = np.round(np.arange(-0.4, 0.4001, 0.02), 3)
def halves(n):
    r = np.random.default_rng(0); E = n // 10; return [np.repeat(r.random(E) < 0.5, 10) for _ in range(2)]
def boot_P(y, st, b):
    E = len(y) // 10; r = np.random.default_rng(1)
    def wauc(sc, w):
        o = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o], return_inverse=True)
        wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
        return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
    ds = np.array([(lambda w: wauc(st, w) - wauc(b, w))(np.repeat(np.bincount(r.integers(0, E, E), minlength=E).astype(float), 10)) for _ in range(300)])
    return (ds > 0).mean()
def gate(y, b, c):
    H = halves(len(y)); out = []; st = b.copy()
    for rp in range(2):
        for s in (0, 1):
            tr = H[rp] if s == 0 else ~H[rp]; g = max(GR, key=lambda gg: A(y[tr], b[tr] + gg * c[tr])); out.append((float(g), A(y[~tr], b[~tr] + g * c[~tr]) - A(y[~tr], b[~tr])))
            if rp == 1: st[~tr] = (b + g * c)[~tr]
    return out, boot_P(y, st, b)
def resid(v, l1):
    X = np.column_stack([l1, np.ones(len(v))]); return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
l1v, l1d = L(f"{D}/box4_L1_va.npy"), L(f"{D}/box4_L1_d6.npy")   # residualise on box4's official L1 (box4 07:14: NMF groups are env-dependent)
print(f"bases: val AUC {A(yv, BV):.5f}, d6 AUC {A(yd, BD):.5f}", flush=True)
for nm in ("V1", "V2", "V3", "V4", "V5"):
    cv, cd = resid(L(f"{D}/r164_{nm}_va.npy"), l1v), resid(L(f"{D}/r164_{nm}_d6.npy"), l1d)
    ov, Pv = gate(yv, BV, cv); od, Pd = gate(yd, BD, cd)
    dv = [q[1] for q in ov]; dd = [q[1] for q in od]; gv = np.median([q[0] for q in ov]); gd = np.median([q[0] for q in od])
    ok = all(x > 0 for x in dv) and Pv >= 0.85 and np.mean(dd) > 0 and sum(x > 0 for x in dd) >= 3 and np.sign(gv) == np.sign(gd) and gv != 0 and Pd >= 0.85
    print(f"{'PASS' if ok else 'fail'} {nm}: resid sd va {cv.std():.4f} d6 {cd.std():.4f} | VAL g {[q[0] for q in ov]} d {np.round(np.array(dv) * 1e6).astype(int).tolist()}e-6 mean {np.mean(dv):+.6f} P {Pv:.3f} | D6 g {[q[0] for q in od]} d {np.round(np.array(dd) * 1e6).astype(int).tolist()}e-6 mean {np.mean(dd):+.6f} P {Pd:.3f}", flush=True)
