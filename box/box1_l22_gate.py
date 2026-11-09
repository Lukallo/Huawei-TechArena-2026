#!/usr/bin/env python3
"""box1 rider gate on the SHIPPED B+L22 base (tyler 18:17 protocol, R187 pre-registration 18:2x).
VAL base  = probit_rank(0.6·rank(P5_va) + 0.4·rank(P9_va)) + 0.010·z(L22B30_va)          (P5 6653aceb, P9 1e404085, L22B30 743adf6e)
D6  base  = box3_RAY_d6_base (eb2def67, == 0.6·pr(P5d) + 0.4·pr(P9d)) + 0.010·z_valconst(L22B30_d6)   (f7c23ff0)
Candidate column x: z with VAL constants on both sides. g grid −0.10..+0.10 step 0.002, fit per house TRAIN half (rng(0), 2 reps); deltas on
the test halves: select {0,1} / confirm {2,3}; std, delay-weighted (vincent 0cdf0336), activity-weighted (butch bd621b61); confirm-stitched
1000-event bootstrap P. Leg 5: the SAME g applied to x shuffled across events (event-level permutation, seed 0) -> measured cost on the confirm
halves; pass needs confirm mean >= 2·|cost|. D6: the confirm g's mean applied FIXED on fresh d6 events (not in the C4 pool), all 4 house
halves of the fresh events must be > 0. PASS = conf std / dw / aw > 0, P >= 0.85, leg 5, d6 4/4.
  CANDS="name=va.npy:d6.npy,..." python box/box1_l22_gate.py"""
import hashlib, os
import numpy as np
from scipy.stats import norm, rankdata
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ld(p, m=None):
    if m: assert md5(p) == m, f"md5 {p}"
    return np.load(p).astype(np.float64).ravel()
def wauc(y, s, w=None):
    w = np.ones(len(y)) if w is None else w
    o = np.argsort(s, kind="mergesort"); _, inv = np.unique(s[o], return_inverse=True)
    wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
I = "box/work/r187/in/"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; N = len(y); E = N // 10
P5 = ld("box/work/combo13/box2_PROBE_P5_va.npy", "6653aceb"); P9 = ld(I + "box2_PROBE_P9_va.npy", "1e404085")
Lv = ld(I + "lev2_L22B30_va.npy", "743adf6e"); Ld = ld(I + "lev2_L22B30_d6.npy", "f7c23ff0")
zc = lambda v, ref: (v - ref.mean()) / ref.std()
BV = pr(0.6 * rankdata(P5) + 0.4 * rankdata(P9)) + 0.010 * zc(Lv, Lv)
if os.environ.get("BASE_VA"): BV = ld(os.environ["BASE_VA"])   # override: a shipped base column (e.g. box3_BL22_va_base 0b5309d3)
WD = ld("box/work/delay/vincent_delayw_va.npy", "0cdf0336"); WA = ld("box/work/delay/butch_actw4d_fine_va.npy", "bd621b61")
T = np.load("data/train.npz"); rows = ld("box/work/walk/d6in/box5_d6_rows.npy", "dec258b6").astype(np.int64); y6 = T["r_click"][rows].astype(int)
BD = ld(I + "box3_RAY_d6_base.npy", "eb2def67") + 0.010 * zc(Ld, Lv)
if os.environ.get("BASE_D6"): BD = ld(os.environ["BASE_D6"])   # override (e.g. box3_BL22_d6_base 92290a79)
ev6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, np.unique(T["r_ev"][vri])); fe = np.flatnonzero(fresh)
r6 = np.random.default_rng(0); H6 = []
for _ in range(2):
    h = r6.random(len(fe)) < 0.5; H6 += [fe[h], fe[~h]]
I6 = [(e[:, None] * 10 + np.arange(10)).ravel() for e in H6]
r = np.random.default_rng(0); hv = [np.repeat(r.random(E) < 0.5, 10) for _ in range(2)]; TRN = [hv[0], ~hv[0], hv[1], ~hv[1]]
GS = np.round(np.arange(-0.10, 0.1001, 0.002), 3)
print(f"base val AUC {wauc(y, BV):.6f} | base d6 fresh AUC {wauc(y6[np.concatenate(I6[:2])], BD[np.concatenate(I6[:2])]):.6f}", flush=True)
for item in [c for c in os.environ["CANDS"].split(",") if c]:
    name, files = item.split("="); fv, fd = files.split(":")
    xv_raw, xd_raw = ld(fv), ld(fd); xv, xd = zc(xv_raw, xv_raw), zc(xd_raw, xv_raw)
    perm = np.random.default_rng(0).permutation(E); xs = xv.reshape(E, 10)[perm].ravel()
    gs, d = [], {"std": [], "dw": [], "aw": [], "cost": []}; st = BV.copy()
    for k, tr in enumerate(TRN):
        te = ~tr; g = max(GS, key=lambda gg: wauc(y[tr], BV[tr] + gg * xv[tr])); gs.append(g); sc = BV + g * xv
        for tag, w in (("std", None), ("dw", WD), ("aw", WA)):
            d[tag].append((wauc(y[te], sc[te], None if w is None else w[te]) - wauc(y[te], BV[te], None if w is None else w[te])) * 1e6)
        d["cost"].append((wauc(y[te], (BV + g * xs)[te]) - wauc(y[te], BV[te])) * 1e6)
        if k >= 2: st[te] = sc[te]
    rb = np.random.default_rng(1); bs = []
    for _ in range(1000):
        wb = np.repeat(np.bincount(rb.integers(0, E, E), minlength=E).astype(float), 10); bs.append(wauc(y, st, wb) - wauc(y, BV, wb))
    P = float((np.array(bs) > 0).mean()); conf = {k: np.mean(v[2:]) for k, v in d.items()}
    g6 = float(np.mean(gs[2:])); dd = [(wauc(y6[ix], BD[ix] + g6 * xd[ix]) - wauc(y6[ix], BD[ix])) * 1e6 for ix in I6]
    leg5 = conf["std"] >= 2 * abs(conf["cost"])
    ok = conf["std"] > 0 and conf["dw"] > 0 and conf["aw"] > 0 and P >= 0.85 and leg5 and all(v > 0 for v in dd)
    print(f"{name}: g {gs} | std {np.round(d['std'], 1).tolist()} conf {conf['std']:+.1f} | dw conf {conf['dw']:+.1f} | aw conf {conf['aw']:+.1f} | P {P:.3f} | "
          f"shuffle cost {np.round(d['cost'], 1).tolist()} conf {conf['cost']:+.1f} -> leg5 {'ok' if leg5 else 'FAIL'} | d6 fresh @g {g6:+.3f}: {np.round(dd, 1).tolist()} "
          f"mean {np.mean(dd):+.1f} | corr(L22B30) {np.corrcoef(xv, zc(Lv, Lv))[0, 1]:+.3f} => {'PASS' if ok else 'fail'}", flush=True)
