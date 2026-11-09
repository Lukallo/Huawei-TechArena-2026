#!/usr/bin/env python3
"""ratkoV95 official joint gate (box3, Marsellus 02:11): the whole candidate bundle on top of P5, honest.
Per house half (box2_offsets' halves: default_rng(0), 2 reps x 2 event halves): Caruana-48 refit of P5's member set on the train half;
P5 form = probit(rank(blend)) + R + 0.105 J + OFF_P5 (0.07 f24 + 0.02 R102 + r95 split + 0.034 W6b).
BUNDLE = P5 with f24 -> bu03 (R146 swap) + sum_k g_k * c_k over the extra components c_k (each std over val rows);
the swap g and every g_k are fitted JOINTLY on the train half (coordinate ascent over grids, 3 passes), then scored on the test half.
Also a remove-one table (each component dropped, others refitted) so overlaps (GRID A vs R146, pt3s2 vs GRID A's pop x taste) show.
SELECT halves {0,1} / CONFIRM {2,3}; confirm-half 1000-event bootstrap of (bundle - P5) with each confirm half's own fitted g.
  python box/box3_bundle.py
"""
import importlib.util
import json
import multiprocessing as mp
import sys

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "box/work/box3/repro/c14a/z/a2parts"; R = np.load(f"{A2}/a1terms_va.npy").astype(np.float64); J = np.load(f"{A2}/j14cen_va.npy").astype(np.float64)
ld = lambda p: np.load(p).astype(np.float64).ravel()
std = lambda v: (v - v.mean()) / v.std()
f24 = ld("box/work/box3/c13in/fm_f24_va.npy"); import os as _o
bu3 = ld(_o.environ.get("SWAPFILE", "box/work/r146/magpie_f24bu03_va.npy"))
OTHER = 0.02 * ld("box/work/r102/r102_va.npy") + ld("box/work/box3/probe_p4/r95off_va.npy") + 0.034 * ld("box/work/w6b/wolf_w6b_va.npy")
gA = {"taste_r25_x_i_lclk_W": 0.025, "taste_r25_x_u_lev_W": 0.0175, "i_lastclk_x_i_lastclk_E": -0.015, "taste_r25_x_u_hc_E": -0.015, "taste_b14_x_h_len_W": 0.005}
gAcomp = sum(g * ld(f"box/work/gA/box1_gA_{c}_va.npy") for c, g in gA.items())
COMP = {"pt3s2": std(ld("box/work/vin/vincent_pt3s2_va.npy")), "tb14max": std(ld("box/work/gA/box2_gE_tb14max_va.npy")),
        "gA5": std(gAcomp), "ixnact": std(ld("box/work/joint/ixn_act_within_va.npy")), "agevi": std(ld("box/work/vin/vincent_agevi_va.npy")), "slatesim": std(ld("box/work/vin/vincent_slatesim_va.npy")), "gF_agehlenW": std(ld("box/work/gA/box1_gA_i_age_x_h_len_W_va.npy")), "gF_limpctrW": std(ld("box/work/gA/box1_gA_i_limp_x_i_ctr_W_va.npy")), "gF_agehlenE": std(ld("box/work/gA/box1_gA2_T3_i_age_x_h_len_E_va.npy")), "slateatt": std(ld("box/work/vin/vincent_slateatt_va.npy")), "ppsd": std(ld("box/work/r154/ppsd_stair_va.npy")), "anti10": std(ld("box/work/gA/box1_r153anti10_add_va.npy")), "cdm": std(ld("box/work/jules/jules_cdm_va.npy")), "slatesim": std(ld("box/work/vin/vincent_slatesim_va.npy"))}
def _wz(v):                                              # std + winsor at VAL 0.1 / 99.9 pct (= build_ratkoV95 WINSOR)
    z = std(v); lo, hi = np.percentile(z, [0.1, 99.9]); return np.clip(z, lo, hi)
COMP["gA5"] = _wz(ld("box/work/gAc/box1c_gA5comp_dm_va.npy"))       # CLEAN + day-demeaned (box1 03:56) d9b601b4
COMP["anti10"] = _wz(ld("box/work/gAc/box1c_anti10_add_va.npy"))     # CLEAN 4662c531
COMP["gF_limpctrW"] = _wz(ld("box/work/gAc/box1c_gA_i_limp_x_i_ctr_W_va.npy"))   # 0cf5e60f
COMP["tb14max"] = _wz(ld("box/work/gA/box2_gE_tb14max_va.npy"))
COMP["cdm"] = _wz(ld("box/work/jules/jules_cdm_va.npy"))
FIXB = -0.0125 * COMP["cdm"] + 0.01875 * COMP["gA5"]   # + gA5_dm FIXED at half weight (vincent 04:15 ratkoV95-ns), bundle arm only   # cdm FIXED at half val g (Marsellus 03:45): BUNDLE ARM ONLY (bugfix 03:50: was in OTHER = both arms)
GRID = np.round(np.arange(-0.02, 0.0801, 0.005), 4); SWAPG = np.round(np.arange(0.0, 0.1401, 0.01), 3)
y = G.y.astype(int); N = len(y); E = N // 10
G.kept = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); Sv = G.pool("va"); X = np.column_stack([Sv[n][0] for n in Sv]).astype(np.float64)


def wblend(Xm, w):
    acc = np.zeros(len(Xm))
    for j in range(Xm.shape[1]):
        if w[j]: acc = acc + float(w[j]) * Xm[:, j]
    return acc / float(np.sum(w))


def caruana(Xm, yy, steps=48):
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(Xm))
    for t in range(steps):
        j = max(range(Xm.shape[1]), key=lambda j: AUC(yy, (cur * t + Xm[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + Xm[:, j]) / (t + 1)
    return cnt


import os as _o2
rng = np.random.default_rng(int(_o2.environ.get("HSEED", 0))); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]


def fit_half(args):
    h, names = args; tr = halves[h]; te = ~tr
    base = norm.ppf(rankdata(wblend(X, caruana(X[tr], y[tr]))) / (N + 1)) + R + 0.105 * J + OTHER
    p5 = base + 0.07 * f24
    g = {"swap": 0.085, **{k: 0.0 for k in names}}
    score = lambda gg: base + FIXB + gg["swap"] * bu3 + sum(gg[k] * COMP[k] for k in names)
    for _ in range(3):
        for k in g:
            grid = SWAPG if k == "swap" else GRID
            best = max(grid, key=lambda v: AUC(y[tr], score({**g, k: v})[tr])); g[k] = float(best)
    s = score(g)
    return h, names, g, AUC(y[te], s[te]) - AUC(y[te], p5[te]), s, p5


FIN = ["gA5", "tb14max", "gF_agehlenW", "gF_limpctrW", "gF_agehlenE", "slateatt"]
_A = FIN + ["anti10"]; _NS = [c for c in _A if c != "slateatt"]; _D6 = [c for c in _NS if c not in ("gF_agehlenW", "gF_agehlenE")]
_A = FIN + ["anti10"]; _NS = [c for c in _A if c != "slateatt"]; _D6 = [c for c in _NS if c not in ("gF_agehlenW", "gF_agehlenE")]
_A = FIN + ["anti10"]; _D6 = [c for c in _A if c not in ("slateatt", "gF_agehlenW", "gF_agehlenE")]
assert _D6 == ["gA5", "tb14max", "gF_limpctrW", "anti10"], _D6
_D6 = ["tb14max", "gF_limpctrW", "anti10"]   # gA5 is fixed in FIXB
sets = {"NS halfgA5 (fixed gA5 .01875, cdm -.0125)": _D6}
jobs = [(h, tuple(v)) for v in sets.values() for h in range(4)]
with mp.get_context("fork").Pool(min(len(jobs), 32)) as P:
    out = P.map(fit_half, jobs)
res = {}
for h, names, g, d, s, p5 in out:
    res.setdefault(names, {})[h] = (g, d, s, p5)
rb = np.random.default_rng(1)
for lab, v in sets.items():
    r = res[tuple(v)]; d = [r[h][1] for h in range(4)]
    bs = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            te = ~halves[h]; e = np.flatnonzero(te[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            tot += AUC(y[i], r[h][2][i]) - AUC(y[i], r[h][3][i])
        bs.append(tot / 2)
    bs = np.array(bs); p, q10 = (bs > 0).mean(), np.percentile(bs, 10)
    gm = {k: round(float(np.median([r[h][0][k] for h in range(4)])), 4) for k in r[0][0]}
    win = d[2] > 0 and d[3] > 0 and p >= 0.85 and q10 > 0
    print(f"BUNDLE {lab:12s}: select [{d[0] * 1e5:+.1f} {d[1] * 1e5:+.1f}] confirm [{d[2] * 1e5:+.1f} {d[3] * 1e5:+.1f}]e-5 mean {np.mean(d):+.6f}; "
          f"confirm-boot P {p:.3f} p10 {q10:+.6f}; median g {gm}{'  CONFIRMED' if win else ''}", flush=True)
