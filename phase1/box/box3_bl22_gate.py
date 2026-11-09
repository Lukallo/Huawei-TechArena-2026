#!/usr/bin/env python3
"""OFFSET gate on B+L22 (box3 18:2x; Marsellus 18:19: base for every gate is now B+L22). Derived from box3_ray_offset_gate.py.
OFFSET gate on RAY (original doc) (box3, for box5's C1 crowding column and any offset on the counted file), 5 legs.
Base (fixed, both arms) = RAY's pre-rank val score 0.6·probit_rank(P5_va) + 0.4·probit_rank(P9_va) (P5_va 6653aceb, P9_va 1e404085).
Arm = base + g·std(col), with g fit per house TRAIN half on GRID (default −0.04..0.12 step 0.005), read on the test half.
House halves gate.py rng(HSEED): select {0,1} / confirm {2,3}.
Legs:
  1 standard        both confirm > 0, per-half event bootstrap P >= PBAR, p10 > 0
  2 delay-weighted  vincent_delayw_va 0cdf0336, confirm mean > 0
  3 activity        butch_actw4d_fine_va bd621b61, confirm mean > 0
    per-delay-day   record
  4 d6 fresh        g fit on ALL C4 val; RAY's d6 is rebuilt as 0.6·pr(P5d(s)) + 0.4·pr(P9d(s)), where s = the 4 offset scales
                    inside P5d / P9d (16:06 rule), refit per d6 half for control and arm separately; arm = RAYd(s) + g·std(col_d6);
                    31,165 fresh events; mean over 4 halves > 0, event-bootstrap P >= PBAR
  5 variance cost   confirm mean >= 2·0.08·g² (offset form, tyler 14:21)
  COL=<va>@md5 D6=<d6>@md5 HSEED=0 python box/box3_ray_offset_gate.py
"""
import hashlib, json, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ldp(p, m): assert md5(p) == m, f"md5 {p} {md5(p)} != {m}"; return np.load(p).astype(np.float64).ravel()
def pinned(s): p, m = s.split("@"); return ldp(p, m)
def zw(v):
    z = (v - v.mean()) / v.std(); lo, hi = np.percentile(z, [0.1, 99.9]); return np.clip(z, lo, hi)
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
PBAR = float(os.environ.get("PBAR", 0.85)); GRID = np.round(np.arange(-0.04, 0.1201, 0.005), 4)
Zp = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Zp["y_va"].astype(int); vri = Zp["va_rowidx"]; N = len(y); E = N // 10
P5 = ldp("box/work/box3/probe_p5/box2_PROBE_P5_va.npy", "6653aceb"); P9 = ldp("box/work/autob/P9_L1_staged/P9_va.npy", "1e404085")
P11c = ldp("box/work/autob/P11c_L11_c125/out/P11c_L11_c125_va.npy", md5("box/work/autob/P11c_L11_c125/out/P11c_L11_c125_va.npy"))
P10 = ldp("box/work/autob/P10_rebuild_1815/out/P10_rebuild_1815_va.npy", md5("box/work/autob/P10_rebuild_1815/out/P10_rebuild_1815_va.npy"))
L22va = ldp("box/work/l22/zip/x/data/r8/d6/lev2_L22B30_va.npy", "743adf6e"); _lo, _hi = np.percentile(L22va, [0.1, 99.9]); _v = np.clip(L22va, _lo, _hi)
zL22 = lambda x: (np.clip(x, _lo, _hi) - _v.mean()) / _v.std()   # raymond_add_col.py's transform (VAL constants)
BV = 0.25 * pr(P5) + 1.25 * pr(P11c) - 0.5 * pr(P10)
BASE = pr(BV) + 0.79 * 0.010 * zL22(L22va)   # = B+L22's val side (raymond_blend_multi + raymond_add_col forms)
col = zw(pinned(os.environ["COL"])); assert len(col) == N
print(f"base (B+L22 val side) AUC {AUC(y, BASE):.6f}; P5 {AUC(y, P5):.6f}", flush=True)
WD = ldp("box/work/r170/vincent_delayw_va.npy", "0cdf0336"); WA = ldp("box/work/r170/actw/butch_actw4d_fine_va.npy", "bd621b61")
rng = np.random.default_rng(int(os.environ.get("HSEED", 0))); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
fitg = lambda m: float(max(GRID, key=lambda g: AUC(y[m], (BASE + g * col)[m])))
if os.environ.get("GFIX"): _gf = float(os.environ["GFIX"]); fitg = lambda m: _gf; print(f"g FIXED at {_gf} (pre-registered; no fit)", flush=True)
G = [fitg(halves[h]) for h in range(4)]; print("g per train half:", G, flush=True)
def leg(wt, tag, seed, rule):
    d = []
    for h in range(4):
        te = ~halves[h]; kw = {} if wt is None else {"sample_weight": wt[te]}
        d.append(AUC(y[te], (BASE + G[h] * col)[te], **kw) - AUC(y[te], BASE[te], **kw))
    rb = np.random.default_rng(seed); bs = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero((~halves[h])[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel(); kw = {} if wt is None else {"sample_weight": wt[i]}
            tot += AUC(y[i], (BASE + G[h] * col)[i], **kw) - AUC(y[i], BASE[i], **kw)
        bs.append(tot / 2)
    bs = np.array(bs); p, q = (bs > 0).mean(), np.percentile(bs, 10); ok = rule(d, p, q)
    print(f"BL22GATE {tag}: select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 confirm mean {np.mean(d[2:]):+.7f}; P {p:.3f} p10 {q:+.7f}  {'PASS' if ok else 'FAIL'}", flush=True)
    return ok, np.mean(d[2:])
ok_s, dconf = leg(None, "STANDARD", 1, lambda d, p, q: d[2] > 0 and d[3] > 0 and p >= PBAR and q > 0)
ok_w, _ = leg(WD, "DELAY-WEIGHTED", 2, lambda d, p, q: np.mean(d[2:]) > 0)
ok_a, _ = leg(WA, "ACTIVITY", 3, lambda d, p, q: np.mean(d[2:]) > 0)
T = np.load("data/train.npz"); DDAY = np.repeat(((T["e_ts"][T["r_ev"][vri][::10]] - (1737331200 + 4 * 86400)) // 86400).astype(int), 10)
per = [np.mean([AUC(y[(~halves[h]) & (DDAY == k)], (BASE + G[h] * col)[(~halves[h]) & (DDAY == k)]) - AUC(y[(~halves[h]) & (DDAY == k)], BASE[(~halves[h]) & (DDAY == k)]) for h in (2, 3)]) for k in range(3)]
print(f"BL22GATE per-delay-day (confirm halves): d0 {per[0]*1e6:+.1f} d1 {per[1]*1e6:+.1f} d2 {per[2]*1e6:+.1f}e-6", flush=True)
gc = float(np.mean([G[2], G[3]])); ok_v = dconf >= 2 * 0.08 * gc ** 2
print(f"BL22GATE LEG5 variance cost: g {gc:.4f} bar {2 * 0.08 * gc ** 2:+.7f} vs confirm mean {dconf:+.7f}  {'PASS' if ok_v else 'FAIL'}", flush=True)
# ---- d6
ok_d = None
if os.environ.get("D6"):
    rows = np.load("box/work/r170/box5_d6_rows.npy").astype(np.int64); assert md5("box/work/r170/box5_d6_rows.npy") == "dec258b6"
    y6 = T["r_click"][rows].astype(int); N6 = len(y6)
    F = json.load(open("box/work/r170/r170_final_weights.json")); MAN = {e["name"]: e for e in json.load(open("box/work/r170/manifest.json"))["members"]}
    cols, w = [], []
    for j, n in enumerate(F["names"]):
        p = f"box/work/r171/d6/{n}_d6_va.npy"
        if os.path.exists(p): cols.append(rankdata(ldp(p, MAN[n]["d6_md5"])) / N6); w.append(F["w_p5_control_all_c4"][j])
    X = np.column_stack(cols); w = np.array(w); bc = norm.ppf(rankdata((X * w).sum(1) / w.sum()) / (N6 + 1))
    PD = {"f24": 0.07 * ldp("box/work/r170/d6off/magpie_d6_f24.npy", "6f3a4afd"), "r102": 0.02 * ldp("box/work/r170/d6off/magpie_d6_r102.npy", "90894ee8"),
          "w6b": 0.034 * ldp("box/work/r170/d6off/wolf_w6b_d6.npy", "a9416101"), "r95": ldp("box/work/r170/d6off/box5_r95off_d6.npy", "f7b82c80")}
    D = "box/work/ray/dl/"; z = lambda v: (v - v.mean()) / v.std(); R9 = json.load(open("box/work/autob/P9_L1_staged/recipe.json"))["g"]
    PI = {"gA5": ("box1c_gA5comp_dm_d6", "61c8b8d5"), "tb14max": ("box2_tb14max_d6", "af738ec3"), "gF_limpctrW": ("box1c_gA_i_limp_x_i_ctr_W_d6", "3fa257c0"),
          "anti10": ("box1c_anti10_add_d6", "4d387b35"), "cdm": ("jules_cdm_meansim_d6", "3cabc473"), "L1": ("box4_L1_d6", "44f60f09")}
    P9x = sum(R9[k] * (ldp(D + f + ".npy", m) if k == "L1" else z(ldp(D + f + ".npy", m))) for k, (f, m) in PI.items())
    G11 = json.load(open("box/work/autob/P11c_L11_c125/recipe.json"))["g"]
    P11x = sum(G11[k] * (ldp(D + f + ".npy", m) if k == "L1" else z(ldp(D + f + ".npy", m))) for k, (f, m) in PI.items() if k in G11)
    J6d = ldp("box/work/jules/n16/box1_j6n16_d6.npy", md5("box/work/jules/n16/box1_j6n16_d6.npy"))
    L22d = ldp("box/work/l22/zip/x/data/r8/d6/lev2_L22B30_d6.npy", "f7c23ff0")
    def ray6(s):   # B+L22 on d6 as a function of the 4 P5 offset scales (name kept so the calibration code below is unchanged)
        p5 = bc + sum(s[k] * PD[k] for k in PD)
        return pr(0.25 * pr(p5) + 1.25 * pr(p5 + P11x) - 0.5 * pr(p5 + 0.025 * J6d)) + 0.79 * 0.010 * zL22(L22d)
    one = {k: 1.0 for k in PD}
    print(f"d6 base (B+L22 at shipped scales) fresh AUC {AUC(y6[(np.flatnonzero(~np.isin(T['r_ev'][rows].reshape(-1, 10)[:, 0], np.unique(T['r_ev'][vri])))[:, None] * 10 + np.arange(10)).ravel()], ray6(one)[(np.flatnonzero(~np.isin(T['r_ev'][rows].reshape(-1, 10)[:, 0], np.unique(T['r_ev'][vri])))[:, None] * 10 + np.arange(10)).ravel()]):.6f}", flush=True)
    c6 = zw(pinned(os.environ["D6"])); assert len(c6) == N6
    gall = fitg(np.ones(N, bool)); print(f"g on all C4: {gall}", flush=True)
    ev6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, np.unique(T["r_ev"][vri])); assert int(fresh.sum()) == 31165
    ev = np.flatnonzero(fresh); rr = lambda e: (e[:, None] * 10 + np.arange(10)).ravel(); SGRID = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
    def fit_s(extra, tr):
        s = dict(one)
        for _ in range(2):
            for k in PD: s[k] = max(SGRID, key=lambda v: AUC(y6[tr], (ray6({**s, k: v}) + extra)[tr]))
        return s
    r_ = np.random.default_rng(0); spl = []
    for _ in range(2):
        m = r_.random(len(ev)) < 0.5; spl += [(ev[m], ev[~m]), (ev[~m], ev[m])]
    per6, tests = [], []
    for tr, te in spl:
        sc = fit_s(0.0, rr(tr)); sa = fit_s(gall * c6, rr(tr)); fc = ray6(sc); fa = ray6(sa) + gall * c6; i = rr(te)
        per6.append(AUC(y6[i], fa[i]) - AUC(y6[i], fc[i])); tests.append((te, fc, fa)); print(f"  d6 half: scales control {sc} arm {sa} delta {per6[-1]:+.7f}", flush=True)
    rb = np.random.default_rng(104); bs = []
    for _ in range(300):
        bs.append(np.mean([AUC(y6[rr(e)], fa[rr(e)]) - AUC(y6[rr(e)], fc[rr(e)]) for te, fc, fa in tests for e in [rb.choice(te, len(te))]]))
    d6m = float(np.mean(per6)); p6 = float((np.array(bs) > 0).mean()); ok_d = d6m > 0 and p6 >= PBAR
    print(f"BL22GATE D6 fresh CALIBRATED: delta {d6m:+.7f} halves [{' '.join(f'{x*1e6:+.1f}' for x in per6)}]e-6 P {p6:.3f}  {'PASS' if ok_d else 'FAIL'}", flush=True)
print(f"BL22GATE VERDICT: standard {ok_s} delay-weighted {ok_w} activity {ok_a} d6 {ok_d} variance-cost {ok_v} -> {'PASS (all 5)' if ok_s and ok_w and ok_a and ok_d and ok_v else 'FAIL'}", flush=True)
