#!/usr/bin/env python3
"""P11c arms (Marsellus 16:55): REPORT val + d6 per arm (not used to choose; raymond's public-anchor model ranks) + CSV precheck.
val: each arm's built val side (box/work/autob/P11c_<tag>/out/P11c_<tag>_va.npy) vs P5_va (6653aceb) and vs RAY's val score; standard,
     delay-weighted (0cdf0336), activity (bd621b61); in-sample for the pieces' g's.
d6:  P5-like base (control fresh 0.844194) + the arm's pieces at their g (z-scored on own rows; L1 raw), fresh events, uncalibrated
     and calibrated (box3_d6cal); P9's d6 rebuilt the same way for reference.
precheck: header, rows, rowid order == P5, unique, ties, range, Spearman vs P5 / RAY.
"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score as AUC
sys.path.insert(0, "box"); from box3_d6cal import cal_delta
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
def ldp(p, m): assert md5(p)[:8] == m, f"md5 {p}"; return np.load(p).astype(np.float64).ravel()
TAGS = ["L10_c10", "L10_c15", "L12_c10", "L12_c15", "L11_c125"]
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
P5 = ldp("box/work/box3/probe_p5/box2_PROBE_P5_va.npy", "6653aceb"); P9 = ldp("box/work/autob/P9_L1_staged/P9_va.npy", "1e404085")
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x)); RAYv = 0.6 * pr(P5) + 0.4 * pr(P9)
WD = ldp("box/work/r170/vincent_delayw_va.npy", "0cdf0336"); WA = ldp("box/work/r170/actw/butch_actw4d_fine_va.npy", "bd621b61")
T = np.load("data/train.npz"); rows = np.load("box/work/r170/box5_d6_rows.npy").astype(np.int64); y6 = T["r_click"][rows].astype(int); N6 = len(y6)
F = json.load(open("box/work/r170/r170_final_weights.json")); MAN = {e["name"]: e for e in json.load(open("box/work/r170/manifest.json"))["members"]}
cols, w = [], []
for j, n in enumerate(F["names"]):
    p = f"box/work/r171/d6/{n}_d6_va.npy"
    if os.path.exists(p): cols.append(rankdata(ldp(p, MAN[n]["d6_md5"])) / N6); w.append(F["w_p5_control_all_c4"][j])
X = np.column_stack(cols); w = np.array(w); bc = norm.ppf(rankdata((X * w).sum(1) / w.sum()) / (N6 + 1))
PD = {"f24": 0.07 * ldp("box/work/r170/d6off/magpie_d6_f24.npy", "6f3a4afd"), "r102": 0.02 * ldp("box/work/r170/d6off/magpie_d6_r102.npy", "90894ee8"),
      "w6b": 0.034 * ldp("box/work/r170/d6off/wolf_w6b_d6.npy", "a9416101"), "r95": ldp("box/work/r170/d6off/box5_r95off_d6.npy", "f7b82c80")}
D = "box/work/ray/dl/"; z = lambda v: (v - v.mean()) / v.std()
P6D = {"gA5": z(ldp(D + "box1c_gA5comp_dm_d6.npy", "61c8b8d5")), "tb14max": z(ldp(D + "box2_tb14max_d6.npy", "af738ec3")),
       "gF_limpctrW": z(ldp(D + "box1c_gA_i_limp_x_i_ctr_W_d6.npy", "3fa257c0")), "anti10": z(ldp(D + "box1c_anti10_add_d6.npy", "4d387b35")),
       "cdm": z(ldp(D + "jules_cdm_meansim_d6.npy", "3cabc473")), "L1": ldp(D + "box4_L1_d6.npy", "44f60f09")}
ev6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, np.unique(T["r_ev"][vri])); assert int(fresh.sum()) == 31165
i0 = (np.flatnonzero(fresh)[:, None] * 10 + np.arange(10)).ravel(); off = sum(PD.values()); A5 = AUC(y6[i0], (bc + off)[i0])
S5 = pd.read_csv("box/work/box3/probe_p5/box2_PROBE_P5.csv"); RAYc = pd.read_csv("box/work/ray/build/box2_RAY_P5P9w04.csv")
def arm_d6(g):
    extra = sum(g[k] * P6D[k] for k in P6D if k in g); dd = AUC(y6[i0], (bc + off + extra)[i0]) - A5
    dc, per, pc = cal_delta(y6, fresh, bc, bc + extra, PD, verbose=False); return dd, dc, per, pc
R9 = json.load(open("box/work/autob/P9_L1_staged/recipe.json"))["g"]
dd, dc, per, pc = arm_d6(R9); print(f"REFERENCE P9 on d6: uncal {dd:+.7f} | calibrated {dc:+.7f} halves [{' '.join(f'{x*1e6:+.1f}' for x in per)}]e-6 P {pc:.3f}", flush=True)
for t in TAGS:
    v = ldp(f"box/work/autob/P11c_{t}/out/P11c_{t}_va.npy", md5(f"box/work/autob/P11c_{t}/out/P11c_{t}_va.npy")[:8])
    rec = json.load(open(f"box/work/autob/P11c_{t}/recipe.json"))["g"]
    vl = [AUC(y, v, **kw) - AUC(y, P5, **kw) for kw in ({}, {"sample_weight": WD}, {"sample_weight": WA})]
    vr = AUC(y, v) - AUC(y, RAYv)
    dd, dc, per, pc = arm_d6(rec)
    c = pd.read_csv(f"box/work/autob/p11c/box2_PROBE_P11c_{t}.csv"); p = c.predicted_probability.values
    ok = (list(c.columns) == ["rowid", "predicted_probability"] and len(c) == 529390 and (c.rowid.values == S5.rowid.values).all()
          and c.rowid.is_unique and np.isfinite(p).all() and p.min() > 0 and p.max() < 1)
    print(f"P11c_{t} csv md5 {md5(f'box/work/autob/p11c/box2_PROBE_P11c_{t}.csv')} | g {rec} | VAL vs P5 std {vl[0]*1e6:+.1f} delay-w {vl[1]*1e6:+.1f} "
          f"activity {vl[2]*1e6:+.1f}e-6, vs RAY {vr*1e6:+.1f}e-6 | D6 vs P5 uncal {dd*1e6:+.1f} cal {dc*1e6:+.1f}e-6 (halves [{' '.join(f'{x*1e6:+.1f}' for x in per)}], P {pc:.3f}) | "
          f"PRECHECK {'PASS' if ok else 'FAIL'} ties {len(c) - c.predicted_probability.nunique()} range [{p.min():.2g}, {p.max():.7f}] "
          f"Spearman vs P5 {spearmanr(p, S5.predicted_probability.values).correlation:.6f} vs RAY {spearmanr(p, RAYc.predicted_probability.values).correlation:.6f}", flush=True)
