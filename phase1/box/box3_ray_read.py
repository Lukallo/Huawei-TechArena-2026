#!/usr/bin/env python3
"""Sanity read (Marsellus 15:57 (3)) of raymond's RAY_P5P9w04 = rank-uniform((1-w)·probit_rank(P5) + w·probit_rank(P9)), w 0.4, on
val and on the P5-like d6 base. SANITY ONLY:
  - val: P9's pieces had their g fit on val, so val is in-sample for P9 and biased up.
  - d6:  P9's d6 side is REBUILT here as P5's d6 base + Σ g·z(piece_d6), with each d6 piece z-scored on its own rows (the val build
         winsorised with val constants, so it is approximate; flagged).
Blend form = raymond_blend.py (loop-raymond@57b2dbc): probit_rank(x) = Φ⁻¹((rank − 0.5)/n), mix, rank. Deltas vs P5 (and P9 vs P5 for
reference); fresh d6 events only; 1000-event bootstrap; val also delay-weighted / activity-weighted / per delay day.
  python box/box3_ray_read.py [W=0.4]
"""
import hashlib, json, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ldp(p, m): assert md5(p) == m, f"md5 {p}"; return np.load(p).astype(np.float64).ravel()
W_ = float(os.environ.get("W", 0.4))
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
blend = lambda a, b: rankdata((1 - W_) * pr(a) + W_ * pr(b), method="ordinal") / len(a)
def boot(y, a, b, evrows, w=None, seed=1):
    ev = np.flatnonzero(evrows); rb = np.random.default_rng(seed); bs = []
    for _ in range(1000):
        e = rb.choice(ev, len(ev)); i = (e[:, None] * 10 + np.arange(10)).ravel(); kw = {} if w is None else {"sample_weight": w[i]}
        bs.append(AUC(y[i], a[i], **kw) - AUC(y[i], b[i], **kw))
    return (np.array(bs) > 0).mean()
T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]; y = Z["y_va"].astype(int); E = len(y) // 10
P5 = ldp("box/work/box3/probe_p5/box2_PROBE_P5_va.npy", "6653aceb"); P9 = ldp("box/work/autob/P9_L1_staged/P9_va.npy", "1e404085")
RB = blend(P5, P9)
WD = ldp("box/work/r170/vincent_delayw_va.npy", "0cdf0336"); WA = ldp("box/work/r170/actw/butch_actw4d_fine_va.npy", "bd621b61")
allev = np.ones(E, bool)
if os.environ.get("SKIPVAL") != "1":
  print(f"VAL (in-sample for P9's g; sanity): AUC P5 {AUC(y, P5):.6f}  P9 {AUC(y, P9):.6f}  RAY w{W_} {AUC(y, RB):.6f}", flush=True)
  for tag, wt, sd in (("standard", None, 1), ("delay-weighted", WD, 2), ("activity", WA, 3)):
      kw = {} if wt is None else {"sample_weight": wt}
      d9 = AUC(y, P9, **kw) - AUC(y, P5, **kw); dr = AUC(y, RB, **kw) - AUC(y, P5, **kw)
      print(f"  {tag:15s}: P9 − P5 {d9:+.7f} | RAY − P5 {dr:+.7f} (P {boot(y, RB, P5, allev, wt, sd):.3f}) | RAY/P9 ratio {dr / d9 if d9 else float('nan'):.2f}", flush=True)
  DDAY = np.repeat(((T["e_ts"][T["r_ev"][vri][::10]] - (1737331200 + 4 * 86400)) // 86400).astype(int), 10)
  print("  per delay day RAY − P5: " + "  ".join(f"d{k} {(AUC(y[DDAY == k], RB[DDAY == k]) - AUC(y[DDAY == k], P5[DDAY == k])) * 1e6:+.1f}e-6" for k in range(3)), flush=True)
# ---- d6: P5-like base + P9's pieces rebuilt on d6
rows = np.load("box/work/r170/box5_d6_rows.npy").astype(np.int64); assert md5("box/work/r170/box5_d6_rows.npy") == "dec258b6"
y6 = T["r_click"][rows].astype(int); N6 = len(y6)
F = json.load(open("box/work/r170/r170_final_weights.json")); MAN = {e["name"]: e for e in json.load(open("box/work/r170/manifest.json"))["members"]}
cols, w = [], []
for j, n in enumerate(F["names"]):
    p = f"box/work/r171/d6/{n}_d6_va.npy"
    if os.path.exists(p): cols.append(rankdata(ldp(p, MAN[n]["d6_md5"])) / N6); w.append(F["w_p5_control_all_c4"][j])
X = np.column_stack(cols); w = np.array(w)
off = (0.07 * ldp("box/work/r170/d6off/magpie_d6_f24.npy", "6f3a4afd") + 0.02 * ldp("box/work/r170/d6off/magpie_d6_r102.npy", "90894ee8")
       + 0.034 * ldp("box/work/r170/d6off/wolf_w6b_d6.npy", "a9416101") + ldp("box/work/r170/d6off/box5_r95off_d6.npy", "f7b82c80"))
P5d = norm.ppf(rankdata((X * w).sum(1) / w.sum()) / (N6 + 1)) + off
R9 = json.load(open("box/work/autob/P9_L1_staged/recipe.json"))["g"]
D = "box/work/ray/dl/"
PIECES = {"gA5": ("box1c_gA5comp_dm_d6", "61c8b8d5"), "tb14max": ("box2_tb14max_d6", "af738ec3"), "gF_limpctrW": ("box1c_gA_i_limp_x_i_ctr_W_d6", "3fa257c0"),
          "anti10": ("box1c_anti10_add_d6", "4d387b35"), "cdm": ("jules_cdm_meansim_d6", "3cabc473"), "L1": ("box4_L1_d6", "44f60f09")}
z = lambda v: (v - v.mean()) / v.std()
RAWK = {"L1"}   # build_ratkoV95.py:45: L1 / J6 are raw logit-scale lifts, added with no transform (box3 16:1x fix: v1 of this read z-scored L1 -> P9 d6 −0.0146, wrong)
P9d = P5d + sum(R9[k] * (ldp(D + f + ".npy", m) if k in RAWK else z(ldp(D + f + ".npy", m))) for k, (f, m) in PIECES.items())
print("d6 P9 rebuilt from: " + ", ".join(f"{k} g {R9[k]:+} ({m})" for k, (f, m) in PIECES.items()), flush=True)
RBd = blend(P5d, P9d)
ev6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, np.unique(T["r_ev"][vri])); assert int(fresh.sum()) == 31165
i0 = (np.flatnonzero(fresh)[:, None] * 10 + np.arange(10)).ravel()
print(f"D6 fresh (P5-like base; P9 side approximate): AUC P5 {AUC(y6[i0], P5d[i0]):.6f} (R171 0.844194) | P9 − P5 {AUC(y6[i0], P9d[i0]) - AUC(y6[i0], P5d[i0]):+.7f} "
      f"(P {boot(y6, P9d, P5d, fresh, seed=4):.3f}) | RAY − P5 {AUC(y6[i0], RBd[i0]) - AUC(y6[i0], P5d[i0]):+.7f} (P {boot(y6, RBd, P5d, fresh, seed=5):.3f})", flush=True)
