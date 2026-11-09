#!/usr/bin/env python3
"""M1 'LATER-CUT B+L22' (Marsellus 18:43; pre-registered box3 18:47). 9 scales θ (multipliers on the shipped weights):
P5 offsets {f24, r102, r95, w6b}, P11c pieces {L1, cdm, anti10, limp}, L22. anti-J6 (−0.5·P10, J6 0.025 raw) and Caruana counts fixed.
  B+L22(θ) = pr(0.25·pr(P5(θ)) + 1.25·pr(P11c(θ)) − 0.5·pr(P10(θ))) + 0.79·0.010·θ_L22·z(L22)
  P5(θ) = probit-rank(blend) + Σ θ_k part_k ; P11c(θ) = P5(θ) + Σ θ_j g_j w(z_j) ; P10(θ) = P5(θ) + 0.025·J6
Fit on fresh d6 (31,165 events): 2 reps × 2 event halves (rng 0), θ by coordinate ascent on the train half (grid {0,.5,.75,1,1.25,1.5,2},
2 sweeps), read on the held-out half vs θ = 1. Pass: held-out delta > 0 on 4/4, mean-of-halves bootstrap P >= 0.95; θ_ship = median
of the 4 fits; val (std / delay / activity) with θ_ship each >= −2e-5; leg-5 cost (within-event shuffle of the val change) <= half
the held-out d6 gain.
  python box/box3_m1_latercut.py   -> prints the read and writes box/work/m1/theta_ship.json
"""
import json, os, hashlib
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ldp(p, m=None):
    if m: assert md5(p) == m, f"md5 {p}"
    return np.load(p).astype(np.float64).ravel()
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x)); z = lambda a: (a - a.mean()) / a.std()
GRID = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
NAMES = ["f24", "r102", "r95", "w6b", "L1", "cdm", "anti10", "limp", "L22"]
G11 = json.load(open("box/work/autob/P11c_L11_c125/recipe.json"))["g"]   # P11c centre g's
# ---------------- L22 transform (VAL constants, raymond_add_col) ----------------
L22va = ldp("box/work/l22/zip/x/data/r8/d6/lev2_L22B30_va.npy", "743adf6e"); lo, hi = np.percentile(L22va, [0.1, 99.9]); vcl = np.clip(L22va, lo, hi)
zL = lambda x: (np.clip(x, lo, hi) - vcl.mean()) / vcl.std()
# ---------------- d6 side ----------------
T = np.load("data/train.npz"); rows = np.load("box/work/r170/box5_d6_rows.npy").astype(np.int64); y6 = T["r_click"][rows].astype(int); N6 = len(y6)
F = json.load(open("box/work/r170/r170_final_weights.json")); MAN = {e["name"]: e for e in json.load(open("box/work/r170/manifest.json"))["members"]}
cols, w = [], []
for j, n in enumerate(F["names"]):
    p = f"box/work/r171/d6/{n}_d6_va.npy"
    if os.path.exists(p): cols.append(rankdata(ldp(p, MAN[n]["d6_md5"])) / N6); w.append(F["w_p5_control_all_c4"][j])
X = np.column_stack(cols); w = np.array(w); bc6 = norm.ppf(rankdata((X * w).sum(1) / w.sum()) / (N6 + 1))
D = "box/work/ray/dl/"
P6 = {"f24": 0.07 * ldp("box/work/r170/d6off/magpie_d6_f24.npy", "6f3a4afd"), "r102": 0.02 * ldp("box/work/r170/d6off/magpie_d6_r102.npy", "90894ee8"),
      "r95": ldp("box/work/r170/d6off/box5_r95off_d6.npy", "f7b82c80"), "w6b": 0.034 * ldp("box/work/r170/d6off/wolf_w6b_d6.npy", "a9416101"),
      "L1": G11["L1"] * ldp(D + "box4_L1_d6.npy", "44f60f09"), "cdm": G11["cdm"] * z(ldp(D + "jules_cdm_meansim_d6.npy", "3cabc473")),
      "anti10": G11["anti10"] * z(ldp(D + "box1c_anti10_add_d6.npy", "4d387b35")), "limp": G11["gF_limpctrW"] * z(ldp(D + "box1c_gA_i_limp_x_i_ctr_W_d6.npy", "3fa257c0")),
      "L22": 0.79 * 0.010 * zL(ldp("box/work/l22/zip/x/data/r8/d6/lev2_L22B30_d6.npy", "f7c23ff0"))}
J6d = 0.025 * ldp("box/work/jules/n16/box1_j6n16_d6.npy", "6340fa7f")
def build(bc, P, J6, th):
    p5 = bc + sum(th[k] * P[k] for k in ("f24", "r102", "r95", "w6b"))
    p11 = p5 + sum(th[k] * P[k] for k in ("L1", "cdm", "anti10", "limp"))
    return pr(0.25 * pr(p5) + 1.25 * pr(p11) - 0.5 * pr(p5 + J6)) + th["L22"] * P["L22"]
ONE = {k: 1.0 for k in NAMES}
vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; ev6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, np.unique(T["r_ev"][vri])); assert int(fresh.sum()) == 31165
ev = np.flatnonzero(fresh); rr = lambda e: (e[:, None] * 10 + np.arange(10)).ravel()
B1 = build(bc6, P6, J6d, ONE); assert md5("box/work/walk/box3_BL22_d6_base.npy") == "92290a79"
print(f"d6 B+L22(θ=1) fresh AUC {AUC(y6[rr(ev)], B1[rr(ev)]):.6f} (released base 0.844307); max|d| vs released {np.abs(B1 - np.load('box/work/walk/box3_BL22_d6_base.npy')).max():.2e}", flush=True)
def fit(tr):
    th = dict(ONE); i = rr(tr)
    for _ in range(2):
        for k in NAMES: th[k] = max(GRID, key=lambda v: AUC(y6[i], build(bc6, P6, J6d, {**th, k: v})[i]))
    return th
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    m = rng.random(len(ev)) < 0.5; splits += [(ev[m], ev[~m]), (ev[~m], ev[m])]
fits, per, tests = [], [], []
for h, (tr, te) in enumerate(splits):
    th = fit(tr); fa = build(bc6, P6, J6d, th); i = rr(te); d = AUC(y6[i], fa[i]) - AUC(y6[i], B1[i])
    fits.append(th); per.append(d); tests.append((te, fa)); print(f"M1 split {h}: θ {th}  held-out d6 delta {d:+.7f}", flush=True)
rb = np.random.default_rng(7); bs = []
for _ in range(300):
    bs.append(np.mean([AUC(y6[rr(e)], fa[rr(e)]) - AUC(y6[rr(e)], B1[rr(e)]) for te, fa in tests for e in [rb.choice(te, len(te))]]))
P = float((np.array(bs) > 0).mean()); dmean = float(np.mean(per))
ship = {k: float(np.median([f[k] for f in fits])) for k in NAMES}
print(f"M1 HELD-OUT d6: mean {dmean:+.7f} halves [{' '.join(f'{x*1e6:+.1f}' for x in per)}]e-6, 4/4 positive: {all(x > 0 for x in per)}, P {P:.3f}", flush=True)
print(f"M1 θ_ship (median of 4) = {ship}", flush=True)
# ---------------- val side with θ_ship ----------------
import importlib.util, sys
sys.argv = ["gate.py", "show"]; spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
y = G.y.astype(int); G.kept = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); S = G.pool("va")
Xv = np.column_stack([S[n][0] for n in S]).astype(np.float64); wv = np.array(F["w_p5_control_all_c4"], float); assert list(S) == F["names"]
A2 = "box/work/box3/repro/c14a/z/a2parts"; Rv = ldp(f"{A2}/a1terms_va.npy"); Jv = ldp(f"{A2}/j14cen_va.npy")
bcv = norm.ppf(rankdata((Xv * wv).sum(1) / wv.sum()) / (len(y) + 1)) + Rv + 0.105 * Jv
def zw(v):
    q = (v - v.mean()) / v.std(); a, b = np.percentile(q, [0.1, 99.9]); return np.clip(q, a, b)
PV = {"f24": 0.07 * ldp("box/work/box3/c13in/fm_f24_va.npy"), "r102": 0.02 * ldp("box/work/r102/r102_va.npy"), "r95": ldp("box/work/box3/probe_p4/r95off_va.npy", "0c1ba2a2"),
      "w6b": 0.034 * ldp("box/work/w6b/wolf_w6b_va.npy", "f35f2475"), "L1": G11["L1"] * ldp("box/work/L1/box4_L1_va.npy", "7fe9af0e"),
      "cdm": G11["cdm"] * zw(ldp("box/work/jules/jules_cdm_va.npy", "4527850c")), "anti10": G11["anti10"] * zw(ldp("box/work/gAc/box1c_anti10_add_va.npy", "4662c531")),
      "limp": G11["gF_limpctrW"] * zw(ldp("box/work/gAc/box1c_gA_i_limp_x_i_ctr_W_va.npy", "0cf5e60f")), "L22": 0.79 * 0.010 * zL(L22va)}
J6v = 0.025 * ldp("box/work/jules/n16/box1_j6n16_va.npy", "d0c6a162")
V1 = build(bcv, PV, J6v, ONE); Vs = build(bcv, PV, J6v, ship)
print(f"val B+L22(θ=1) AUC {AUC(y, V1):.6f} (released base 0.819550)", flush=True)
WD = ldp("box/work/r170/vincent_delayw_va.npy", "0cdf0336"); WA = ldp("box/work/r170/actw/butch_actw4d_fine_va.npy", "bd621b61")
vl = {t: AUC(y, Vs, sample_weight=wt) - AUC(y, V1, sample_weight=wt) for t, wt in (("std", None), ("delay", WD), ("activity", WA))}
Ev = len(y) // 10; perm = (np.argsort(np.random.default_rng(3).random((Ev, 10)), 1) + (np.arange(Ev) * 10)[:, None]).ravel()
cost = AUC(y, V1) - AUC(y, V1 + (Vs - V1)[perm])
ok = all(x > 0 for x in per) and P >= 0.95 and min(vl.values()) >= -2e-5 and cost <= 0.5 * dmean
print(f"M1 VAL with θ_ship: std {vl['std']*1e6:+.1f} delay {vl['delay']*1e6:+.1f} activity {vl['activity']*1e6:+.1f}e-6 | leg-5 cost (shuffled change) {cost*1e6:+.1f}e-6 vs half d6 gain {0.5*dmean*1e6:+.1f}e-6", flush=True)
print(f"M1 VERDICT: {'PASS' if ok else 'FAIL'}", flush=True)
os.makedirs("box/work/m1", exist_ok=True); json.dump(dict(theta_ship=ship, fits=fits, heldout=per, P=P, val=vl, cost=cost, verdict=ok), open("box/work/m1/theta_ship.json", "w"), indent=1)
