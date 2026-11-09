#!/usr/bin/env python3
"""R152 (box5): DAY-6 cross-check of the bundle's offset components. Base = box5's K24 + G6 family on the VAL_DAY=6 split
(box/work/k24_b18d6/fam_box5_d6g6_pva_bag.npy, rows fam_box5_d6g6_Rva = first events after C6, 351,380 rows in 10-row events; AUC 0.83544).
There is no P5 blend on day 6, so this is a SIGN check on a strong single-family base (does each component still help on another day).
Components rebuilt at C6 = T0 + 6 d for those rows (data < C6 only):
  R102     magpie's tools/loop/mg_r102_bb.py MODE=rows CUT=C6 (user beta-binomial has-click, event-level)            -> MEAN arm
  poptaste (log1p item clicks < C6 - mean) x taste, within part (box4 s2pt / vincent pt3s2 construction, K24 sphere taste) -> DEMEAN
  act      taste x log1p(user train events < C6), within part (box5_ixn_act)                                         -> DEMEAN
  tmax     slate max of taste over the event's 10 candidates (event-level; K24 proxy of box2's t_b14_max)          -> MEAN
taste = <u_Rocchio, v_j>, u = unit sum of K24 production sphere vectors at C6 (box/work/k24/sphfit_c<C6>_k24_lw.npy) over the user's
distinct clicks < C6. Gate: REF = probit(rank(base)); arm REF + g x (component standardised; event-level ones constant per event), g on
house train halves (rng 0, select {0,1} / confirm {2,3}), grid 0..GMAX; 1000-event bootstrap at the confirm halves' median g.
  python box/box5_r152_day6.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

T0, DAY, NI = 1737331200, 86400, 50000; C6 = T0 + 6 * DAY
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
D = "box/work/k24_b18d6/"; R = np.load(D + "fam_box5_d6g6_Rva.npy").astype(np.int64); base = np.load(D + "fam_box5_d6g6_pva_bag.npy").astype(np.float64)
r_ts = T["e_ts"][T["r_ev"]]; assert (r_ts[R] >= C6).all(); y = T["r_click"][R].astype(int); N = len(R); NE = N // 10
evs = T["r_ev"][R]; assert (evs.reshape(-1, 10) == evs.reshape(-1, 10)[:, :1]).all()
users, items = T["r_user"][R].astype(np.int64), T["r_item"][R].astype(np.int64)
print(f"day-6 base: {N:,} rows, {NE:,} events, AUC {AUC(y, base):.5f}", flush=True)
# R102 at C6
with tempfile.TemporaryDirectory() as td:
    np.save(f"{td}/r.npy", R)
    subprocess.run([sys.executable, "tools/loop/mg_r102_bb.py"], env={**os.environ, "MODE": "rows", "ROWS": f"{td}/r.npy", "CUT": str(C6),
                   "REF_MU": "0.340814", "REF_SD": "0.238863", "OUT": f"{td}/c.npy"}, check=True, capture_output=True)
    r102 = np.load(f"{td}/c.npy").astype(np.float64)
# taste at C6
V = np.load(f"box/work/k24/sphfit_c{C6}_k24_lw.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
pre = r_ts < C6; clk = T["r_click"].astype(bool) & pre
cu = [T["r_user"][clk].astype(np.int64)]; ci = [T["r_item"][clk].astype(np.int64)]
for S in (T, E):
    hu = np.repeat(S["e_user"].astype(np.int64), np.diff(S["h_off"])); mk = S["h_ts"] < C6; cu.append(hu[mk]); ci.append(S["h_item"][mk].astype(np.int64))
key = np.unique(np.concatenate(cu) * NI + np.concatenate(ci)); NU = int(max(key.max() // NI, users.max())) + 1
U = np.zeros((NU, 8)); np.add.at(U, key // NI, V[key % NI]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
taste = (U[users] * V[items]).sum(1)
pop = np.log1p(np.bincount(T["r_item"][clk].astype(np.int64), minlength=NI).astype(np.float64))[items]
pe = np.flatnonzero(T["e_ts"] < C6); nev = np.log1p(np.bincount(T["e_user"][pe].astype(np.int64), minlength=NU).astype(np.float64))[users]
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
within = lambda x: (lambda d: d / d.std())(x - em(x))
std = lambda v: (v - v.mean()) / v.std()
comps = {"R102 [event]": std(r102), "poptaste [within]": within((pop - pop.mean()) * taste), "act [within]": within((nev - nev.mean()) * taste),
         "tmax [event]": std(np.repeat(taste.reshape(-1, 10).max(1), 10))}
REF = norm.ppf(rankdata(base) / (N + 1)); sd = REF.std()
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(NE) < 0.5, 10); splits += [h, ~h]
rb = np.random.default_rng(1); BS = [rb.choice(NE, NE) for _ in range(1000)]
GRID = np.round(np.arange(0, float(os.environ.get("GMAX", 0.2)) + 1e-9, float(os.environ.get("GSTEP", 0.005))), 4)
for name, z in comps.items():
    fn = lambda g: REF + np.clip(g * z, -3 * sd, 3 * sd); dl, gs = [], []
    for tr in splits:
        te = ~tr; g = max(GRID, key=lambda g: AUC(y[tr], fn(g)[tr])); gs.append(float(g)); dl.append(AUC(y[te], fn(g)[te]) - AUC(y[te], REF[te]))
    dl = np.array(dl); gc = float(np.median(gs[2:])); s = fn(gc)
    bs = np.array([(lambda i: AUC(y[i], s[i]) - AUC(y[i], REF[i]))((e[:, None] * 10 + np.arange(10)).ravel()) for e in BS])
    p = (bs > 0).mean(); ok = dl[2] > 0 and dl[3] > 0 and p >= 0.85
    print(f"day6 {name:18s}: select {dl[:2].mean():+.6f} [{dl[0]:+.6f} {dl[1]:+.6f}] | confirm [{dl[2]:+.6f} {dl[3]:+.6f}] | 4-half {dl.mean():+.6f}; "
          f"g {gs}; boot P {p:.2f} p10 {np.percentile(bs, 10):+.6f}{'  HOLDS ON DAY 6' if ok else ''}", flush=True)
