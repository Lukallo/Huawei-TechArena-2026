#!/usr/bin/env python3
"""R152 composition-matched swap read (magpie 04:19): day-6 events re-weighted to VAL's user-evidence tercile shares, weighted AUC.
Evidence = log1p(user's train events < cut + distinct warm-up (user, item) history keys with h_ts < T0) (magpie's mg_r160_byev definition);
tercile cut points from the VAL rows (pool va_rowidx, cut C4); each day-6 event (cut C6) weighted by val share / day-6 share of its tercile.
Arms (all g refit per house train half on the WEIGHTED AUC, coordinate ascent, grid -0.05..0.4 step 0.01):
  A  = f24 + R102 + W6b                         Bs = jb015bu03 + R102 + W6b                     (the swap)
  An = A + rest (noswap)                        Bc = Bs + rest (the clean candidate)            rest = gA5c, t_b14_max, i_limp, anti10c, cdm
Report Bs - A and Bc - An (= swap inside the full bundle) per half, unweighted and weighted, + stitched OOS weighted bootstrap.
  BASEF=<d6 base> python box/box5_r152_wswap.py
"""
import os

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

T0, DAY = 1737331200, 86400; C4, C6 = T0 + 4 * DAY, T0 + 6 * DAY
D = "box/work/box5_r152/"; M = "../box5_dl/d6/"; C = M + "clean/"
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); P = np.load("adx/pool_rg/pool_r6_rg.npz")
rows = np.load(D + "box5_d6_rows.npy"); y = np.load(D + "box5_d6_y.npy").astype(int); N = len(y); NE = N // 10
base = np.load(os.environ.get("BASEF", D + "box5_d6_blend5_va.npy")).astype(np.float64); REF = norm.ppf(rankdata(base) / (N + 1))
NU = 54456
hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]]
wk = np.unique(hu[ht < T0] * 50000 + hi[ht < T0]); nwarm = np.bincount(wk // 50000, minlength=NU)


def evid(cut, users):
    pe = T["e_ts"] < cut; nev = np.bincount(T["e_user"][pe].astype(np.int64), minlength=NU); return np.log1p(nev + nwarm)[users]


uva = T["r_user"][P["va_rowidx"]][::10].astype(np.int64); ud6 = T["r_user"][rows][::10].astype(np.int64)
ev_va, ev_d6 = evid(C4, uva), evid(C6, ud6); q = np.quantile(ev_va, [1 / 3, 2 / 3])
t_va, t_d6 = np.digitize(ev_va, q), np.digitize(ev_d6, q)
s_va = np.bincount(t_va, minlength=3) / len(t_va); s_d6 = np.bincount(t_d6, minlength=3) / len(t_d6); wt = s_va / s_d6
w = np.repeat(wt[t_d6], 10)
print(f"tercile shares val {np.round(s_va, 3)} d6 {np.round(s_d6, 3)} -> weights {np.round(wt, 3)}", flush=True)
zc = lambda f: (lambda c: (c - c.mean()) / c.std())(np.load(f).astype(np.float64).ravel())
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
f24, r102, w6b, jb = zc(M + "magpie_d6_f24.npy"), zc(M + "magpie_d6_r102.npy"), zc(M + "wolf_w6b_d6.npy"), zc(M + "magpie_d6_jb015bu03.npy")
within = lambda f: (lambda c: (c - c.mean()) / c.std())(np.load(f).astype(np.float64).ravel() - em(np.load(f).astype(np.float64).ravel()))
rest = [zc(C + "box1c_gA5comp_d6.npy"), zc(M + "box2_tb14max_d6.npy"), within(C + "box1c_gA_i_limp_x_i_ctr_W_d6.npy"), zc(C + "box1c_anti10_add_d6.npy"),
        within(M + "jules_cdm_meansim_d6.npy")]
G = np.round(np.arange(-0.05, 0.4001, 0.01), 3); GR = np.round(np.arange(-0.05, 0.1001, 0.005), 4)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(NE) < 0.5, 10); splits += [h, ~h]


def fit(cols, grids, tr, ww):
    g = np.zeros(len(cols))
    for _ in range(2):
        for j in range(len(cols)):
            rs = REF + sum(g[i] * cols[i] for i in range(len(cols)) if i != j)
            g[j] = max(grids[j], key=lambda v: roc_auc_score(y[tr], rs[tr] + v * cols[j][tr], sample_weight=ww[tr]))
    return REF + sum(g[i] * cols[i] for i in range(len(cols))), g


arms = {"A": [f24, r102, w6b], "Bs": [jb, r102, w6b], "An": [f24, r102, w6b] + rest, "Bc": [jb, r102, w6b] + rest}
for wname, ww in (("unweighted", np.ones(N)), ("val-tercile-weighted", w)):
    sc = {k: [] for k in arms}; st = {k: REF.copy() for k in arms}
    for h, tr in enumerate(splits):
        te = ~tr
        for k, cols in arms.items():
            s, _ = fit(cols, [G] * 3 + [GR] * (len(cols) - 3), tr, ww); sc[k].append(roc_auc_score(y[te], s[te], sample_weight=ww[te]))
            if h >= 2:
                st[k][te] = s[te]
    for b_, a_ in (("Bs", "A"), ("Bc", "An")):
        d = np.array(sc[b_]) - np.array(sc[a_]); rb = np.random.default_rng(1); bs = []
        for _ in range(500):
            e = rb.choice(NE, NE); i = (e[:, None] * 10 + np.arange(10)).ravel()
            bs.append(roc_auc_score(y[i], st[b_][i], sample_weight=ww[i]) - roc_auc_score(y[i], st[a_][i], sample_weight=ww[i]))
        bs = np.array(bs)
        print(f"{wname:22s} {b_} - {a_} (swap{' inside the bundle' if b_ == 'Bc' else ' alone'}): select [{d[0]:+.6f} {d[1]:+.6f}] | confirm "
              f"[{d[2]:+.6f} {d[3]:+.6f}] | 4-half {d.mean():+.6f} ({int((d > 0).sum())}/4); boot P {(bs > 0).mean():.2f}", flush=True)
