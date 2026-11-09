#!/usr/bin/env python3
"""J29 (box/QUEUE.md): clicker-centroid taste columns for rare candidate items, residual over combo6's val side.

U_w = unit mean of the production sphere-8 item vectors (box3 K24 lineage, sphfit at C4) over w's deduped pre-C4 clicks
(train clicked rows + train/eval history entries < C4). c_i = normalise(sum of U_w over the distinct clickers w of i),
leave-one-out: the scored user's own U_u is removed if u clicked i before C4. Columns per pool val row (u, i):
  cc_cos = cos(U_u, c_i), cc_n = clicker count (LOO), cc_gap = cc_cos - cos(U_u, V_i), cc_rk = within-event pct rank of cc_cos.
Base = combo6_va.npy (box2_a2_combos_va.zip, pool va_rowidx order). Harness = resmine/g6 (calibrated init + shallow LightGBM
residual, gate folds). Arms: A calib; B cc; G6 control; C G6 + cc. Within-slate AUC (OOF) on clicked events whose clicked
candidate has <= 5 pre-C4 clicks, and on 11+ (sanity).
  python box/box3_j29.py
"""
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

t0 = time.time(); C4 = 1737676800; NU, NI = 54456, 50000
say = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; vu = r_user[vri].astype(np.int64); vi = r_item[vri].astype(np.int64)
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
assert np.array_equal(np.load("box/work/box3/carry/va_rowidx.npy"), vri)
base = np.load("box/work/box3/carry/combo6_va.npy").astype(np.float64)
base = pd.Series(base).rank().values / len(base)        # a2-form scores can be negative; the harness uses rank scores

pre = (e_ts < C4)[r_ev]; ck = pre & (r_click == 1)
hu = np.r_[np.repeat(e_user, np.diff(h_off)), np.repeat(E["e_user"], np.diff(E["h_off"]))]
hi = np.r_[h_item, E["h_item"]]; ht = np.r_[h_ts, E["h_ts"]]; hk = ht < C4
cl = pd.DataFrame({"u": np.r_[hu[hk], r_user[ck]], "i": np.r_[hi[hk], r_item[ck]], "t": np.r_[ht[hk], e_ts[r_ev[ck]]]}).drop_duplicates()
cu, ci = cl.u.values.astype(np.int64), cl.i.values.astype(np.int64)
i_clk = np.bincount(ci, minlength=NI)                                  # pre-C4 clicks per item (rare-item cohort)
V = np.load("box/work/k24/sphfit_c1737676800_k24_lw.npy").astype(np.float64)
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
Usum = np.zeros((NU, V.shape[1])); np.add.at(Usum, cu, V[ci]); U = unit(Usum)
pairs = np.unique(cu * NI + ci); pu, pi = pairs // NI, pairs % NI       # distinct (clicker, item)
S = np.zeros((NI, V.shape[1])); np.add.at(S, pi, U[pu]); n_i = np.bincount(pi, minlength=NI).astype(float)
own = np.isin(vu * NI + vi, pairs)                                     # scored user clicked this item before C4
Sl = S[vi] - np.where(own[:, None], U[vu], 0.0); nl = n_i[vi] - own
c = unit(Sl); has = nl > 0
D = pd.DataFrame({"e": ev})
D["cc_cos"] = np.where(has, (U[vu] * c).sum(1), np.nan); D["cc_n"] = nl
D["cc_gap"] = D.cc_cos - (U[vu] * V[vi]).sum(1)
D["cc_rk"] = D.groupby("e")["cc_cos"].rank(pct=True)
CC = ["cc_cos", "cc_n", "cc_gap", "cc_rk"]
G6n = list(np.loadtxt("box/work/box3/g6_names.txt", dtype=str)); g6 = np.load("box/work/box3/g6_cols.npy")
for j, nme in enumerate(G6n):
    D[nme] = g6[:, j]
say(f"columns ready; own-click rows {own.mean():.4f}, items with 0 LOO clickers {(~has).mean():.4f}")

Yv = y.reshape(-1, 10); hasclk = Yv.sum(1) == 1
pos_item = np.where(hasclk, (vi.reshape(-1, 10) * Yv).sum(1), -1)
rare_ev = hasclk & (i_clk[np.maximum(pos_item, 0)] <= 5); pop_ev = hasclk & (i_clk[np.maximum(pos_item, 0)] >= 11)


def wauc(s, m):
    S_ = np.asarray(s).reshape(-1, 10)[m]; Y_ = Yv[m]; ps = (S_ * Y_).sum(1, keepdims=True)
    return float(((S_ < ps).sum(1) + 0.5 * ((S_ == ps).sum(1) - 1)).mean() / 9)


print(f"events: clicked {hasclk.sum()}, clicked item <= 5 clicks {rare_ev.sum()}, >= 11 {pop_ev.sum()}")
print(f"standalone within: cc_cos all {wauc(np.nan_to_num(D.cc_cos.values, nan=-2), hasclk):.4f} rare {wauc(np.nan_to_num(D.cc_cos.values, nan=-2), rare_ev):.4f};"
      f" cos(U,V) rare {wauc((U[vu] * V[vi]).sum(1), rare_ev):.4f}; combo6 rare {wauc(base, rare_ev):.4f} pop {wauc(base, pop_ev):.4f}")
zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
ZB = np.c_[zb, zb ** 2, base - pd.Series(base).groupby(ev).transform("max").values, np.log(pd.Series(base).groupby(ev).transform("sum").values)]
fa = lambda s_: np.array([roc_auc_score(y[fold == f], s_[fold == f]) for f in range(4)])


def cv(cols, R=250):
    P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=int(os.environ.get("NT", 90)), verbose=-1)
    oof = np.zeros(len(y))
    for f in range(4):
        tr, te = fold != f, fold == f; m = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, b = m.decision_function(ZB[tr]), m.decision_function(ZB[te])
        if not cols:
            oof[te] = b; continue
        bst = lgb.train(P, lgb.Dataset(D.loc[tr, cols].values, y[tr], init_score=a), R)
        oof[te] = b + bst.predict(D.loc[te, cols].values, raw_score=True)
    return oof


for R in (250, 500):
    o = {"A": cv([], R), "B": cv(CC, R), "G6": cv(G6n, R), "C": cv(G6n + CC, R)}
    for x, ref in (("B", "A"), ("C", "G6"), ("G6", "A")):
        d = roc_auc_score(y, o[x]) - roc_auc_score(y, o[ref]); df = fa(o[x]) - fa(o[ref])
        print(f"R{R} {x} - {ref}: global {d:+.5f} folds {np.round(df, 5)} ({(df > 0).sum()}/4) | within rare {wauc(o[x], rare_ev) - wauc(o[ref], rare_ev):+.4f}"
              f"  pop {wauc(o[x], pop_ev) - wauc(o[ref], pop_ev):+.4f}", flush=True)
say("done")
