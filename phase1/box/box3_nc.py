#!/usr/bin/env python3
"""box3 pre-test (Fable 3 Nov, pick 2): do slate-level aggregates of the G6 / taste / exposure blocks carry P(any) information
the blend lacks? Residual proxy for feeding L14+G6 into the MNL net's no-click utility.
Base = a combo val side (default combo6; combo8 when box2 exports it), rank-normalised. Arms (resmine harness, shallow LightGBM,
gate folds, R250/R500): A = row-level G6 (control); B = A + event aggregates: per event mean/std of each G6 click-share column
(ex10/20/40/80, ta32/128/512) and the count of candidates with positive lift; L1 cos (unit, C4; a stand-in for L14 b0) and ex_cos
mean/std; the user's shrunk pre-C4 has-click rate, log pre-C4 impressions, history length.
  BASE=box/work/box3/carry/combo6_va.npy python box/box3_nc.py
"""
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

t0 = time.time(); C4 = 1737676800; NU = 54456
T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_click, e_user, e_ts, h_off = T["r_ev"], T["r_user"], T["r_click"], T["e_user"], T["e_ts"], T["h_off"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; vu = r_user[vri].astype(np.int64)
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
b = np.load(os.environ.get("BASE", "box/work/box3/carry/combo6_va.npy")).astype(np.float64)
base = pd.Series(b).rank().values / len(b)
G6n = list(np.loadtxt("box/work/box3/g6_names.txt", dtype=str)); g6 = np.load("box/work/box3/g6_cols.npy")
D = pd.DataFrame(g6, columns=G6n); D.insert(0, "e", ev)
L = np.load("box/work/box3/eo_0.npz"); D["l1cos"] = L["cos"]; D["excos"] = L["ex"]
gb = D.groupby("e"); AG = []
for c in [c for c in G6n if c.endswith("_clk")] + ["l1cos", "excos"]:
    D[c + "_em"] = gb[c].transform("mean"); D[c + "_es"] = gb[c].transform("std"); AG += [c + "_em", c + "_es"]
for c in [c for c in G6n if c.endswith("_lift")]:
    D[c + "_npos"] = (D[c] > 0).groupby(D.e).transform("sum"); AG.append(c + "_npos")
pe = e_ts < C4; ev_click = np.bincount(r_ev, weights=r_click, minlength=len(e_ts)) > 0
u_ev = np.bincount(e_user[pe], minlength=NU); u_hc = np.bincount(e_user[pe], weights=ev_click[pe], minlength=NU)
D["u_hc"] = (u_hc[vu] + 0.636 * 5) / (u_ev[vu] + 5)
D["u_nimp"] = np.log1p(np.bincount(r_user[(e_ts < C4)[r_ev]], minlength=NU)[vu]); D["h_len"] = np.diff(h_off)[ev]
AG += ["u_hc", "u_nimp", "h_len"]
print(f"columns: G6 {len(G6n)}, aggregates {len(AG)} [{time.time()-t0:.0f}s]", flush=True)
zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
ZB = np.c_[zb, zb ** 2, base - pd.Series(base).groupby(ev).transform("max").values, np.log(pd.Series(base).groupby(ev).transform("sum").values)]
fa = lambda s_: np.array([roc_auc_score(y[fold == f], s_[fold == f]) for f in range(4)])


def cv(cols, R):
    P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=90, verbose=-1)
    oof = np.zeros(len(y))
    for f in range(4):
        tr, te = fold != f, fold == f; m = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, bb = m.decision_function(ZB[tr]), m.decision_function(ZB[te])
        if not cols:
            oof[te] = bb; continue
        bst = lgb.train(P, lgb.Dataset(D.loc[tr, cols].values, y[tr], init_score=a), R)
        oof[te] = bb + bst.predict(D.loc[te, cols].values, raw_score=True)
    return oof


# event-level has-click AUC of the residual model's event sum (does it move P(any)?)
Yv = y.reshape(-1, 10).max(1)
ev_auc = lambda s_: roc_auc_score(Yv, np.exp(np.asarray(s_)).reshape(-1, 10).sum(1))
for R in (250, 500):
    o0 = cv([], R); oa = cv(G6n, R); ob = cv(G6n + AG, R)
    print(f"R{R}: A-calib {roc_auc_score(y, oa) - roc_auc_score(y, o0):+.5f} | B-A {roc_auc_score(y, ob) - roc_auc_score(y, oa):+.5f} folds "
          f"{np.round(fa(ob) - fa(oa), 5)} | event has-click AUC calib {ev_auc(o0):.4f} A {ev_auc(oa):.4f} B {ev_auc(ob):.4f}", flush=True)
print(f"done [{time.time()-t0:.0f}s]")
