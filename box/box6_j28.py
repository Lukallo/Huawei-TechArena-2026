#!/usr/bin/env python3
"""box6 J28 (G6u): exposure-prior smoothing of the G6 group click-share block for light-history users.
Harness = box/box3_g6.py, exec'd unchanged up to its finished G6 columns (one in-memory edit: it also keeps each EX
resolution's group labels in GRP). Base = box2's combo6 val (box-results box2_a2_combos_va.zip; va_rowidx == pool's).
New columns per EX resolution K (10/20/40/80), all pre-C4:
  imp_share_ug = (imp_ug + 1/K) / (n_imp_u + 1)          imp_ug = user's impression rows in group g
  lift_g = global click share of g / global impression share of g
  prior_ug = imp_share_ug * lift_g, renormalised over g per user
  exK_uclk = (n_ug + 2 prior_ug) / (n_clk_u + 2);  exK_ulift = log(exK_uclk / prior_g_global);  exK_urk = within-event pct rank
  plus n_clk_u (once).
Arms (cv at R 250 / 500, gate folds): A = G6 (ex all + ta all); B = G6 with each EX block's clk/lift/rk replaced by
uclk/ulift/urk (n, dmax kept) + n_clk_u; C = G6 + all u-prior columns + n_clk_u.
Report B-A, C-A: global OOF AUC delta + folds; within-slate AUC (pos-anchored, clicked events) on h_len <= 4 events and on
u_imp <= 30 users. PASS: cohort h_len<=4 within delta >= +0.002 AND global >= +0.00010 with 4/4 folds, for B or C.
  BASE=<combo6_va.npy> NT=40 python box/box6_j28.py
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(root); sys.path.insert(0, root)
src = open("box/box3_g6.py").read()
cut = src.index("def wauc(")
pre = src[:cut]
old = 'grp = KMeans(K, n_init=4, random_state=0).fit(Fi[top, 1:20]).predict(Fi[:, 1:20]); EX[K] = share_cols(grp, K, f"ex{K}")'
assert pre.count(old) == 1, "box3_g6.py EX loop changed"
pre = pre.replace(old, old + "; GRP[K] = grp").replace("EX, TA = {}, {}", "EX, TA, GRP = {}, {}, {}")
assert "GRP = {}" in pre
G = {"__name__": "box3_g6_prefix"}
exec(compile(pre, "box3_g6.py[prefix]", "exec"), G)
globals().update({k: v for k, v in G.items() if not k.startswith("__")})

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import lightgbm as lgb  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

# ---------------- u-prior columns
UP = {}
D["n_clk_u"] = n_clk_u[vu]
for K, grp in GRP.items():
    tag = f"ex{K}"
    imp_ug = np.zeros((NU, K)); np.add.at(imp_ug, (bu, grp[bi]), 1.0)
    imp_share = (imp_ug + 1.0 / K) / (n_imp_u[:, None] + 1.0)
    clk_g = np.bincount(grp[ci_], minlength=K) / len(ci_)
    imp_g = np.bincount(grp[bi], minlength=K) / len(bi)
    lift = clk_g / np.maximum(imp_g, 1e-12)
    pr = imp_share * lift[None, :]; pr = pr / pr.sum(1, keepdims=True)
    q = vu * K + grp[vi]
    n_ug = pd.Series(1, index=cu_ * K + grp[ci_]).groupby(level=0).size().reindex(q).fillna(0).values
    prior_ug = pr[vu, grp[vi]]
    D[f"{tag}_uclk"] = (n_ug + 2 * prior_ug) / (n_clk_u[vu] + 2)
    D[f"{tag}_ulift"] = np.log(D[f"{tag}_uclk"] / clk_g[grp[vi]])
    D[f"{tag}_urk"] = D.groupby("e")[f"{tag}_uclk"].rank(pct=True)
    assert np.isfinite(D[[f"{tag}_uclk", f"{tag}_ulift", f"{tag}_urk"]].values).all()
    UP[K] = [f"{tag}_uclk", f"{tag}_ulift", f"{tag}_urk"]
    say(f"u-prior {tag}: users with impressions {(n_imp_u > 0).mean():.3f}; corr(uclk, clk) {np.corrcoef(D[f'{tag}_uclk'], D[f'{tag}_clk'])[0, 1]:.3f}")

# ---------------- harness pieces (as box3_g6.py, base = combo6)
BASE = os.environ.get("BASE", "../box6_dl/combos/x/combo6_va.npy")
base = np.load(BASE); assert len(base) == len(y)
base = pd.Series(base).rank().values / len(base)   # combo6 is an a2-form (probit) blend with negatives: use its rank scale in (0, 1]
zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
ZB = np.c_[zb, zb ** 2, base - pd.Series(base).groupby(ev).transform("max").values, np.log(pd.Series(base).groupby(ev).transform("sum").values)]
fa = lambda s_: np.array([roc_auc_score(y[fold == f], s_[fold == f]) for f in range(4)])
assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all()
h_len_row = np.diff(h_off)[ev]; ev_hlen = h_len_row.reshape(-1, 10)[:, 0]
ev_uimp = n_imp_u[vu].reshape(-1, 10)[:, 0]


def wauc(s_, evmask=None):
    S = np.asarray(s_).reshape(-1, 10); Yv = y.reshape(-1, 10); h = Yv.sum(1) == 1
    if evmask is not None:
        h = h & evmask
    S, Yv = S[h], Yv[h]; ps = (S * Yv).sum(1, keepdims=True)
    return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9), int(h.sum())


def cv(cols, R=250):
    P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=int(os.environ.get("NT", 40)), verbose=-1)
    oof = np.zeros(len(y))
    for f in range(4):
        tr, te = fold != f, fold == f; m = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, b = m.decision_function(ZB[tr]), m.decision_function(ZB[te])
        if not cols:
            oof[te] = b; continue
        bst = lgb.train(P, lgb.Dataset(D.loc[tr, cols].values, y[tr], init_score=a), R)
        oof[te] = b + bst.predict(D.loc[te, cols].values, raw_score=True)
    return oof


exall = sum(EX.values(), []); taall = sum(TA.values(), [])
A = exall + taall
B = taall + sum(([f"ex{K}_n", f"ex{K}_dmax"] + UP[K] for K in EX), []) + ["n_clk_u"]
C = A + sum(UP.values(), []) + ["n_clk_u"]
cohorts = {"h_len<=4": ev_hlen <= 4, "u_imp<=30": ev_uimp <= 30, "all": None}
print(f"cohorts (clicked events): " + ", ".join(f"{k} {wauc(base, m)[1]:,}" for k, m in cohorts.items()), flush=True)
o0 = cv([]); a0 = roc_auc_score(y, o0); f0 = fa(o0)
print(f"base combo6 calib: AUC {a0:.5f}; within " + ", ".join(f"{k} {wauc(o0, m)[0]:.4f}" for k, m in cohorts.items()), flush=True)
res = {}
for R in (250, 500):
    for name, cols in (("A", A), ("B", B), ("C", C)):
        oo = cv(cols, R); res[(name, R)] = oo
        print(f"R{R} {name} ({len(cols)} cols): vs calib {roc_auc_score(y, oo) - a0:+.5f} folds {np.round(fa(oo) - f0, 5)}; within "
              + ", ".join(f"{k} {wauc(oo, m)[0]:.4f}" for k, m in cohorts.items()), flush=True)
    for name in ("B", "C"):
        d = roc_auc_score(y, res[(name, R)]) - roc_auc_score(y, res[("A", R)]); df = fa(res[(name, R)]) - fa(res[("A", R)])
        wd = {k: wauc(res[(name, R)], m)[0] - wauc(res[("A", R)], m)[0] for k, m in cohorts.items()}
        ok = wd["h_len<=4"] >= 0.002 and d >= 0.00010 and (df > 0).all()
        print(f"R{R} {name}-A: global {d:+.5f} folds {np.round(df, 5)} ({int((df > 0).sum())}/4); within delta "
              + ", ".join(f"{k} {v:+.4f}" for k, v in wd.items()) + f"  -> {'PASS' if ok else 'FAIL'}", flush=True)
say("J28 done")
