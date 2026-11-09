#!/usr/bin/env python3
"""J40g pre-test: Q14 SGNS columns (box/work/q14/{sg16,sg16l4}_val.npz, test side Ate = v_Rva as of C4) as a shallow
residual over combo9's val side. Harness = box3 resmine/J29 (calibrated logistic init on the base's z-rank features +
LightGBM num_leaves 7, min_data 2000, lr 0.01, R250/R500, gate's 4 event folds). Arms: A = calib only, X = calib + cols.
Also standalone within-event AUC of the cos-to-mean-history column and its within-event Spearman vs combo9.
  NT=32 python box/q14_pretest.py
"""
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = T["r_ev"][vri]
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
base = np.load("box/work/combo9/combo9_va.npy").astype(np.float64).ravel(); assert len(base) == len(y)
base = pd.Series(base).rank().values / len(base)
say(f"combo9 val {roc_auc_score(y, base):.5f}")
zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
ZB = np.c_[zb, zb ** 2, base - pd.Series(base).groupby(ev).transform("max").values, np.log(pd.Series(base).groupby(ev).transform("sum").values)]
fa = lambda s_: np.array([roc_auc_score(y[fold == f], s_[fold == f]) for f in range(4)])
Yv = y.reshape(-1, 10); hasclk = Yv.sum(1) == 1
assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all()


def wauc(s):
    S_ = np.asarray(s).reshape(-1, 10)[hasclk]; Y_ = Yv[hasclk]; ps = (S_ * Y_).sum(1, keepdims=True)
    return float(((S_ < ps).sum(1) + 0.5 * ((S_ == ps).sum(1) - 1)).mean() / 9)


def wrho(a, b):
    df = pd.DataFrame({"e": ev, "a": a, "b": b}); g = df.groupby("e")
    ra = g["a"].rank(); rb = g["b"].rank()
    ra = ra - ra.groupby(df["e"]).transform("mean"); rb = rb - rb.groupby(df["e"]).transform("mean")
    num = (ra * rb).groupby(df["e"]).sum(); den = np.sqrt((ra ** 2).groupby(df["e"]).sum() * (rb ** 2).groupby(df["e"]).sum())
    return float((num / den.replace(0, np.nan)).mean())


cols = {}
for arm in ("sg16", "sg16l4"):
    z = np.load(f"box/work/q14/{arm}_val.npz"); assert str(z["mode"]) == "val"
    pos = pd.Series(np.arange(len(z["Rte"])), index=z["Rte"]).reindex(vri).values
    assert not np.isnan(pos).any(); A = z["Ate"][pos.astype(int)]
    cols[arm] = pd.DataFrame(A, columns=[str(n) for n in z["names"]])
    c = cols[arm][f"{arm}_cos"].values; cf = np.where(np.isnan(c), -2, c)
    say(f"{arm}: cover {np.mean(~np.isnan(c)):.3f}  cos-to-mean-history standalone within {wauc(cf):.4f} "
        f"global {roc_auc_score(y, cf):.4f}  within-event Spearman vs combo9 {wrho(cf, base):.3f}  (combo9 within {wauc(base):.4f})")
    for n in cols[arm].columns:
        if not n.endswith("_dmax"):
            v = cols[arm][n].values; say(f"    {n:16s} within {wauc(np.where(np.isnan(v), np.nanmin(v) - 1, v)):.4f}")


def cv(F, R):
    P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=int(os.environ.get("NT", 32)), verbose=-1)
    oof = np.zeros(len(y))
    for f in range(4):
        tr, te = fold != f, fold == f; m = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, b = m.decision_function(ZB[tr]), m.decision_function(ZB[te])
        if F is None:
            oof[te] = b; continue
        bst = lgb.train(P, lgb.Dataset(F[tr], y[tr], init_score=a), R)
        oof[te] = b + bst.predict(F[te], raw_score=True)
    return oof


oA = cv(None, 0); say(f"calib A {roc_auc_score(y, oA):.5f}")
for R in (250, 500):
    for arm in ("sg16", "sg16l4"):
        o = cv(cols[arm].values, R); d = roc_auc_score(y, o) - roc_auc_score(y, oA); df = fa(o) - fa(oA)
        print(f"RESID R{R} {arm} - calib: global {d:+.5f} folds {np.round(df, 5)} ({(df > 0).sum()}/4) | within {wauc(o) - wauc(oA):+.4f}", flush=True)
say("done")
