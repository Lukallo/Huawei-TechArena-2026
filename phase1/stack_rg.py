#!/usr/bin/env python3
"""Nonlinear stacker over Adarsh's r6_rg pool: LightGBM on each family's probit(rank) + within-event rank and gap to
the event max, 4 event folds (same as rgblend.py), vs the fixed greedy blend on the same folds."""
Result (1 Nov): DEAD, -0.00074 (0/4 folds). The rank-average greedy is the right combiner.
import json
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

P = "adx/pool_rg"; Z = np.load(f"{P}/pool_r6_rg.npz"); W0 = json.load(open(f"{P}/pool_r6_rg.json"))["weights"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
ev = np.load("data/train.npz")["r_ev"][vri]
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
nrm = lambda a: rankdata(a) / len(a)
base = sum(w * nrm(Z[f"va_{k}"]) for k, w in W0.items())
df = pd.DataFrame({"ev": ev})
cols = {}
for k in W0:
    z = norm.ppf((rankdata(Z[f"va_{k}"]) - .5) / len(y)); df["z"] = z; g = df.groupby("ev")["z"]
    cols[k] = z; cols[k + "_rk"] = g.rank().values; cols[k + "_gap"] = z - g.transform("max").values
zb = norm.ppf((rankdata(base) - .5) / len(y)); df["z"] = zb; g = df.groupby("ev")["z"]
cols["blend"] = zb; cols["blend_gap"] = zb - g.transform("max").values; cols["blend_mean"] = g.transform("mean").values
X = np.column_stack(list(cols.values())).astype(np.float32)
prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.7,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=6)
d = []
for f in range(4):
    tr, te = fold != f, fold == f
    m = lgb.train(prm, lgb.Dataset(X[tr], y[tr]), 400)
    a1, a0 = roc_auc_score(y[te], m.predict(X[te])), roc_auc_score(y[te], base[te]); d.append(a1 - a0)
    print(f"fold {f}: stack {a1:.5f} blend {a0:.5f} {a1 - a0:+.5f}", flush=True)
print(f"stacker vs greedy blend: {np.mean(d):+.5f} ({(np.array(d) > 0).sum()}/4)")
