#!/usr/bin/env python3
"""Diagnostics on the day-6 validation set: where does the AUC come from, and what predicts
whether an event gets a click at all?"""
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.argv = sys.argv[:1]
os.environ.setdefault("K_SVD", "12")
import pipeline as P  # noqa: E402

c = P.T0 + 6 * P.DAY
evs = P.first_events(c, P.T0 + 7 * P.DAY)
X, y, rows, cols = P.build(c, P.T, evs, True)
pred = np.load("valpred_k12.npz")
assert (pred["rows"] == rows).all()
p = pred["p"]
col = {n: X[:, j] for j, n in enumerate(cols)}

Y = y.reshape(-1, 10); Pm = p.reshape(-1, 10)
has = Y.max(1)
print(f"events {len(has):,}, with click {has.mean():.3f}")
print(f"overall AUC                      {roc_auc_score(y, p):.4f}")

# 1) within-event ranking: for clicked events, rank of the clicked item among the 10
r = Pm.argsort(1).argsort(1)  # 0 = lowest
clicked_rank = r[has == 1][Y[has == 1] == 1]
print(f"within-event AUC (clicked events) {np.mean(clicked_rank) / 9:.4f}   top-1 hit rate {np.mean(clicked_rank == 9):.3f}")

# 2) across events: does the model know which events have a click?
for name, s in [("sum of preds", Pm.sum(1)), ("max pred", Pm.max(1))]:
    print(f"event has-click AUC from {name:12s} {roc_auc_score(has, s):.4f}")

# 3) oracle decompositions
perfect_within = Pm.copy()
perfect_within[has == 1] = np.where(Y[has == 1] == 1, Pm[has == 1].max(1, keepdims=True) + 1e-6, Pm[has == 1])
print(f"AUC if within-event ranking were perfect {roc_auc_score(y, perfect_within.ravel()):.4f}")
perfect_event = Pm * np.where(has[:, None] == 1, 1.0, 0.0) + np.where(has[:, None] == 1, 0, -1)
print(f"AUC if click/no-click were known     {roc_auc_score(y, perfect_event.ravel()):.4f}")

# 4) what predicts has-click at event level?
print("\nevent-level has-click AUC of single signals:")
ev_feats = {
    "h_len": col["h_len"].reshape(-1, 10)[:, 0],
    "h_since_last_h (neg)": -col["h_since_last_h"].reshape(-1, 10)[:, 0],
    "h_n_1d": col["h_n_1d"].reshape(-1, 10)[:, 0],
    "u_ctr": col["u_ctr"].reshape(-1, 10)[:, 0],
    "u_lc_all": col["u_lc_all"].reshape(-1, 10)[:, 0],
    "hour": col["hour"].reshape(-1, 10)[:, 0],
    "tb": col["tb"].reshape(-1, 10)[:, 0],
    "slate max svd_hq_cos": col["svd_hq_cos"].reshape(-1, 10).max(1),
    "slate mean svd_hq_cos": col["svd_hq_cos"].reshape(-1, 10).mean(1),
    "slate max svd_uv": col["svd_uv"].reshape(-1, 10).max(1),
    "slate max in_hist_cnt": col["in_hist_cnt"].reshape(-1, 10).max(1),
    "slate mean i_ctr": col["i_ctr"].reshape(-1, 10).mean(1),
}
for n, v in ev_feats.items():
    a = roc_auc_score(has, v)
    print(f"  {n:24s} {max(a, 1 - a):.4f} ({'+' if a >= 0.5 else '-'})")
for n in ("hour", "tb"):
    v = ev_feats[n]
    print(f"  click rate by {n}:", {int(k): round(float(has[v == k].mean()), 3) for k in np.unique(v)})

# 5) candidate selection: are slates taste-driven? compare slate similarity to random items
Hn = col["svd_hq_cos"].reshape(-1, 10)
print(f"\nmean svd_hq_cos of shown candidates {Hn.mean():.4f}; clicked {Hn[Y == 1].mean():.4f}; non-clicked {Hn[Y == 0].mean():.4f}")
print("fraction of candidates in user's history:", round(float((col['in_hist_cnt'] > 0).mean()), 4))
