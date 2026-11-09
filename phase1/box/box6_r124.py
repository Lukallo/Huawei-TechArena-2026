#!/usr/bin/env python3
"""box6 R124 item-specific repeat stickiness (Marsellus 00:09).

Train events < C4.  Repeat showing = the item is in the event's own history.  For every item with >= 50 repeat
showings, fit click ~ 1 + repeat_warm + repeat_window + user_hasclick_rate (the item's own intercept absorbs the
base/popularity term; user rate controls the user-composition part of the base).  delta_source = the repeat coefficient
in log-odds; EB-shrink to the inverse-variance global and count items with |delta - global| > 2 SE.
Kill if < 20 such items.  Otherwise build the row offset delta_i * repeat (within-event part) and gate on P4.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

T0, C4, NI = 1737331200, 1737676800, 50000
T = np.load("data/train.npz")
o = np.argsort(T["r_ev"], kind="stable")
C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
eu, ets = T["e_user"].astype(np.int64), T["e_ts"]
ev_ids = T["r_ev"][o][::10]
pre = np.flatnonzero(ets < C4)
Cp, Yp, Up = C[pre].ravel(), Y[pre].ravel(), np.repeat(eu[pre], 10)
Ep = np.repeat(ev_ids[pre], 10)
# user has-click rate before C4 (Beta-shrunk to the global rate)
ev_click = Y.any(1)
ne = np.bincount(eu[pre], minlength=54456); nc = np.bincount(eu[pre], weights=ev_click[pre], minlength=54456)
g = ev_click[pre].mean(); urate = (nc + 5 * g) / (ne + 5)
# repeat flag at the event
hl = np.diff(T["h_off"]); hev = np.repeat(np.arange(len(ets)), hl); hi = T["h_item"].astype(np.int64); ht = T["h_ts"]
hk = np.unique(hev.astype(np.int64) * NI + hi)
rep = np.isin(Ep * NI + Cp, hk)
# source of the repeat: last history timestamp of that item before the event
key = hev.astype(np.int64) * NI + hi
order = np.lexsort((ht, key)); ks, ts = key[order], ht[order]
# map key -> last ts via searchsorted on unique keys
uk, uidx = np.unique(ks, return_index=True)
last_ts = np.maximum.reduceat(ts, uidx)
pos = np.searchsorted(uk, Ep * NI + Cp)
ok = (pos < len(uk)) & (uk[np.minimum(pos, len(uk) - 1)] == Ep * NI + Cp)
src_warm = np.zeros(len(Cp), bool); src_win = np.zeros(len(Cp), bool)
src_warm[rep & ok] = last_ts[pos[rep & ok]] < T0
src_win[rep & ok] = last_ts[pos[rep & ok]] >= T0
print(f"train rows < C4 {len(Cp):,}, repeat {rep.mean():.4f}, warm-source {src_warm.mean():.4f}, window-source {src_win.mean():.4f}", flush=True)

# items with >= 50 repeat showings
nrep_item = np.bincount(Cp[rep], minlength=NI)
items = np.flatnonzero(nrep_item >= 50)
print(f"items with >=50 repeat showings: {len(items)}; max per-item repeat {int(nrep_item.max())}; "
      f"p99 of nonzero {np.quantile(nrep_item[nrep_item>0],.99):.1f}; repeat rows {int(rep.sum()):,}", flush=True)
if len(items) == 0:
    print("R124_KILLED_SCREEN: fewer than 20 items with |delta-global|>2SE (0 items estimable)", flush=True)
    print("R124_DONE", flush=True); raise SystemExit
rows = []
for it in items:
    m = Cp == it
    y = Yp[m].astype(int); wr = src_warm[m].astype(float); wi = src_win[m].astype(float)
    if y.sum() == 0 or y.sum() == y.size or wr.sum() < 5 or wi.sum() < 5:
        continue
    X = np.column_stack([np.ones(m.sum()), wr, wi, urate[Up[m]]])
    try:
        lr = LogisticRegression(C=1e6, fit_intercept=False, solver="lbfgs", max_iter=200).fit(X, y)
    except Exception:
        continue
    p = lr.predict_proba(X)[:, 1]; W = p * (1 - p)
    H = X.T @ (W[:, None] * X) + np.eye(4) * 1e-9
    cov = np.linalg.inv(H); se = np.sqrt(np.diag(cov))
    rows.append(dict(item=int(it), n=int(m.sum()), nrep=int(rep[m].sum()), d_warm=float(lr.coef_[0, 1]),
                     se_warm=float(se[1]), d_win=float(lr.coef_[0, 2]), se_win=float(se[2])))
df = pd.DataFrame(rows)
for src in ("warm", "win"):
    d, se = df[f"d_{src}"].values, df[f"se_{src}"].values
    w = 1 / np.maximum(se, 1e-3) ** 2
    glob = float((d * w).sum() / w.sum())
    tau2 = max(0.0, float(np.var(d, ddof=1) - np.mean(se ** 2)))
    shr = (d / se ** 2 + glob / max(tau2, 1e-6)) / (1 / se ** 2 + 1 / max(tau2, 1e-6))
    dev = np.abs(shr - glob) / se
    print(f"{src}: items {len(d)}, global {glob:+.3f}, sd(delta) {np.std(d):.3f}, tau {np.sqrt(tau2):.3f}, "
          f"|shr-glob|>2SE {int((dev > 2).sum())} (bar 20); q10/q50/q90 {np.quantile(shr,.1):+.3f}/{np.quantile(shr,.5):+.3f}/{np.quantile(shr,.9):+.3f}", flush=True)
df.to_csv("research_notes/2026-11-03_box6_r124_items.tsv", sep="\t", index=False)
print("R124_SCREEN_DONE", flush=True)
