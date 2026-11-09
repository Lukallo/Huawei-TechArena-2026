#!/usr/bin/env python3
"""QUEUE J40e / magpie J40_REAUDIT rank 1 (Q49), step 0 (box1): BPMF (Russ-YANG bpmf.py, tau 0.01) vs WALS at the VAL
cutoff 1737676800, same cells/confidences as their din_wals fit (k 9, alpha 600, beta 1000). Scores = posterior-mean
u.v (BPMF) and the cached din_wals u.v on the rg4 val frame rows; prints standalone AUC, within-event AUC and the
within-event Spearman. Continue (frames + LightGBM) only if Spearman <= 0.95.
  cd <hw_comp repo> && python /path/box/q49_step0.py [tau] [k]
"""
import sys
import time

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")
from bpmf import bpmf  # noqa: E402
from wals import wals  # noqa: E402
from common import load_tables  # noqa: E402

tau = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01; K = int(sys.argv[2]) if len(sys.argv) > 2 else 9
C = 1737676800; t0 = time.time()
rows, events = load_tables()
from features import Context  # noqa: E402
ctx = Context(rows, events)
n_items, n_users = int(ctx.rows["item"].max()) + 1, int(ctx.events["user"].max()) + 1
fr = pl.read_parquet(f"data/feat/rg4_{C}_val_0.parquet", columns=["rowid", "event", "user", "item", "clicked"]).sort("event", "rowid")
u_idx, i_idx = fr["user"].to_numpy(), fr["item"].to_numpy(); y = fr["clicked"].fill_null(0).to_numpy(); ev = fr["event"].to_numpy()
z = np.load(f"data/feat/din_wals_{C}.npz"); s_w = np.einsum("ij,ij->i", z["u"][u_idx], z["v"][i_idx])
_u, _v = wals(ctx.clicks.filter(pl.col("ts") < C), ctx.rows.filter(pl.col("ts") < C), n_users, n_items, K, 600.0, 1000.0); s_b = np.einsum("ij,ij->i", _u[u_idx], _v[i_idx])
if False: s_b, _ = bpmf(ctx.clicks.filter(pl.col("ts") < C), ctx.rows.filter(pl.col("ts") < C), n_users, n_items, k=K,
              alpha=600.0, beta=1000.0, tau=tau, pairs=(u_idx, i_idx))
print(f"bpmf fit {time.time() - t0:.0f}s (tau {tau}, k {K})", flush=True)


def within(s):
    d = pd.DataFrame({"e": ev, "s": s, "y": y}); a = []
    for _, g in d.groupby("e"):
        if g.y.sum() == 1 and len(g) > 1:
            s1 = g.s[g.y == 1].iloc[0]; a.append(((g.s < s1).sum() + 0.5 * ((g.s == s1).sum() - 1)) / (len(g) - 1))
    return float(np.mean(a))


d = pd.DataFrame({"e": ev, "a": s_b, "b": s_w}); g = d.groupby("e"); ra = g["a"].rank(); rb = g["b"].rank()
ra = ra - ra.groupby(d["e"]).transform("mean"); rb = rb - rb.groupby(d["e"]).transform("mean")
rho = float(((ra * rb).groupby(d["e"]).sum() / np.sqrt((ra**2).groupby(d["e"]).sum() * (rb**2).groupby(d["e"]).sum()).replace(0, np.nan)).mean())
print(f"Q49 step0: WALS k {K}: AUC {roc_auc_score(y, s_b):.5f} within {within(s_b):.5f} | WALS din: AUC {roc_auc_score(y, s_w):.5f} "
      f"within {within(s_w):.5f} | within-event Spearman BPMF vs WALS {rho:.4f} -> {'CONTINUE' if rho <= 0.95 else 'STOP (<= 0.95 needed)'}", flush=True)
