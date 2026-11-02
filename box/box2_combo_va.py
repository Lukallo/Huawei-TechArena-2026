#!/usr/bin/env python3
"""box2: export the VAL side of the a2-form combo files (JOB-feinmaster-3).

For each kept-combo json: the same full-val Caruana-48 refit weights that box/box2_combo.py used for the eval CSV
(deterministic), blend -> probit(rank) + R + 0.105 J on val, in the pool's va_rowidx order (479,090 rows). Also the a2 file
itself (box/final/kept_r7joint_refit.json = box2_r7joint_a2.csv). These are IN-SAMPLE val scores (weights fit on the same val rows);
the honest nested deltas are box2_combo.py's HONEST lines. Each eval side is rebuilt too and checked against the shipped CSV.

  python box/box2_combo_va.py OUT_DIR name=kept.json[:csv] ...
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

out = sys.argv[1]; specs = sys.argv[2:]
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "../fm2/a2parts"
R = {m: np.load(f"{A2}/a1terms_{m}.npy") for m in ("va", "ev")}; J = {m: np.load(f"{A2}/j14cen_{m}.npy") for m in ("va", "ev")}


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt


os.makedirs(out, exist_ok=True); sub = pd.read_csv("box_r7joint_refit.csv"); meta = {}
for s in specs:
    name, rest = s.split("=", 1); kp, csv = (rest.split(":") + [None])[:2]
    G.kept = json.load(open(kp)); Sv, Se = G.pool("va"), G.pool("ev"); names = list(Sv)
    Xv = np.column_stack([Sv[n][0] for n in names]); Xe = np.column_stack([Se[n][0] for n in names])
    w = caruana(Xv, G.y)
    f = lambda X, m: norm.ppf(rankdata(X @ w / w.sum()) / (len(X) + 1)) + R[m] + 0.105 * J[m]
    va, ev = f(Xv, "va"), f(Xe, "ev")
    np.save(f"{out}/{name}_va.npy", va.astype(np.float64))
    chk = ""
    if csv and os.path.exists(csv):
        c = pd.read_csv(csv).set_index("rowid")["predicted_probability"].loc[G.erid.astype(str)].values
        p = rankdata(ev) / (len(ev) + 1)
        chk = f"; eval rebuild vs {csv}: max |d| {np.abs(np.round(p, 7) - c).max():.1e}, rank corr {np.corrcoef(rankdata(p), rankdata(c))[0, 1]:.8f}"
    meta[name] = {"kept": kp, "weights": {n: int(x) for n, x in zip(names, w) if x}, "val_auc_in_sample": float(roc_auc_score(G.y, va))}
    print(f"{name}: in-sample val AUC {meta[name]['val_auc_in_sample']:.5f}, weights {meta[name]['weights']}{chk}", flush=True)
np.save(f"{out}/va_rowidx.npy", G.vri); json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
print("EXPORT_OK")
