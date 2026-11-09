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


def wblend(X, w):
    """Fixed-order elementwise weighted mean (box3 J11b): X @ w goes through BLAS, whose summation order depends on the CPU
    kernel, so the CSV md5 changed across hosts. Elementwise adds in column order are identical on every machine."""
    acc = np.zeros(len(X), np.float64)
    for j in range(X.shape[1]):
        if w[j]:
            acc = acc + float(w[j]) * X[:, j].astype(np.float64)
    return acc / float(np.sum(w))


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
    NB = int(os.environ.get("BAG", 0))   # BAG=16: L33 bag = mean Caruana-48 counts over NB random event halves of all val
    if NB:                               # (identical halves and order to box2_combo.py's 'full' bag: default_rng(1000 + b))
        evr = np.arange(len(G.y))[::10]

        def _half_fit(b):   # one half-fit; identical result serial or forked (Caruana is deterministic elementwise numpy)
            r = np.random.default_rng(1000 + b).random(len(evr)) < 0.5
            half = np.zeros(len(G.y), bool); half[np.repeat(evr[r], 10) + np.tile(np.arange(10), r.sum())] = True
            return caruana(Xv[half], G.y[half])
        import multiprocessing as _mp
        with _mp.get_context("fork").Pool(min(NB, int(os.environ.get("BAG_JOBS", NB)))) as _pool:
            ws = _pool.map(_half_fit, range(NB))   # map keeps b order, so the mean is summed in the same order
        w = np.mean(ws, 0)
    else:
        w = caruana(Xv, G.y)
    OFF = {"va": 0.0, "ev": 0.0}
    if os.environ.get("OFF"):   # OFF='<va.npy>:<ev.npy>:<g>' as in box2_combo.py (ev.npy in eval.npz r_rowid order -> pool ev_rowid order)
        rid = np.load("data/eval.npz")["r_rowid"].astype(str); pos = pd.Series(np.arange(len(rid)), index=rid)
        for one in os.environ["OFF"].split(","):   # several offsets summed in order, as box2_combo.py
            pv, pe, g = one.split(":"); g = float(g)
            OFF = {"va": OFF["va"] + g * np.load(pv).astype(np.float64).ravel(),
                   "ev": OFF["ev"] + g * np.load(pe).astype(np.float64).ravel()[pos.loc[G.erid.astype(str)].values]}
    f = lambda X, m: norm.ppf(rankdata(wblend(X, w)) / (len(X) + 1)) + R[m] + 0.105 * J[m] + OFF[m]
    va, ev = f(Xv, "va"), f(Xe, "ev")
    np.save(f"{out}/{name}_va.npy", va.astype(np.float64))
    chk = ""
    if csv and os.path.exists(csv):
        c = pd.read_csv(csv).set_index("rowid")["predicted_probability"].loc[G.erid.astype(str)].values
        p = rankdata(ev) / (len(ev) + 1)
        chk = f"; eval rebuild vs {csv}: max |d| {np.abs(np.round(p, 7) - c).max():.1e}, rank corr {np.corrcoef(rankdata(p), rankdata(c))[0, 1]:.8f}"
    if os.environ.get("WRITE"):   # WRITE=<csv>: write this file's eval side (rank/(n+1), rowid order of box_r7joint_refit.csv)
        p = rankdata(ev) / (len(ev) + 1)
        o = pd.DataFrame({"rowid": G.erid.astype(str), "predicted_probability": p}).set_index("rowid").loc[sub.rowid].reset_index()
        o.to_csv(os.environ["WRITE"], index=False, float_format="%.7f")
    meta[name] = {"kept": kp, "weights": {n: round(float(x), 4) for n, x in zip(names, w) if x}, "recipe": (("bag%d" % NB) if NB else "refit") + (f" + offset {os.environ['OFF']}" if os.environ.get("OFF") else ""), "val_auc_in_sample": float(roc_auc_score(G.y, va))}
    print(f"{name}: in-sample val AUC {meta[name]['val_auc_in_sample']:.5f}, weights {meta[name]['weights']}{chk}", flush=True)
np.save(f"{out}/va_rowidx.npy", G.vri); json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
print("EXPORT_OK")
