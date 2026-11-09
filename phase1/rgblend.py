#!/usr/bin/env python3
"""Blend tests on top of Adarsh's r6_rg pool (board 0.830878), agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip
unzipped to adx/pool_rg/. Our families from greedy/v102_team.json are mapped onto his val rows (train-row indices)
and eval rowids.

  python rgblend.py check            # reproduce submission_r6_rg.csv from the pool
  python rgblend.py add              # his weights + one of our families at weight w: full-val and 4-fold deltas
  python rgblend.py cv               # Caruana greedy over his + our families, fit on 3 event folds, scored on the 4th
  python rgblend.py write NAME fam:w ...   # his weights + extra (or overridden) weights -> submission_rg_NAME.csv
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = "data"; P = "adx/pool_rg"
Z = np.load(f"{P}/pool_r6_rg.npz"); W0 = json.load(open(f"{P}/pool_r6_rg.json"))["weights"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; erid = Z["ev_rowid"]
nrm = lambda a: rankdata(a) / len(a)
VA = {k: nrm(Z[f"va_{k}"]) for k in W0}; EV = {k: nrm(Z[f"ev_{k}"]) for k in W0}


def ours():
    rec = json.load(open("greedy/v102_team.json"))
    E = np.load(f"{D}/eval.npz"); rid = E["r_rowid"][np.load(f"{D}/final_Rev.npy")]
    epos = pd.Series(np.arange(len(rid)), index=rid).loc[erid].values
    for f in rec["families"]:
        if f["name"].startswith("ad_"):
            continue                                                # Adarsh's old families: superseded by the pool
        sub = lambda s: s.replace("$DATA_DIR", D)
        fin = sorted(glob.glob(sub(f["final"])))
        if not fin or not os.path.exists(sub(f["val"])):
            continue
        rows = np.load(sub(f.get("val_rows", "$DATA_DIR/s4_Rva.npy"))); v = np.load(sub(f["val"])).ravel()
        vpos = pd.Series(np.arange(len(rows)), index=rows).loc[vri].values
        ev = np.mean([nrm(np.load(x).ravel()) for x in fin], 0)
        VA[f["name"]] = nrm(v[vpos]); EV[f["name"]] = nrm(ev[epos])


def blend(S, w):
    return sum(w[k] * S[k] for k in w if w[k]) / sum(w.values())


ev_of = np.load(f"{D}/train.npz")["r_ev"][vri]
fold = (ev_of.astype(np.int64) * np.int64(2654435761) % 2**32) % 4


def folds(p):
    return [roc_auc_score(y[fold == f], p[fold == f]) for f in range(4)]


cmd = sys.argv[1]
if cmd == "check":
    p = nrm(blend(EV, W0)); sub = pd.read_csv(f"{P}/submission_r6_rg.csv").set_index("rowid")["predicted_probability"]
    print("rank corr with submission_r6_rg.csv:", np.corrcoef(p, rankdata(sub.loc[erid].values))[0, 1],
          "val AUC", round(roc_auc_score(y, blend(VA, W0)), 5))
    sys.exit()
ours()
base = blend(VA, W0); b0 = roc_auc_score(y, base); bf = folds(base)
print(f"his pool val {b0:.5f}  folds {np.round(bf, 5)}")
if cmd == "add":
    for k in VA:
        if k in W0:
            continue
        print(f"  {k:12s} alone {roc_auc_score(y, VA[k]):.5f} corr {np.corrcoef(VA[k], base)[0, 1]:.4f}", end="")
        for w in (2, 4, 8):
            ww = dict(W0, **{k: w}); p = blend(VA, ww); d = np.array(folds(p)) - bf
            print(f" | w{w} {roc_auc_score(y, p) - b0:+.5f} ({(d > 0).sum()}/4)", end="")
        print()
elif cmd == "cv":
    names = list(VA); M = np.column_stack([VA[k] for k in names])
    def greedy(m, steps=60):
        cnt = np.zeros(len(names)); s = np.zeros(m.sum())
        for _ in range(steps):
            best = max(range(len(names)), key=lambda j: roc_auc_score(y[m], s + M[m, j]))
            cnt[best] += 1; s += M[m, best]
        return cnt
    tot = []
    for f in range(4):
        cnt = greedy(fold != f); te = fold == f
        p = M[te] @ cnt; d = roc_auc_score(y[te], p) - bf[f]; tot.append(d)
        print(f"  fold {f}: held-out {d:+.5f}  weights", {names[j]: int(c) for j, c in enumerate(cnt) if c})
    print(f"CV greedy vs his weights: {np.mean(tot):+.5f} ({(np.array(tot) > 0).sum()}/4)")
    cnt = greedy(np.ones(len(y), bool)); print("full-val weights:", {names[j]: int(c) for j, c in enumerate(cnt) if c})
elif cmd == "write":
    ww = dict(W0)
    for a in sys.argv[3:]:
        k, w = a.split(":"); ww[k] = float(w)
    p = blend(VA, ww); print(f"val {roc_auc_score(y, p):.5f} ({roc_auc_score(y, p) - b0:+.5f}) folds {np.round(np.array(folds(p)) - bf, 5)}")
    out = f"submission_rg_{sys.argv[2]}.csv"
    pd.DataFrame({"rowid": erid, "predicted_probability": nrm(blend(EV, ww))}).to_csv(out, index=False)
    print("wrote", out, ww)
