#!/usr/bin/env python3
"""R75 (box3): feature-union GBDT, LAMBDARANK variant (per-event groups), on box1/box3/box5's K24 rows.

The leaderboard metric is GLOBAL AUC (almost all pairs are between events), so a pure ranker would be noise across events. This
arm trains lambdarank (or rank_xendcg, OBJ=) with init_score = logit(postU_pclick) (the house backbone column) and scores
init + f(x): the trees learn a within-event correction on top of a globally calibrated base. Early stopping on val GLOBAL AUC of
init + f (house practice: n* picked on val, finals at n* x 1.42).

Matrix = K24 cache (v_Xtr / v_Xva, 141) + every extra block given in BLOCKS (comma list of npz with Ftr / Ate [+ Rtr / Rte, asserted
== the cache rows when present]). Groups = consecutive runs of 10 rows (each run = one event at one training cutoff; asserted).
  BLOCKS=box/work/box3/g6x_val.npz,... SEED=1 NAME=r75r python box/box3_r75_rank.py val
  BLOCKS=<the _final versions> SEED=1 NAME=r75r NSTAR=<n*> python box/box3_r75_rank.py final
Out: box/work/r75/<NAME>_va_seed<S>.npy (val, v_Rva order) / <NAME>_ev_seed<S>.npy (final_Rev order), meta json.
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

t0 = time.time()
def log(*a): print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = sys.argv[1]; assert MODE in ("val", "final")
D = os.environ.get("DIR", "box/work/k24"); OUT = os.environ.get("OUT", "box/work/r75"); os.makedirs(OUT, exist_ok=True)
NAME = os.environ.get("NAME", "r75r"); SEED = int(os.environ.get("SEED", 1)); OBJ = os.environ.get("OBJ", "lambdarank")
BLOCKS = [b for b in os.environ.get("BLOCKS", "").split(",") if b]
pre, te = ("v_", "Xva") if MODE == "val" else ("final_", "Xev")
cols = open(f"{D}/{'v_' if MODE == 'val' else 'final_'}cols.txt").read().split()
Rtr = np.load(f"{D}/{pre}Rtr.npy"); Rte = np.load(f"{D}/{pre}Rva.npy" if MODE == "val" else f"{D}/final_Rev.npy")
ytr = np.load(f"{D}/{pre}ytr.npy").astype(np.float32)
Xs_tr, Xs_te, names = [np.load(f"{D}/{pre}Xtr.npy", mmap_mode="r")], [np.load(f"{D}/{pre}{te}.npy", mmap_mode="r")], list(cols)
assert Xs_tr[0].shape[1] == len(cols), (Xs_tr[0].shape, len(cols))
for b in BLOCKS:
    z = np.load(b, allow_pickle=False)
    if "Rtr" in z: assert np.array_equal(z["Rtr"], Rtr) and np.array_equal(z["Rte"], Rte), f"{b}: rows != cache rows"
    assert len(z["Ftr"]) == len(Rtr) and len(z["Ate"]) == len(Rte), b
    Xs_tr.append(z["Ftr"]); Xs_te.append(z["Ate"])
    nm = [str(x) for x in z["names"]] if "names" in z else [f"{os.path.basename(b)}_{j}" for j in range(z["Ftr"].shape[1])]
    names += [f"{os.path.basename(b).split('.')[0]}:{x}" for x in nm]
Xtr = np.hstack([np.asarray(x, np.float32) for x in Xs_tr]); Xte = np.hstack([np.asarray(x, np.float32) for x in Xs_te]); del Xs_tr, Xs_te
log(f"{MODE}: train {Xtr.shape}, test {Xte.shape}, blocks {len(BLOCKS)}")
T = np.load(f"{D}/train.npz"); E = np.load(f"{D}/eval.npz")
ev_tr = T["r_ev"][Rtr]
ch = np.flatnonzero(np.diff(ev_tr) != 0); gtr = np.diff(np.r_[0, ch + 1, len(ev_tr)]); assert (gtr == 10).all(), np.unique(gtr)
gte = np.full(len(Rte) // 10, 10); assert len(Rte) % 10 == 0
ev_te = (T["r_ev"] if MODE == "val" else E["r_ev"])[Rte]; assert (ev_te.reshape(-1, 10) == ev_te[::10, None]).all()
bb = cols.index("postU_pclick")
def logit(p): p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
itr, ite = logit(Xtr[:, bb]), logit(Xte[:, bb])
P = dict(objective=OBJ, num_leaves=int(os.environ.get("LEAVES", 255)), min_data_in_leaf=200, feature_fraction=0.3,
         learning_rate=float(os.environ.get("LR", 0.03)), lambda_l2=float(os.environ.get("L2", 10.0)), bagging_fraction=0.8, bagging_freq=1, seed=SEED, num_threads=int(os.environ.get("NT", 90)),
         verbose=-1, lambdarank_truncation_level=10, label_gain=[0, 1], metric="None")
dtr = lgb.Dataset(Xtr, ytr, group=gtr, init_score=itr, feature_name=[n.replace(":", "__").replace(" ", "_") for n in names], free_raw_data=True)
del Xtr
def wslate(y, s):
    Y, S = y.reshape(-1, 10), s.reshape(-1, 10); k = (Y.sum(1) > 0) & (Y.sum(1) < 10)
    r = S[k].argsort(1).argsort(1).astype(float); npos = Y[k].sum(1)
    return float(((r * Y[k]).sum(1) - npos * (npos - 1) / 2).sum() / (npos * (10 - npos)).sum())
if MODE == "val":
    yte = np.load(f"{D}/v_yva.npy").astype(np.float32)
    dva = lgb.Dataset(Xte, yte, group=gte, init_score=ite, reference=dtr)
    log(f"base (init only) global AUC {roc_auc_score(yte, ite):.5f}, within-slate {wslate(yte, ite):.5f}")
    hist = []
    def feval(preds, data):
        a = roc_auc_score(yte, preds); hist.append(a); return "gauc", a, True
    m = lgb.train(P, dtr, num_boost_round=int(os.environ.get("ROUNDS", 4000)), valid_sets=[dva], feval=feval,
                  callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(100)])
    n = m.best_iteration; p = ite + m.predict(Xte, num_iteration=n)
    log(f"VAL {NAME} seed {SEED} {OBJ}: n* {n}, global AUC {roc_auc_score(yte, p):.5f} (base {roc_auc_score(yte, ite):.5f}), "
        f"within-slate {wslate(yte, p):.5f} (base {wslate(yte, ite):.5f})")
    np.save(f"{OUT}/{NAME}_va_seed{SEED}.npy", p.astype(np.float32)); np.save(f"{OUT}/{NAME}_Rva.npy", Rte)
    json.dump(dict(n_star=n, obj=OBJ, seed=SEED, blocks=BLOCKS, ncols=len(names), auc=roc_auc_score(yte, p), curve=hist[::50]),
              open(f"{OUT}/{NAME}_seed{SEED}_val.json", "w"))
    imp = m.feature_importance("gain"); top = np.argsort(-imp)[:25]
    log("top gain: " + ", ".join(f"{names[j]} {imp[j] / imp.sum():.3f}" for j in top))
else:
    n = int(round(int(os.environ["NSTAR"]) * float(os.environ.get("NMULT", 1.42))))
    m = lgb.train(P, dtr, num_boost_round=n)
    p = ite + m.predict(Xte); np.save(f"{OUT}/{NAME}_ev_seed{SEED}.npy", p.astype(np.float32)); np.save(f"{OUT}/{NAME}_Rev.npy", Rte)
    log(f"FINAL {NAME} seed {SEED}: {n} rounds, {len(p):,} eval rows")
