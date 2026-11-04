#!/usr/bin/env python3
"""box4 R165 (Marsellus 08:06): NEW 11-way softmax-with-outside (conditional logit, outside option at 0) models on DIFFERENT inputs than
box5's R95 (rg frames): the K24 pipeline caches (141 feats) of DIR = box/work/k24 (k24 lineage) or box/work/f3pm24 (posterior-mean items).
Objective / params = box/box5_r95_clogit.py verbatim (slate_p, grad p - y, hess p(1-p) floored 1e-4; rg_params base, bagging off, lr 0.05,
63 leaves, min_data 300, l2 10, boost_from_average off).
  STAGE=val : train v_Xtr (frames < C4), early stop on v_Xva (AUC every 50, max NMAX) -> n*; also writes the d6 read: train d6_Xtr (all
              events < C6, asserted) for n* rounds, predict d6_Xva (== box5_d6_rows, asserted)
  STAGE=final: train final_Xtr for n* x 1.42, predict final_Xev (eval.npz order)
Outputs in OUT: {NAME}_va.npy (pool va_rowidx order), {NAME}_d6.npy (box5_d6_rows order), {NAME}_ev.npy (eval.npz order), {NAME}_nstar.json
  DIR=box/work/k24 TAG=k24 SEED=0 STAGE=val python box/box4_r165_clogit.py
"""
import json
import os
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
DIR, TAG, SEED, STAGE = os.environ["DIR"], os.environ["TAG"], int(os.environ.get("SEED", 0)), os.environ.get("STAGE", "val")
OUT = "box/work/r165"; os.makedirs(OUT, exist_ok=True); NAME = f"box4_r165cl_{TAG}_s{SEED}"
T = np.load("data/train.npz"); rev, ets = T["r_ev"], T["e_ts"]; C6 = 1737849600


def slate_p(f):
    z = f.reshape(-1, 10); m = np.maximum(z.max(1, keepdims=True), 0.0); e = np.exp(z - m)
    return (e / (np.exp(-m) + e.sum(1, keepdims=True))).ravel()


def params(y):
    def fobj(preds, ds):
        p = slate_p(preds); return p - y, np.maximum(p * (1 - p), 1e-4)
    P = json.load(open("box/rg_params.json")); P.pop("_rounds"); P.pop("_seed_keys", None); P.pop("objective")
    P.update(objective=fobj, num_threads=int(os.environ.get("NT", 16)), seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, verbose=-1,
             bagging_fraction=1.0, bagging_freq=0, learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, lambda_l2=10.0,
             min_sum_hessian_in_leaf=1e-3, boost_from_average=False)
    return P


def load(p, te):
    X = np.load(f"{DIR}/{p}Xtr.npy"); y = np.load(f"{DIR}/{p}ytr.npy").astype(np.float64); R = np.load(f"{DIR}/{p}Rtr.npy")
    ev = rev[R]; assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "train rows not in 10-row events"
    Xt = np.load(f"{DIR}/{p}X{te}.npy"); Rt = np.load(f"{DIR}/{p}R{te}.npy")
    return X.astype(np.float32), y, R, Xt.astype(np.float32), Rt


if STAGE == "val":
    X, y, R, Xv, Rv = load("v_", "va"); yv = np.load(f"{DIR}/v_yva.npy").astype(int)
    say(f"{NAME} val: train {X.shape} ({len(X) // 10:,} events), test {Xv.shape}")
    dtr = lgb.Dataset(X, label=y, free_raw_data=True); dte = lgb.Dataset(Xv, label=yv, reference=dtr); it = [0]
    def feval(preds, ds):
        it[0] += 1
        return ("gauc", 0.0, True) if it[0] % 50 else ("gauc", roc_auc_score(yv, slate_p(preds)), True)
    hist = {}; bst = lgb.train(params(y), dtr, int(os.environ.get("NMAX", 3000)), valid_sets=[dte], feval=feval, callbacks=[lgb.record_evaluation(hist)])
    cur = np.array(hist["valid_0"]["gauc"]); idx = np.arange(49, len(cur), 50); n = int(idx[np.argmax(cur[idx])] + 1)
    p = slate_p(bst.predict(Xv, num_iteration=n, raw_score=True)); say(f"VAL {NAME}: global AUC {roc_auc_score(yv, p):.5f} at n* {n}")
    Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]
    pos = {r: k for k, r in enumerate(Rv)}; idx_ = np.array([pos.get(r, -1) for r in vri]); miss = idx_ < 0
    q = p[np.maximum(idx_, 0)].copy(); q[miss] = np.median(p); assert miss.mean() < 5e-4 and (yv[idx_[~miss]] == Z["y_va"][~miss]).all()
    np.save(f"{OUT}/{NAME}_va.npy", q); json.dump({"nstar": n, "auc": float(roc_auc_score(yv, p))}, open(f"{OUT}/{NAME}_nstar.json", "w"))
    del X, dtr, bst
    # ---- d6 forward read (leak-safe, asserted)
    X6, y6t, R6, Xt6, Rt6 = load("d6_", "va"); d6 = np.load("../box4_r98/d6/box5_d6_rows.npy")
    assert (ets[rev[R6]] < C6).all(), "d6 training event at/after C6"; assert not (set(rev[R6].tolist()) & set(rev[d6].tolist())), "event overlap with box5_d6"
    assert np.array_equal(np.sort(Rt6), np.sort(d6)), "d6 test rows != box5_d6_rows"
    b6 = lgb.train(params(y6t), lgb.Dataset(X6, label=y6t), n); p6 = slate_p(b6.predict(Xt6, raw_score=True))
    pos6 = {r: k for k, r in enumerate(Rt6)}; q6 = p6[np.array([pos6[r] for r in d6])]
    y6 = np.load("../box4_r98/d6/box5_d6_y.npy").astype(int).ravel(); say(f"D6 {NAME}: AUC {roc_auc_score(y6, q6):.5f} ({n} rounds, train {len(X6):,} rows < C6)")
    np.save(f"{OUT}/{NAME}_d6.npy", q6)
elif STAGE == "d6fix":   # mia 07:44: d6 read at a PRE-DECLARED round count (ND, default 1000), independent of the val-picked n*
    nd = int(os.environ.get("ND", 1000)); X6, y6t, R6, Xt6, Rt6 = load("d6_", "va"); d6 = np.load("../box4_r98/d6/box5_d6_rows.npy")
    assert (ets[rev[R6]] < C6).all() and not (set(rev[R6].tolist()) & set(rev[d6].tolist())) and np.array_equal(np.sort(Rt6), np.sort(d6))
    b6 = lgb.train(params(y6t), lgb.Dataset(X6, label=y6t), nd); p6 = slate_p(b6.predict(Xt6, raw_score=True))
    pos6 = {r: k for k, r in enumerate(Rt6)}; q6 = p6[np.array([pos6[r] for r in d6])]
    y6 = np.load("../box4_r98/d6/box5_d6_y.npy").astype(int).ravel(); say(f"D6FIX {NAME}: AUC {roc_auc_score(y6, q6):.5f} ({nd} rounds, pre-declared)")
    np.save(f"{OUT}/{NAME}_d6fix{nd}.npy", q6)
else:
    n = int(round(json.load(open(f"{OUT}/{NAME}_nstar.json"))["nstar"] * 1.42))
    X, y, R, Xe, Re = load("final_", "ev"); bst = lgb.train(params(y), lgb.Dataset(X, label=y), n); p = slate_p(bst.predict(Xe, raw_score=True))
    E = np.load("data/eval.npz"); assert len(Re) == len(E["r_rowid"]) and len(np.unique(Re)) == len(Re)
    q = np.empty(len(Re)); q[Re] = p; np.save(f"{OUT}/{NAME}_ev.npy", q); say(f"FINAL {NAME}: {n} rounds")
print("R165_DONE", flush=True)
