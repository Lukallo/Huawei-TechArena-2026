#!/usr/bin/env python3
"""GRID C on lineage CACHES (box5): R95's 11-way softmax LightGBM (box/box5_r95_clogit.py objective / 21:31 settings, LEAVES / MINDATA env)
trained on a fam2 lineage cache instead of the rg frames. Frames: FEAT=cache (DIR's v_Xtr / v_Xva) or FEAT=j26 (cache + DIR's J26 arm-a
MNL inputs mx_a_{tr,va}: expo + G6 + L14 b0; box5 has them for K16 at box/work/box5_j26k16, built on box/work/k16's rows).
Rows are 10-row event runs (asserted); val rows = DIR's v_Rva (train rows) -> pool va_rowidx order. Saves p at n* and n*/2.
  FEAT=cache DIR=box/work/k24 SEED=0 LEAVES=31 MINDATA=500 OUT=box/work/box5_gridC/k24cache_l31_m500 python box/box5_clogit_cache.py
"""
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
FEAT, DIR, OUT, SEED = os.environ.get("FEAT", "cache"), os.environ["DIR"], os.environ["OUT"], int(os.environ.get("SEED", 0)); os.makedirs(OUT, exist_ok=True)
NAME = f"box5_r95clogit_s{SEED}"; T = np.load("data/train.npz")
Rtr, Rva = np.load(f"{DIR}/v_Rtr.npy"), np.load(f"{DIR}/v_Rva.npy")
for R in (Rtr, Rva):
    ev = T["r_ev"][R]; assert len(R) % 10 == 0 and (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "not 10-row event runs"
X = np.asarray(np.load(f"{DIR}/v_Xtr.npy", mmap_mode="r"), dtype=np.float32); XT = np.load(f"{DIR}/v_Xva.npy").astype(np.float32)
if FEAT == "j26":
    J = os.environ.get("J26", "box/work/box5_j26k16"); X = np.hstack([X, np.load(f"{J}/mx_a_tr.npy")]); XT = np.hstack([XT, np.load(f"{J}/mx_a_va.npy")])
y = np.load(f"{DIR}/v_ytr.npy").astype(np.float64); yte = np.load(f"{DIR}/v_yva.npy").astype(int)
say(f"{FEAT} {DIR}: train {X.shape}, test {XT.shape}")


def slate_p(f):
    z = f.reshape(-1, 10); m = np.maximum(z.max(1, keepdims=True), 0.0); e = np.exp(z - m)
    return (e / (np.exp(-m) + e.sum(1, keepdims=True))).ravel()


def fobj(preds, ds):
    p = slate_p(preds); return p - y, np.maximum(p * (1 - p), 1e-4)


P = json.load(open("box/rg_params.json")); P.pop("_rounds"); P.pop("_seed_keys", None); P.pop("objective")
P.update(objective=fobj, num_threads=int(os.environ.get("NT", 16)), seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, verbose=-1,
         bagging_fraction=1.0, bagging_freq=0, learning_rate=0.05, num_leaves=int(os.environ.get("LEAVES", 63)),
         min_data_in_leaf=int(os.environ.get("MINDATA", 300)), lambda_l2=10.0, min_sum_hessian_in_leaf=1e-3, boost_from_average=False)
dtr = lgb.Dataset(X, label=y, init_score=np.zeros(len(X)), free_raw_data=True); dte = lgb.Dataset(XT, label=yte, init_score=np.zeros(len(XT)), reference=dtr)
it = [0]; hist = {}


def feval(preds, ds):
    it[0] += 1
    return ("gauc", roc_auc_score(yte, slate_p(preds)), True) if it[0] % 50 == 0 else ("gauc", 0.0, True)


bst = lgb.train(P, dtr, int(os.environ.get("NMAX", 600)), valid_sets=[dte], feval=feval, callbacks=[lgb.record_evaluation(hist)])
cv = np.array(hist["valid_0"]["gauc"]); idx = np.arange(49, len(cv), 50); n = int(idx[np.argmax(cv[idx])] + 1); nh = max(50, int(round(n / 2 / 50)) * 50)
p = slate_p(bst.predict(XT, num_iteration=n, raw_score=True)); ph = slate_p(bst.predict(XT, num_iteration=nh, raw_score=True))
say(f"VAL R95 seed {SEED}: global AUC {roc_auc_score(yte, p):.5f} at n* {n}; at n*/2 ({nh}) {roc_auc_score(yte, ph):.5f}")
vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; pos = pd.Series(np.arange(len(Rva)), index=Rva).reindex(vri).values
assert not np.isnan(pos).any(), "cache val rows do not cover the pool val rows"; pos = pos.astype(int)
np.save(f"{OUT}/{NAME}_va.npy", p[pos]); np.save(f"{OUT}/{NAME}_half_va.npy", ph[pos]); np.save(f"{OUT}/{NAME}_Rva.npy", vri)
json.dump({"nstar": n, "nhalf": nh, "auc": float(roc_auc_score(yte, p))}, open(f"{OUT}/{NAME}_nstar.json", "w"))
