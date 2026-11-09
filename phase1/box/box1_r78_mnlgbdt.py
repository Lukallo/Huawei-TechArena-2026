#!/usr/bin/env python3
"""box1 R78: MNL-objective GBDT. LightGBM with a custom 11-way slate softmax: per event (10 contiguous rows), utilities f_j, outside
option fixed at 0: p_j = exp(f_j) / (1 + sum_k exp(f_k)); grad = p - y, hess = p (1 - p). Features = R77's 308-col union (R25 K24 cache
+ J26 arm-a inputs + R55 drift + R58 cold). Rounds chosen on val global AUC of p (house n* convention); final = n* x 1.42.
  MODE=val SEED=0 python box/box1_r78_mnlgbdt.py
"""
import os, json, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = os.environ.get("MODE", "val"); SEED = int(os.environ.get("SEED", 0)); OUT = "box/work/r78"; os.makedirs(OUT, exist_ok=True)
C, W = "box/work/i2c_r25gb1", "box/work/r25j26"
if MODE == "val":
    Xtr, Xte = np.load(f"{C}/v_Xtr.npy", mmap_mode="r"), np.load(f"{C}/v_Xva.npy", mmap_mode="r"); ytr = np.load(f"{C}/v_ytr.npy"); yte = np.load(f"{C}/v_yva.npy")
    A, B = np.load(f"{W}/mx_a_tr.npy"), np.load(f"{W}/mx_a_va.npy"); dz, cz = np.load("box/work/r55/drift_val.npz"), np.load("box/work/r58/cold_val.npz")
else:
    Xtr, Xte = np.load(f"{C}/final_Xtr.npy", mmap_mode="r"), np.load(f"{C}/final_Xev.npy", mmap_mode="r"); ytr = np.load(f"{C}/final_ytr.npy"); yte = None
    A, B = np.load(f"{W}/mx_a_ftr.npy"), np.load(f"{W}/mx_a_fev.npy"); dz, cz = np.load("box/work/r55/drift_final.npz"), np.load("box/work/r58/cold_final.npz")
tr = np.concatenate([np.asarray(Xtr, np.float32), A, dz["Ftr"], cz["Ftr"]], 1); te = np.concatenate([np.asarray(Xte, np.float32), B, dz["Ate"], cz["Ate"]], 1); del A, B
ytr = ytr.astype(np.float64); assert len(tr) % 10 == 0 and len(te) % 10 == 0
say(f"{MODE}: train {tr.shape}, test {te.shape}")
F0 = -1.77
def slate_p(f):
    z = f.reshape(-1, 10); m = np.maximum(z.max(1, keepdims=True), 0.0); e = np.exp(z - m)
    return (e / (np.exp(-m) + e.sum(1, keepdims=True))).ravel()
def fobj(preds, ds):
    p = slate_p(preds); return p - ytr, np.maximum(p * (1 - p), 1e-6)
P = dict(objective=fobj, learning_rate=0.05, num_leaves=255, min_data_in_leaf=200, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
         lambda_l2=10.0, max_bin=127, num_threads=int(os.environ.get("NT", 80)), seed=SEED, verbose=-1)
dtr = lgb.Dataset(tr, label=ytr, init_score=np.full(len(tr), F0), free_raw_data=False)
if MODE == "val":
    dte = lgb.Dataset(te, label=yte, init_score=np.full(len(te), F0), reference=dtr)
    best = [0.0, 0]
    def feval(preds, ds):
        a = roc_auc_score(yte, slate_p(preds)); return "gauc", a, True
    bst = lgb.train(P, dtr, num_boost_round=int(os.environ.get("ROUNDS", 3000)), valid_sets=[dte], feval=feval,
                    callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(100)])
    n = bst.best_iteration; p = slate_p(bst.predict(te, num_iteration=n, raw_score=True) + F0)
    say(f"VAL R78 seed {SEED}: global AUC {roc_auc_score(yte, p):.5f} at {n} rounds")
    np.save(f"{OUT}/r78_va_seed{SEED}.npy", p); json.dump({"nstar": n}, open(f"{OUT}/r78_nstar_seed{SEED}.json", "w"))
else:
    n = json.load(open(f"{OUT}/r78_nstar_seed{SEED}.json"))["nstar"]; bst = lgb.train(P, dtr, num_boost_round=int(n * 1.42))
    np.save(f"{OUT}/r78_ev_seed{SEED}.npy", slate_p(bst.predict(te, raw_score=True) + F0)); say(f"FINAL R78 seed {SEED}: {int(n * 1.42)} rounds")
