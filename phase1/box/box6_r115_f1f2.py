#!/usr/bin/env python3
"""box6 R115 F1/F2: 11-way softmax (outside option) LightGBM on the K24 cache, two restricted frames.

F1 = counts + recency only (no CTR/popularity block, no taste vectors, no exposure, no slate aggregates).
F2 = the exposure-sampler block only (expo_val.npz's 51 ex*/exd*/g_* columns = exposure + G6 + slate composition).

Same objective as R95/R78: per 10-row event, p_j = exp(f_j)/(1+sum exp(f_k)), outside 0; score = p.
MODE=val: NMAX rounds, val global AUC of p every 50, n* = best; write the pool-order val file for the gate.
MODE=final: n* x 1.42 on the final cache (only after a gate pass).

  ARM=F1 SEED=0 MODE=val NT=24 python box/box6_r115_f1f2.py
"""
import glob
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
ARM = os.environ["ARM"]; SEED = int(os.environ.get("SEED", 0)); MODE = os.environ.get("MODE", "val")
OUT = os.environ.get("OUT", "box/work/box6_r115"); os.makedirs(OUT, exist_ok=True)
C = "box/work/k24"
F1 = ["hrs_since_cut", "i_imp", "i_clk", "u_imp", "u_clk", "ui_imp", "ui_clk", "i_nusers",
      "u_since_last_imp_h", "i_lc_all", "i_lc_7d", "i_lc_1d", "i_lc_6h", "i_lc_trend", "u_lc_all", "ui_lc",
      "h_len", "h_since_last_h", "h_n_1d", "h_span_h", "h_uniq_ratio", "in_hist_cnt", "in_hist_rank",
      "in_hist_age_h", "is_last_clicked", "tr_last", "tr_sum5", "tr_rev5", "h_same_tb_frac"]
if MODE == "val":
    if ARM == "F1":
        names = open(f"{C}/cols.txt").read().split(); idx = [names.index(n) for n in F1]
        Xtr = np.load(f"{C}/v_Xtr.npy", mmap_mode="r")[:, idx].astype(np.float32)
        Xte = np.load(f"{C}/v_Xva.npy", mmap_mode="r")[:, idx].astype(np.float32)
    elif ARM == "F2":
        z = np.load(f"{C}/expo_val.npz")
        Xtr, Xte = z["Ftr"].astype(np.float32), z["Ate"].astype(np.float32)
    else:
        raise SystemExit(ARM)
    ytr = np.load(f"{C}/v_ytr.npy").astype(np.float64); yte = np.load(f"{C}/v_yva.npy").astype(np.float64)
else:
    if ARM == "F1":
        names = open(f"{C}/cols.txt").read().split(); idx = [names.index(n) for n in F1]
        Xtr = np.load(f"{C}/final_Xtr.npy", mmap_mode="r")[:, idx].astype(np.float32)
        Xte = np.load(f"{C}/final_Xev.npy", mmap_mode="r")[:, idx].astype(np.float32)
    else:
        z = np.load(f"{C}/expo_final.npz")
        Xtr, Xte = z["Ftr"].astype(np.float32), z["Ate"].astype(np.float32)
    ytr = np.load(f"{C}/final_ytr.npy").astype(np.float64); yte = None
assert len(Xtr) % 10 == 0 and len(Xte) % 10 == 0
say(f"{ARM} {MODE} seed {SEED}: train {Xtr.shape}, test {Xte.shape}, click {ytr.mean():.4f}")


def slate_p(f):
    z = f.reshape(-1, 10); m = np.maximum(z.max(1, keepdims=True), 0.0); e = np.exp(z - m)
    return (e / (np.exp(-m) + e.sum(1, keepdims=True))).ravel()


def fobj(preds, ds):
    p = slate_p(preds); return p - ytr, np.maximum(p * (1 - p), 1e-4)


P = dict(objective=fobj, learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.8,
         bagging_fraction=1.0, bagging_freq=0, lambda_l2=10.0, min_sum_hessian_in_leaf=1e-3,
         boost_from_average=False, num_threads=int(os.environ.get("NT", 24)), seed=SEED, verbose=-1)
dtr = lgb.Dataset(Xtr, label=ytr, init_score=np.zeros(len(Xtr)), free_raw_data=True)
if MODE == "val":
    dte = lgb.Dataset(Xte, label=yte, init_score=np.zeros(len(Xte)), reference=dtr)
    it = [0]
    def feval(preds, ds):
        it[0] += 1
        if it[0] % 50:
            return "gauc", 0.0, True
        return "gauc", roc_auc_score(yte, slate_p(preds)), True
    hist = {}
    bst = lgb.train(P, dtr, int(os.environ.get("NMAX", 2500)), valid_sets=[dte], feval=feval,
                    callbacks=[lgb.record_evaluation(hist)])
    curve = np.array(hist["valid_0"]["gauc"]); k = np.arange(49, len(curve), 50)
    n = int(k[np.argmax(curve[k])] + 1)
    p = slate_p(bst.predict(Xte, num_iteration=n, raw_score=True))
    say(f"VAL {ARM} seed {SEED}: AUC {roc_auc_score(yte, p):.5f} at n* {n}; curve " +
        " ".join(f"{i+1}:{curve[i]:.5f}" for i in k[::4]))
    P0 = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = P0["va_rowidx"]
    r = np.load(f"{C}/v_Rva.npy"); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    assert not np.isnan(pos).any(), "v_Rva misses pool rows"
    q = p[pos.astype(int)]
    np.save(f"{OUT}/box6_r115_{ARM.lower()}_s{SEED}_va.npy", q.astype(np.float32))
    json.dump({"nstar": n, "auc": float(roc_auc_score(yte, p))}, open(f"{OUT}/box6_r115_{ARM.lower()}_s{SEED}.json", "w"))
    say(f"wrote {OUT}/box6_r115_{ARM.lower()}_s{SEED}_va.npy ({len(q):,} pool rows)")
else:
    n = json.load(open(f"{OUT}/box6_r115_{ARM.lower()}_s{SEED}.json"))["nstar"]
    bst = lgb.train(P, dtr, int(n * 1.42))
    p = slate_p(bst.predict(Xte, raw_score=True))
    Rev = np.load(f"{C}/final_Rev.npy"); q = p[Rev]
    np.save(f"{OUT}/box6_r115_{ARM.lower()}_s{SEED}_ev.npy", q.astype(np.float32))
    np.save(f"{OUT}/box6_r115_{ARM.lower()}_s{SEED}_Rev.npy", np.arange(len(q), dtype=np.int64))
    say(f"FINAL {ARM} seed {SEED}: {int(n*1.42)} rounds, {len(q):,} eval rows")
say("DONE")
