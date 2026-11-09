#!/usr/bin/env python3
"""R75 (box5): feature-union LightGBM on a fam2 lineage cache. One model per (CFG, SEED); STEP=bag combines them.

Columns: the cache frame (all of {pre}Xtr / Xva|Xev) + the family exposure block (DIR/expo_{mode}.npz: Q11 + Q23, as family.py builds
it) + FX (one npz in box3_g5_extra layout: Ftr, Ate, names, Rtr, Rte, mode; rows asserted = the cache rows). Backbone init_score =
logit(postU_pclick), as family.py. Params: binary, bagging 0.8/1, lambda_l2 10 + CFG (num_leaves / min_data_in_leaf /
feature_fraction / learning_rate).
  val:   early stopping on the val rows (AUC, patience ES), i.e. rounds picked on val exactly as family.py's n* grid
         -> W/val_<cfg>_s<seed>.npy (raw score at best iter), W/nstar_<cfg>_s<seed>.json
  final: rounds = mean over seeds of that cfg's val best iters x GROW (1.42, family.py) -> W/ev_<cfg>_s<seed>.npy
  STEP=bag MODE=val|final: rank average over every model file present -> W/<NAME>_{va,ev}.npy (+ Rva / Rev copies)
  STEP=model MODE=val CFG=l511 SEED=1 DIR=box/work/k24 FX=box/work/box5_r75/union_val.npz W=box/work/box5_r75/m N_THREADS=16 python box/box5_r75_union.py
"""
import json
import os
import time

import numpy as np

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
STEP = os.environ.get("STEP", "model"); MODE = os.environ["MODE"]; DIR = os.environ.get("DIR", "box/work/k24"); W = os.environ["W"]
os.makedirs(W, exist_ok=True)
CFGS = {"l255": dict(num_leaves=255, min_data_in_leaf=200, feature_fraction=0.3, learning_rate=0.03),
        "l511": dict(num_leaves=511, min_data_in_leaf=200, feature_fraction=0.3, learning_rate=0.03),
        "l63r": dict(num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.3, learning_rate=0.02, lambda_l2=50),
        "l127r": dict(num_leaves=127, min_data_in_leaf=2000, feature_fraction=0.2, learning_rate=0.02, lambda_l2=100)}
GROW = 1.42
pre = "v_" if MODE == "val" else "final_"
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))

if STEP == "bag":
    from scipy.stats import rankdata
    NAME = os.environ["NAME"]; tag = "val" if MODE == "val" else "ev"
    fs = sorted(f for f in os.listdir(W) if f.startswith(tag + "_") and f.endswith(".npy"))
    xs = [rankdata(np.load(f"{W}/{f}")) for f in fs]; p = sum(xs) / (len(xs) * len(xs[0]))
    c = np.corrcoef(xs) if len(xs) > 1 else np.ones((1, 1))
    out = f"{W}/{NAME}_{'va' if MODE == 'val' else 'ev'}.npy"; np.save(out, p)
    R = np.load(f"{DIR}/{'v_Rva' if MODE == 'val' else 'final_Rev'}.npy"); np.save(f"{W}/{NAME}_{'Rva' if MODE == 'val' else 'Rev'}.npy", R)
    msg = f"BAG {MODE}: {len(fs)} models {fs}, corr min {c[np.tril_indices(len(xs), -1)].min() if len(xs) > 1 else 1:.4f} -> {out}"
    if MODE == "val":
        from sklearn.metrics import roc_auc_score
        y = np.load(f"{DIR}/v_yva.npy"); msg += f"; bag AUC {roc_auc_score(y, p):.5f}; " + ", ".join(
            f"{f[4:-4]} {roc_auc_score(y, np.load(f'{W}/{f}')):.5f}" for f in fs)
    say(msg); raise SystemExit(0)

import lightgbm as lgb
from sklearn.metrics import roc_auc_score

CFG, SEED, NT = os.environ["CFG"], int(os.environ["SEED"]), int(os.environ.get("N_THREADS", 16))
ES, NMAX = int(os.environ.get("ES", 300)), int(os.environ.get("NMAX", 6000))
Rtr = np.load(f"{DIR}/{pre}Rtr.npy"); ytr = np.load(f"{DIR}/{pre}ytr.npy")
Rte = np.load(f"{DIR}/{'v_Rva' if MODE == 'val' else 'final_Rev'}.npy"); yte = np.load(f"{DIR}/v_yva.npy") if MODE == "val" else None
cols = open(f"{DIR}/{pre}cols.txt").read().split(); cb = cols.index("postU_pclick")
Xtr = np.load(f"{DIR}/{pre}Xtr.npy", mmap_mode="r"); Xte = np.load(f"{DIR}/{'v_Xva' if MODE == 'val' else 'final_Xev'}.npy")
ex = np.load(f"{DIR}/expo_{MODE}.npz"); assert len(ex["Ftr"]) == len(Rtr) and len(ex["Ate"]) == len(Rte), "expo rows"
fx = np.load(os.environ["FX"])
assert str(fx["mode"]) == MODE and np.array_equal(fx["Rtr"], Rtr) and np.array_equal(fx["Rte"], Rte), "FX rows != cache rows"
names = (cols + ([f"expo_{n}" for n in ex["names"]] if "names" in ex.files else [f"expo_{i}" for i in range(ex["Ftr"].shape[1])])) + [str(n) for n in fx["names"]]
F = np.empty((len(Rtr), len(names)), np.float32); nc = len(cols)
for s in range(0, len(Rtr), 500000):
    F[s:s + 500000, :nc] = Xtr[s:s + 500000]
F[:, nc:nc + ex["Ftr"].shape[1]] = ex["Ftr"]; F[:, nc + ex["Ftr"].shape[1]:] = fx["Ftr"]
FT = np.hstack([Xte.astype(np.float32), ex["Ate"].astype(np.float32), fx["Ate"].astype(np.float32)])
init_tr = logit(F[:, cb].astype(np.float64)); init_te = logit(FT[:, cb].astype(np.float64))
import re
DROPRE = os.environ.get("DROPRE", "")      # R85b: drop columns whose (block-prefixed) name matches; NOINIT=1 no backbone init
if int(os.environ.get("NOEXPO", 0)):
    DROPRE = "|".join(x for x in (DROPRE, "^expo_") if x)
if DROPRE:
    kc = np.array([j for j, n in enumerate(names) if not re.search(DROPRE, n)])
    say(f"DROPRE {DROPRE!r}: keep {len(kc)} of {len(names)}: {[names[j] for j in kc]}")
    F = F[:, kc]; FT = FT[:, kc]; names = [names[j] for j in kc]; nc = sum(1 for j in kc if j < nc)
if int(os.environ.get("NOINIT", 0)):
    init_tr = np.zeros(len(F)); init_te = np.zeros(len(FT))
say(f"{MODE} {CFG} s{SEED}: train {F.shape}, test {FT.shape} (cache {nc} + expo {ex['Ftr'].shape[1]} + FX {fx['Ftr'].shape[1]})")
prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=NT, seed=SEED, max_bin=255)
prm.update(CFGS[CFG])
dtr = lgb.Dataset(F, ytr, init_score=init_tr, feature_name=[f"f{i}" for i in range(len(names))], free_raw_data=True)
if MODE == "val":
    dva = lgb.Dataset(FT, yte, init_score=init_te, reference=dtr)
    ev = {}
    mdl = lgb.train({**prm, "metric": "auc"}, dtr, NMAX, valid_sets=[dva], valid_names=["val"],
                    callbacks=[lgb.early_stopping(ES, verbose=False), lgb.log_evaluation(250), lgb.record_evaluation(ev)])
    bi = mdl.best_iteration; p = mdl.predict(FT, raw_score=True, num_iteration=bi) + init_te
    np.save(f"{W}/val_{CFG}_s{SEED}.npy", p.astype(np.float32))
    json.dump({"best_iter": bi, "auc": float(roc_auc_score(yte, p))}, open(f"{W}/nstar_{CFG}_s{SEED}.json", "w"))
    imp = mdl.feature_importance("gain"); top = np.argsort(-imp)[:15]
    say(f"VAL {CFG} s{SEED}: best iter {bi}, AUC {roc_auc_score(yte, p):.5f}; top gain " + ", ".join(names[i] for i in top))
    say("top gain share " + ", ".join(f"{names[i]} {imp[i] / imp.sum():.4f}" for i in np.argsort(-imp)[:25]))
else:
    VW = os.environ.get("VW", W)
    its = [json.load(open(f"{VW}/{f}"))["best_iter"] for f in os.listdir(VW) if f.startswith(f"nstar_{CFG}_s")]
    n = int(round(np.mean(its) * GROW)); say(f"final {CFG} s{SEED}: {n} rounds (val best iters {its} x {GROW})")
    mdl = lgb.train(prm, dtr, n); p = mdl.predict(FT, raw_score=True) + init_te
    assert np.isfinite(p).all(); np.save(f"{W}/ev_{CFG}_s{SEED}.npy", p.astype(np.float32)); say(f"FINAL {CFG} s{SEED} done")
