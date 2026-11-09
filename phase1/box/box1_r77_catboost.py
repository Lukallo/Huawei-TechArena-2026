#!/usr/bin/env python3
"""box1 R77 (Marsellus round 4): CatBoost on the FEATURE UNION of box1's K24 R25 lineage: cache X (140) + J26 arm-a branch inputs
(expo 51 + G6 35 + L14 b0 70) + R55 drift (5) + R58 cold (6) = 307 cols, rows = box/work/i2c_r25gb1 {v_Rtr, v_Rva} (all blocks asserted equal).
MODE=val: train on the val cache's training blocks, iterations chosen on val (house convention, as family.py's n*), write pva + n*.
MODE=final: train on the final cache's training blocks with n* x 1.42 from the val run, write ev.
  MODE=val SEED=0 OUT=box/work/r77 python box/box1_r77_catboost.py
"""
import os, json, time, numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = os.environ.get("MODE", "val"); SEED = int(os.environ.get("SEED", 0)); OUT = os.environ.get("OUT", "box/work/r77"); os.makedirs(OUT, exist_ok=True)
C = "box/work/i2c_r25gb1"; W = "box/work/r25j26"
if MODE == "val":
    Xtr, Xte = np.load(f"{C}/v_Xtr.npy", mmap_mode="r"), np.load(f"{C}/v_Xva.npy", mmap_mode="r"); ytr = np.load(f"{C}/v_ytr.npy"); yte = np.load(f"{C}/v_yva.npy")
    A, B = np.load(f"{W}/mx_a_tr.npy"), np.load(f"{W}/mx_a_va.npy"); dz, cz = np.load("box/work/r55/drift_val.npz"), np.load("box/work/r58/cold_val.npz")
else:
    Xtr, Xte = np.load(f"{C}/final_Xtr.npy", mmap_mode="r"), np.load(f"{C}/final_Xev.npy", mmap_mode="r"); ytr = np.load(f"{C}/final_ytr.npy"); yte = None
    A, B = np.load(f"{W}/mx_a_ftr.npy"), np.load(f"{W}/mx_a_fev.npy"); dz, cz = np.load("box/work/r55/drift_final.npz"), np.load("box/work/r58/cold_final.npz")
tr = np.concatenate([np.asarray(Xtr, np.float32), A, dz["Ftr"], cz["Ftr"]], 1); te = np.concatenate([np.asarray(Xte, np.float32), B, dz["Ate"], cz["Ate"]], 1)
del A, B; say(f"{MODE}: train {tr.shape}, test {te.shape}, pos rate {ytr.mean():.4f}")
P = dict(loss_function="Logloss", depth=8, learning_rate=0.06, l2_leaf_reg=6, border_count=128, random_strength=1.0, bootstrap_type="Bernoulli",
         subsample=0.8, rsm=0.5, thread_count=int(os.environ.get("NT", 64)), random_seed=SEED, verbose=200, allow_writing_files=False)
if MODE == "val":
    m = CatBoostClassifier(iterations=int(os.environ.get("ITERS", 3000)), eval_metric="AUC", use_best_model=True, od_type="Iter", od_wait=200, **P)
    m.fit(Pool(tr, ytr), eval_set=Pool(te, yte))
    p = m.predict_proba(te)[:, 1]; n = m.get_best_iteration() + 1
    say(f"VAL R77 seed {SEED}: AUC {roc_auc_score(yte, p):.5f} at {n} iters")
    np.save(f"{OUT}/r77_va_seed{SEED}.npy", p); json.dump({"nstar": n}, open(f"{OUT}/r77_nstar_seed{SEED}.json", "w"))
else:
    n = json.load(open(f"{OUT}/r77_nstar_seed{SEED}.json"))["nstar"]; m = CatBoostClassifier(iterations=int(n * 1.42), **P); m.fit(Pool(tr, ytr))
    np.save(f"{OUT}/r77_ev_seed{SEED}.npy", m.predict_proba(te)[:, 1]); say(f"FINAL R77 seed {SEED}: {int(n * 1.42)} iters, ev saved")
