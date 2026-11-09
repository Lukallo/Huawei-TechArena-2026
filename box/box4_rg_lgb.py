#!/usr/bin/env python3
"""box4 copy of box/box3_r93_rg.py (R93, box3) with PFX / OUT env knobs (round-6 frame variants: rgxg6cv_, rgxg6r9192v_).
R93 (box3): rg-lineage robustness. The rgxg6 LightGBM (Russ-YANG train_lgb.py T.PARAMS, fixed 1200 rounds) retrained on box1's
model-ready frames (box-results r84v_* val / r84s_* final: rowid, event, user, clicked + the 277 r7_rg_lgbx feature_cols), with
  ARM=repro   T.PARAMS, 1200 rounds (harness check: must reproduce box1_rgxg6_va ~0.8142 pool order)
  ARM=es      T.PARAMS, n* by early stopping on 10 % held-out TRAIN events (val untouched), refit on all train at n* x NMULT (1.11)
  ARM=l63     es + num_leaves 63
  ARM=l255f5  es + num_leaves 255, feature_fraction 0.5
Params: PARAMS_JSON (box1's T.PARAMS); seed / bagging_seed / feature_fraction_seed are overwritten per seed (as r7_rg_lgbx.py).
  ARM=es SEEDS=0,1,2 PARAMS_JSON=box/rg_params.json python box/box3_r93_rg.py val     -> box/work/r93/r93<arm>_va.npy (pool order, seed rank-avg)
  ARM=es SEEDS=0,1,2 NSTAR=<n*> python box/box3_r93_rg.py final                     -> box/work/r93/r93<arm>_ev.npy (eval-frame rowid order) + _ev_rowid
"""
import glob
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

t0 = time.time()
def log(*a): print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = sys.argv[1]; assert MODE in ("val", "final")
ARM = os.environ.get("ARM", "es"); SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
FR = os.environ.get("FRAMES", "box/work/r87/frames"); OUT = os.environ.get("OUT", "box/work/box4_rg"); os.makedirs(OUT, exist_ok=True)
PFXV, PFXF = os.environ.get("PFX", "r84v_"), os.environ.get("PFXF", "r84s_"); TAG = os.environ.get("TAG", "")
P0 = json.load(open(os.environ.get("PARAMS_JSON", "box/rg_params.json")))
NT = int(os.environ.get("NT", 90)); NMULT = float(os.environ.get("NMULT", 1.11))
pre, score = (PFXV, f"{PFXV}score_*_val_0.parquet") if MODE == "val" else (PFXF, f"{PFXF}score_*_eval_0.parquet")
META = ["rowid", "event", "user", "clicked"]
trs = sorted(glob.glob(f"{FR}/{pre}train_*.parquet")); scs = sorted(glob.glob(f"{FR}/{score}")); assert trs and len(scs) == 1, (trs, scs)
D = [pl.read_parquet(p) for p in trs]; cols = [c for c in D[0].columns if c not in META]; assert all([c for c in d.columns if c not in META] == cols for d in D)
ev = np.concatenate([d["event"].to_numpy().astype(np.int64) + (i << 32) for i, d in enumerate(D)])     # frame-unique event ids
ytr = np.concatenate([d["clicked"].to_numpy() for d in D]).astype(np.float32)
Xtr = np.concatenate([d.select(cols).to_numpy().astype(np.float32) for d in D]); del D
S = pl.read_parquet(scs[0]); rte = S["rowid"].to_numpy().astype(str); Xte = S.select(cols).to_numpy().astype(np.float32)
yte = S["clicked"].fill_null(0).to_numpy().astype(np.float32); del S
log(f"{MODE} {ARM}: train {Xtr.shape} ({len(np.unique(ev)):,} events), score {Xte.shape}, {len(cols)} cols")
P = dict(P0); P.update(num_threads=NT, verbose=-1)
if ARM == "l63": P["num_leaves"] = 63
if ARM == "l255f5": P.update(num_leaves=255, feature_fraction=0.5)
log("params:", {k: v for k, v in P.items() if k not in ("seed", "bagging_seed", "feature_fraction_seed")})
preds, nstars = [], []
for seed in SEEDS:
    p = {**P, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}
    if ARM == "repro":
        n = int(os.environ.get("ROUNDS", 1200))
    elif MODE == "final":
        n = int(round(int(os.environ["NSTAR"]) * NMULT))
    else:
        ue = np.unique(ev); ho = np.isin(ev, np.random.default_rng(100 + seed).choice(ue, len(ue) // 10, replace=False))
        m = lgb.train({**p, "metric": "auc"}, lgb.Dataset(Xtr[~ho], ytr[~ho]), 5000, valid_sets=[lgb.Dataset(Xtr[ho], ytr[ho])],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        nstars.append(m.best_iteration); n = int(round(m.best_iteration * NMULT))
        log(f"seed {seed}: held-out-train n* {m.best_iteration} (held-out AUC {m.best_score['valid_0'].get('auc', float('nan')):.5f}) -> refit {n}")
    m = lgb.train(p, lgb.Dataset(Xtr, ytr), n); pr = m.predict(Xte); preds.append(pr)
    log(f"seed {seed}: {n} rounds" + (f", frame val AUC {roc_auc_score(yte, pr):.5f}" if MODE == "val" else ""))
avg = np.mean([rankdata(x) / len(x) for x in preds], 0)
if MODE == "val":
    log(f"{len(SEEDS)}-seed frame val AUC {roc_auc_score(yte, avg):.5f}")
    PO = np.load("adx/pool_rg/pool_r6_rg.npz"); va = PO["va_rowidx"]
    rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy()
    pp = pl.DataFrame({"rowid": rid[va].astype(str)}).join(pl.DataFrame({"rowid": rte, "pred": avg}), on="rowid", how="left",
                                                           maintain_order="left")["pred"].to_numpy().astype(float)
    miss = np.isnan(pp); pp[miss] = np.nanmedian(pp)
    log(f"VAL r93{ARM}: pool AUC {roc_auc_score(PO['y_va'], pp):.5f} ({miss.sum()} filled); n* {nstars}")
    np.save(f"{OUT}/{TAG}r93{ARM}_va.npy", pp.astype(np.float32)); np.save(f"{OUT}/r93_Rva.npy", va)
    json.dump(dict(arm=ARM, seeds=SEEDS, nstars=nstars, params=P), open(f"{OUT}/{TAG}r93{ARM}_val.json", "w"), default=str)
else:
    np.save(f"{OUT}/{TAG}r93{ARM}_ev.npy", avg.astype(np.float32)); np.save(f"{OUT}/{TAG}r93_ev_rowid.npy", rte)
    log(f"FINAL r93{ARM}: {len(avg):,} eval rows")
