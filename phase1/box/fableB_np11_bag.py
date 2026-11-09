#!/usr/bin/env python3
"""fable-B NP11 seed bag: rank-average the seeds per leg, write fableB_np11_{va,d6,ev}.npy (+ rows), print AUCs / md5s, optionally upload.
  SEEDS=0,1,2,3 [TAG=fableB_np11pt] UPLOAD=1 python box/fableB_np11_bag.py   (reads box/work/fableB/{TAG}_{leg}_s{S}.npy; also bags {TAG}_{leg}_s{S}_pre.npy if present)"""
import hashlib, json, os, subprocess, sys
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
W = "box/work/fableB"; TAG = os.environ.get("TAG", "fableB_np11"); SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3").split(",")]; UP = os.environ.get("UPLOAD", "0") == "1"
DATA = os.environ.get("DATA", "data"); TC = np.load(f"{DATA}/train.npz")["r_click"]
yrows = lambda leg: TC[np.load(f"{W}/{TAG}_{leg}_rows.npy")].astype(int) if os.path.exists(f"{W}/{TAG}_{leg}_rows.npy") else None   # labels from train.npz at the member's own rows
Y = {"va": yrows("va"), "d6": yrows("d6"), "ev": None}
if os.path.exists("adx/pool_rg/pool_r6_rg.npz") and Y["va"] is not None: assert np.array_equal(Y["va"], np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int)), "va rows != pool va_rowidx"
if os.path.exists(f"{W}/box5_d6_y.npy") and Y["d6"] is not None: assert np.array_equal(Y["d6"], np.load(f"{W}/box5_d6_y.npy").astype(int)), "d6 labels != box5_d6_y"
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()[:8]
for leg, suf in [(l, sf) for l in ("va", "d6", "ev") for sf in ("", "_pre")]:
    fs = [f"{W}/{TAG}_{leg}_s{s}{suf}.npy" for s in SEEDS if os.path.exists(f"{W}/{TAG}_{leg}_s{s}{suf}.npy")]
    if TAG.endswith("pt"):   # mia 13:55: an R172 arm seed must carry a pretraining record in its json (guards against a control uploaded under the pt name)
        for f in fs:
            jf = f.replace(suf + ".npy", ".json") if suf else f.replace(".npy", ".json"); J = json.load(open(jf)) if os.path.exists(jf) else {}
            assert J.get("n_pretrain_events", 0) > 0 and J.get("epochs_pre", 0) > 0, f"{f}: no pretraining record in {jf}"
    if suf and not fs: continue
    if not fs: print(f"{leg}: no seed files yet"); continue
    X = np.column_stack([np.load(f).astype(np.float64) for f in fs]); bag = np.mean([rankdata(X[:, k]) / len(X) for k in range(X.shape[1])], 0).astype(np.float32)
    rows = np.load(f"{W}/{TAG}_{leg}_rows.npy"); out = f"{W}/{TAG}_{leg}{suf}.npy"; np.save(out, bag); rout = f"{W}/{TAG}_{leg}_R.npy"; np.save(rout, rows)
    y = Y[leg]; per = " ".join(f"{AUC(y, X[:, k]):.5f}" for k in range(X.shape[1])) if y is not None else "-"
    print(f"{leg}: {len(fs)} seeds, per-seed AUC [{per}], bag AUC {AUC(y, bag):.5f}" if y is not None else f"{leg}: {len(fs)} seeds (no labels)",
          f"| {out} md5 {md5(out)} rows {len(bag):,} | rows file md5 {md5(rout)}", flush=True)
    if UP:
        for f in (out, rout): subprocess.run([sys.executable, "box/ghrel.py", "upload", "box-results-3", f], check=True)
