#!/usr/bin/env python3
"""fable-B NP11 seed bag: rank-average the seeds per leg, write fableB_np11_{va,d6,ev}.npy (+ rows), print AUCs / md5s, optionally upload.
  SEEDS=0,1,2,3 UPLOAD=1 python box/fableB_np11_bag.py        (reads box/work/fableB/fableB_np11_{leg}_s{S}.npy)"""
import hashlib, os, subprocess, sys
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
W = "box/work/fableB"; SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3").split(",")]; UP = os.environ.get("UPLOAD", "0") == "1"
P = np.load("adx/pool_rg/pool_r6_rg.npz"); Y = {"va": P["y_va"].astype(int), "d6": np.load(f"{W}/box5_d6_y.npy").astype(int), "ev": None}
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()[:8]
for leg in ("va", "d6", "ev"):
    fs = [f"{W}/fableB_np11_{leg}_s{s}.npy" for s in SEEDS if os.path.exists(f"{W}/fableB_np11_{leg}_s{s}.npy")]
    if not fs: print(f"{leg}: no seed files yet"); continue
    X = np.column_stack([np.load(f).astype(np.float64) for f in fs]); bag = np.mean([rankdata(X[:, k]) / len(X) for k in range(X.shape[1])], 0).astype(np.float32)
    rows = np.load(f"{W}/fableB_np11_{leg}_rows.npy"); out = f"{W}/fableB_np11_{leg}.npy"; np.save(out, bag); rout = f"{W}/fableB_np11_{leg}_R.npy"; np.save(rout, rows)
    y = Y[leg]; per = " ".join(f"{AUC(y, X[:, k]):.5f}" for k in range(X.shape[1])) if y is not None else "-"
    print(f"{leg}: {len(fs)} seeds, per-seed AUC [{per}], bag AUC {AUC(y, bag):.5f}" if y is not None else f"{leg}: {len(fs)} seeds (no labels)",
          f"| {out} md5 {md5(out)} rows {len(bag):,} | rows file md5 {md5(rout)}", flush=True)
    if UP:
        for f in (out, rout): subprocess.run([sys.executable, "box/ghrel.py", "upload", "box-results-3", f], check=True)
