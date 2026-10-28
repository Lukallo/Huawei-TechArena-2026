#!/usr/bin/env python3
"""Check a teammate's prediction files before they go into a greedy.py recipe.

  python intake.py <dir>      # dir = an unzipped agent-exchange payload, in its own data/ layout

Row orders: their final_Rev.npy / s4_Rva.npy (if shipped) must equal ours, or their files are not mixed.
Each .npy is classed by length (eval 529,390 aligned with final_Rev; val 479,280 aligned with s4_Rva) and reported with
its val AUC (val files) or its rank correlation with our v94 (eval files).
"""
import glob
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

DATA = os.environ.get("DATA_DIR", "data")
src = sys.argv[1]
ours = {"final_Rev.npy": np.load(f"{DATA}/final_Rev.npy"), "s4_Rva.npy": np.load(f"{DATA}/s4_Rva.npy"),
        "s4_yva.npy": np.load(f"{DATA}/s4_yva.npy")}
ok = True
for name, ref in ours.items():
    fs = glob.glob(f"{src}/**/{name}", recursive=True)
    if not fs:
        print(f"  {name}: not shipped (alignment unchecked)")
        continue
    same = np.array_equal(np.load(fs[0]), ref)
    ok &= same
    print(f"  {name}: {'matches ours' if same else 'DIFFERS from ours'}")
y = ours["s4_yva.npy"]; n_ev, n_va = len(ours["final_Rev.npy"]), len(y)
import pandas as pd
rowid = np.load(f"{DATA}/eval.npz")["r_rowid"][ours["final_Rev.npy"]]
v94 = pd.read_csv("submission_v94_sfk20k24_lwk14_mnl.csv").set_index("rowid").iloc[:, 0].loc[rowid].values
for f in sorted(glob.glob(f"{src}/**/*.npy", recursive=True)):
    b = os.path.basename(f)
    if b in ours:
        continue
    p = np.load(f).ravel()
    if len(p) == n_va:
        print(f"  val  {os.path.relpath(f, src):55s} AUC {roc_auc_score(y, p):.5f}")
    elif len(p) == n_ev:
        print(f"  eval {os.path.relpath(f, src):55s} rank corr vs v94 {spearmanr(p, v94)[0]:.4f}")
    else:
        print(f"  ??   {os.path.relpath(f, src):55s} {len(p):,} rows")
print("row orders OK" if ok else "ROW ORDERS DIFFER: do not mix without re-alignment")
