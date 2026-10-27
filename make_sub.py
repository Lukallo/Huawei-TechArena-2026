#!/usr/bin/env python3
"""Turn a per-row eval prediction file (rowid, logp) into a submission CSV, with the format checks the site needs.

  python make_sub.py data/cn_ev_final_ft.npz submission_choicenet_ft.csv
"""
import csv
import sys

import numpy as np

z = np.load(sys.argv[1]); rowid, p = z["rowid"], np.exp(z["logp"].astype(np.float64))
ev = np.load("data/eval.npz")["r_rowid"]
assert len(rowid) == len(ev) == 529390 and len(np.unique(rowid)) == len(rowid) and set(rowid) == set(ev)
assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["rowid", "predicted_probability"])
    for r, v in zip(rowid, p):
        w.writerow([r, f"{v:.6g}"])
print(f"wrote {sys.argv[2]}: {len(p):,} rows, mean {p.mean():.4f}")
