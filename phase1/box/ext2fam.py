#!/usr/bin/env python3
"""Turn an outside pipeline's rowid-keyed predictions into gate files (box/gate.py).

  python box/ext2fam.py NAME VAL_PRED.csv [EVAL_PRED.csv] [--split data_v4] [--rowid-col rowid] [--score-col predicted_probability]
VAL_PRED: its predictions for data_v4/evaluation.csv (box/mksplit.py); EVAL_PRED: its predictions for the real
evaluation.csv (trained on the full train.csv). Writes data/box/NAME_va.npy + NAME_Rva.npy (pool va_rowidx order)
and data/box/NAME_ev.npy + NAME_Rev.npy (indices into eval rows), then prints the gate command.
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("val"); ap.add_argument("ev", nargs="?")
ap.add_argument("--split", default="data_v4"); ap.add_argument("--rowid-col", default="rowid")
ap.add_argument("--score-col", default="predicted_probability")
a = ap.parse_args()

vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
m = pd.read_csv(f"{a.split}/val_rowids.csv").set_index("rowid")["i"]
v = pd.read_csv(a.val, usecols=[a.rowid_col, a.score_col]).set_index(a.rowid_col)[a.score_col]
s = pd.Series(v.values, index=m.reindex(v.index).values).reindex(vri)
assert s.notna().all(), f"{a.val} misses {s.isna().sum()} pool val rows"
np.save(f"data/box/{a.name}_va.npy", s.values.astype(np.float64)); np.save(f"data/box/{a.name}_Rva.npy", vri)
print(f"val: {len(s):,} rows")
if a.ev:
    rid = np.load("data/eval.npz")["r_rowid"]
    e = pd.read_csv(a.ev, usecols=[a.rowid_col, a.score_col]).set_index(a.rowid_col)[a.score_col].reindex(rid)
    assert e.notna().all(), f"{a.ev} misses {e.isna().sum()} eval rows"
    np.save(f"data/box/{a.name}_ev.npy", e.values.astype(np.float64)); np.save(f"data/box/{a.name}_Rev.npy", np.arange(len(rid)))
    print(f"eval: {len(e):,} rows")
print(f"next: python box/gate.py gate --name {a.name} --val data/box/{a.name}_va.npy --val-rows data/box/{a.name}_Rva.npy")
