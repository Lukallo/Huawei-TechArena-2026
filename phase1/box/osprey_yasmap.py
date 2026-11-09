#!/usr/bin/env python3
"""osprey (box6): map YASASHWI70/techarena_ctr model outputs (J15) to rowid-keyed CSVs for box/ext2fam.py, WITHOUT running their code.
Their pipeline/stack.py saves cache/models/<variant>_<cut>_<end>.npy = [row index, probability, components...] (rows = World row
indices), and for the full-data (submit) cut the file is <variant>_<CUTOFF>_0.npy, scoring evaluation.csv. World (ctr/world.py)
orders rows by event: r_event = concat(train row_event, eval row_event + E_train), order = argsort(r_event, kind="stable"); an
eval row at sorted index r is original eval position order[r] - n_train_rows, whose rowid is eval.npz["rowid"][pos]. This file
re-derives exactly that from their prepared cache arrays (train.npz / eval.npz are plain numpy data, read with allow_pickle=False).
  python box/osprey_yasmap.py CACHE_DIR MODEL.npy OUT.csv        -> rowid,predicted_probability (eval rows the file scores)
Self-check: their submission CSV (if given as a 4th arg) must contain the same rowids.
"""
import sys

import numpy as np
import pandas as pd

cache, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
tr = np.load(f"{cache}/train.npz", allow_pickle=False); ev = np.load(f"{cache}/eval.npz", allow_pickle=False)
Etr = len(tr["ev_ts"]); ntr = len(tr["row_item"])
r_event = np.concatenate([tr["row_event"].astype(np.int64), ev["row_event"].astype(np.int64) + Etr])
order = np.argsort(r_event, kind="stable")
M = np.load(model, allow_pickle=False)
idx = M[0].astype(np.int64); p = M[1].astype(np.float64)
pos = order[idx] - ntr
assert (pos >= 0).all(), f"{model}: {int((pos < 0).sum())} rows are train rows, not eval rows (not a submit-cut file?)"
rid = ev["rowid"][pos]
assert len(np.unique(rid)) == len(rid), "duplicate rowids"
df = pd.DataFrame({"rowid": rid, "predicted_probability": p})
if len(sys.argv) > 4:
    sub = pd.read_csv(sys.argv[4], usecols=["rowid"])
    miss = set(sub.rowid.astype(str)) ^ set(df.rowid.astype(str))
    assert not miss, f"rowid sets differ from {sys.argv[4]}: {len(miss)}"
df.to_csv(out, index=False)
print(f"{model}: {len(df):,} eval rows -> {out}; components in file: {M.shape[0] - 2}")
