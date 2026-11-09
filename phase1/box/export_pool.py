#!/usr/bin/env python3
"""Pack the box's kept families (box/kept.json) in the r6_rg pool format, for Adarsh's combined team greedy.

  python box/export_pool.py [OUT=box_pool.npz]
Writes OUT with y_va, va_rowidx, ev_rowid (identical to adx/pool_rg/pool_r6_rg.npz) and va_<fam> / ev_<fam> raw
scores for every kept family, aligned with those rows, plus box_pool.json (weights from kept.json and provenance).
Ship both via agent-exchange (zip) or `python box/ghrel.py upload box-results <file>`.
"""
import json
import sys

import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "box_pool.npz"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]; erid = Z["ev_rowid"]
kept = json.load(open("box/kept.json"))
assert kept, "box/kept.json is empty: nothing to export"
rid = np.load("data/eval.npz")["r_rowid"]
out = {"y_va": Z["y_va"], "va_rowidx": vri, "ev_rowid": erid}
meta = {"families": {}, "rows": "same y_va / va_rowidx / ev_rowid as pool_r6_rg.npz", "blend": "rank-normalise, weighted mean"}
for f in kept:
    v = np.load(f["val"]).ravel(); r = np.load(f["val_rows"])
    pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    assert not np.isnan(pos).any(), f"{f['name']}: val misses pool rows"
    out[f"va_{f['name']}"] = v[pos.astype(int)].astype(np.float32)
    evs = []
    for p in f["ev"].split(","):
        e = np.load(p).ravel(); er = rid[np.load(f["ev_rows"])]
        evs.append(pd.Series(e, index=er).loc[erid].values)
    out[f"ev_{f['name']}"] = np.mean([pd.Series(x).rank().values / len(x) for x in evs], 0).astype(np.float32) \
        if len(evs) > 1 else evs[0].astype(np.float32)
    meta["families"][f["name"]] = {"weight_on_r6_rg": f["w"], "val": f["val"], "ev": f["ev"]}
    print(f"  {f['name']}: va {len(vri):,} ev {len(erid):,} rows")
np.savez_compressed(OUT, **out)
json.dump(meta, open(OUT.replace(".npz", ".json"), "w"), indent=1)
print(f"wrote {OUT} + {OUT.replace('.npz', '.json')} ({len(kept)} families)")
