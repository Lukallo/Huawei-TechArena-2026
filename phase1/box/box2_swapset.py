#!/usr/bin/env python3
"""box2: build a val-only swap set from a base kept json. usage: box2_swapset.py BASE.json OUT.json old=new [old=new ...]
Each new member's val/Rva come from ../combo_in/<new>_{va,Rva}.npy; its ev is the replaced member's (inert placeholder:
val-only check, the CSV it implies is invalid). Asserts row counts and full pool-row coverage."""
import json, sys, numpy as np
C = "/home/dcvetkovic/work/perftest/combo_in"
base, out, pairs = sys.argv[1], sys.argv[2], [a.split("=") for a in sys.argv[3:]]
k = json.load(open(base)); vri = set(np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"].tolist()); res = []
swap = dict(pairs)
for f in k:
    if f["name"] in swap:
        n = swap[f["name"]]; va = np.load(f"{C}/{n}_va.npy").ravel(); rv = np.load(f"{C}/{n}_Rva.npy")
        assert len(va) == len(rv) and not (vri - set(rv.tolist())), n
        res.append({"name": n, "val": f"{C}/{n}_va.npy", "val_rows": f"{C}/{n}_Rva.npy", "ev": f["ev"], "ev_rows": f["ev_rows"],
                    "w": f["w"], "note": f"VAL-ONLY swap for {f['name']}"}); print(f"{f['name']} -> {n}")
    else:
        res.append(f)
missing = set(swap) - {f["name"] for f in k}; assert not missing, missing
json.dump(res, open(out, "w"), indent=1); print(len(res), "members")
