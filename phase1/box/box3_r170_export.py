#!/usr/bin/env python3
"""R170 shared inputs for the 2nd harness (vincent 10:56, mia 10:58): the exact matrices box3_r170_gate.py fits on.
  X_c4: 479,090 x 29 float32, pool va_rowidx order, columns in manifest order = gate.py's pool('va') with the R170 kept json
        (each member mapped by its own row file and rank-normalised over the pool val rows, as the gate uses it)
  X_c3: 349,120 x 29 float32, box3_c3_rows (a75a00e6) order = each member's C3 file ranked within C3 (rank / N3); NaN for a member
        with no C3 file (= HELD at its C4 weight in the gate)
Writes box/work/r170/box3_r170_X_{c4,c3}.npy and adds to manifest.json: per-column md5 of each X column (float32 bytes), the row
maps' md5s, and the held list, so an independent spot rebuild of any column can be asserted equal.
  python box/box3_r170_export.py
"""
import hashlib, importlib.util, json, os, sys
import numpy as np
from scipy.stats import rankdata

sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
md5b = lambda b: hashlib.md5(b).hexdigest()[:8]; md5 = lambda p: md5b(open(p, "rb").read())
W3 = "box/work/r170"; man = json.load(open(f"{W3}/manifest.json"))
assert md5(f"{W3}/box3_c3_rows.npy") == "a75a00e6"
G.kept = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); S4 = G.pool("va"); names = list(S4)
assert names == [e["name"] for e in man["members"]], "manifest member order != gate.py pool order"
N3 = len(np.load(f"{W3}/box3_c3_rows.npy"))
X4 = np.column_stack([S4[n][0] for n in names]).astype(np.float32)
cols3, held = [], []
for e in man["members"]:
    p = f"{W3}/c3/{e['name']}_c3_va.npy"
    if os.path.exists(p):
        assert md5(p) == e["c3_md5"], f"{e['name']}: C3 file changed since the manifest"
        v = np.load(p).astype(np.float64).ravel(); assert len(v) == N3 and np.isfinite(v).all(), e["name"]
        cols3.append((rankdata(v) / N3).astype(np.float32))
    else:
        cols3.append(np.full(N3, np.nan, np.float32)); held.append(e["name"])
X3 = np.column_stack(cols3)
np.save(f"{W3}/box3_r170_X_c4.npy", X4); np.save(f"{W3}/box3_r170_X_c3.npy", X3)
for j, e in enumerate(man["members"]):
    e["x_c4_col_md5"] = md5b(np.ascontiguousarray(X4[:, j]).tobytes()); e["x_c3_col_md5"] = md5b(np.ascontiguousarray(X3[:, j]).tobytes())
man["X_c4"] = {"file": "box3_r170_X_c4.npy", "md5": md5(f"{W3}/box3_r170_X_c4.npy"), "shape": list(X4.shape), "rows": "adx/pool_rg/pool_r6_rg.npz va_rowidx"}
man["X_c3"] = {"file": "box3_r170_X_c3.npy", "md5": md5(f"{W3}/box3_r170_X_c3.npy"), "shape": list(X3.shape), "rows": "box3_c3_rows a75a00e6"}
man["row_maps"] = {e["name"]: md5(e["c4_rows"]) for e in man["members"] if e.get("c4_rows")}
man["pool_va_rowidx_md5"] = md5b(np.ascontiguousarray(np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]).tobytes())
man["held_at_c4"] = held
json.dump(man, open(f"{W3}/manifest.json", "w"), indent=1)
print(f"X_c4 {X4.shape} {man['X_c4']['md5']} | X_c3 {X3.shape} {man['X_c3']['md5']} | held {held}")
