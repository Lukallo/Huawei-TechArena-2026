#!/usr/bin/env python3
"""J11b: independent byte-level rebuild of a shipped a2-form combo CSV from its repro bundle (box2_combo<N>_repro.zip) and LOCAL
copies of the family files. Fixed weights from the bundle's meta.json (no Caruana rerun). Every member file is md5-checked
against the bundle's md5.tsv before use; families with weight 0 are not loaded.
  python box/box3_rebuild.py BUNDLE_DIR TAG ROWORDER_CSV OUT_CSV LOCALDIR[,LOCALDIR...]
LOCALDIRs are searched for each family file by basename-pattern: <family>_{va,Rva,ev,Rev}.npy (box-results names) or the
bundle path's basename. Pool columns come from adx/pool_rg/pool_r6_rg.npz.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

B, TAG, ORD, OUT, LDIRS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(",")
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
meta = json.load(open(f"{B}/meta.json"))[TAG]; W = meta["weights"]
kept = {k["name"]: k for k in json.load(open(f"{B}/kept.json"))}
M = pd.read_csv(f"{B}/md5.tsv", sep="\t")
want = {(r.family, r.field): (r.path, r.md5) for r in M.itertuples()}
assert sum(W.values()) == 48, W


def find(fam, field):
    path, h = want[(fam, field)]
    cands = [os.path.basename(path)]
    suff = {"val": ["va", "val", "xm_va"], "val_rows": ["Rva", "val_rows"], "ev": ["ev", "xm_ev"], "ev_rows": ["Rev", "ev_rows"]}[field]
    cands += [f"{fam}_{s}.npy" for s in suff] + [f"{fam}{s}.npy" for s in ("xm_va", "xm_ev")]
    for d in LDIRS:
        for c in cands:
            p = os.path.join(d, c)
            if os.path.exists(p) and md5(p) == h:
                return p
    for d in LDIRS:                                     # last resort: any file in the dirs with the right md5
        for f in os.listdir(d):
            p = os.path.join(d, f)
            if f.endswith(".npy") and os.path.getsize(p) < 6e6 and md5(p) == h:
                return p
    raise SystemExit(f"MISSING {fam} {field} md5 {h} ({path})")


sys.argv = ["gate.py", "show"]
g = {"__name__": "gate"}; exec(open("box/gate.py").read().split("if a.cmd")[0], g)
nrm, load_ev, Z = g["nrm"], g["load_ev"], g["Z"]
cols, ws, used = [], [], []
order = list(g["W"]) + [k for k in kept if k not in g["W"]]          # gate.py pool order, then kept.json order (box2's sum order)
assert set(W) <= set(order), set(W) - set(order)
for name in order:                                                   # ALL pool + kept columns, zero weights included (BLAS sum grouping)
    w = W.get(name, 0)
    if f"ev_{name}" in Z.files:
        cols.append(nrm(Z[f"ev_{name}"])); used.append((name, "pool", ""))
    else:
        ev, rows = find(name, "ev"), find(name, "ev_rows")
        cols.append(load_ev(ev, rows)); used.append((name, ev, md5(ev)))
    ws.append(w)
X = np.column_stack(cols); w = np.array(ws, float)
R = np.load(f"{B}/a2parts/a1terms_ev.npy"); J = np.load(f"{B}/a2parts/j14cen_ev.npy")
ev = norm.ppf(rankdata(X @ w / w.sum()) / (len(X) + 1)) + R + 0.105 * J
p = rankdata(ev) / (len(ev) + 1)
sub = pd.read_csv(ORD)
out = pd.DataFrame({"rowid": g["erid"].astype(str), "predicted_probability": p}).set_index("rowid").loc[sub.rowid].reset_index()
assert out.rowid.equals(sub.rowid) and np.isfinite(out.predicted_probability).all()
out.to_csv(OUT, index=False, float_format="%.7f")
for u in [u for u in used if W.get(u[0], 0)]:
    print(f"  {u[0]:22s} w {W[u[0]]:>2}  {u[1] if u[1] == 'pool' else os.path.relpath(u[1])}  {u[2][:12]}")
print(f"REBUILT {OUT} md5 {md5(OUT)}")
