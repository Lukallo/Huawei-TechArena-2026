#!/usr/bin/env python3
"""box5 independent structural precheck of a submission candidate (downloaded fresh into its own dir by the caller).
Checks: md5 (vs EXPECT if given), header == [rowid, predicted_probability], row count == eval.npz rows, rowid set == eval.npz r_rowid,
no duplicates, all finite, range within [0, 1], row order == adx/pool_rg/submission_r6_rg.csv's order, Spearman vs a previous candidate
(PREV), and (if VAL given) the val side's AUC on pool y_va.
  EXPECT=<md5> PREV=<prev csv> [SPMIN=0.995] VAL=<val npy> [COMPS='name:va.npy:ev.npy,...' KSMAX=0.05] python -I box/box5_precheck.py <candidate.csv>
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

f = sys.argv[1]; ok = True
md5 = hashlib.md5(open(f, "rb").read()).hexdigest(); exp = os.environ.get("EXPECT", "")
print(f"md5 {md5}" + (f" {'==' if md5 == exp else '!='} posted {exp}" if exp else "")); ok &= (not exp) or md5 == exp
d = pd.read_csv(f, dtype={"rowid": str})
h = list(d.columns) == ["rowid", "predicted_probability"]; print(f"header {list(d.columns)} {'OK' if h else 'BAD'}"); ok &= h
E = np.load(os.environ.get("EVAL", "data/eval.npz")); rid = E["r_rowid"].astype(str)
n = len(d) == len(rid); print(f"rows {len(d):,} vs eval {len(rid):,} {'OK' if n else 'BAD'}"); ok &= n
s = set(d.rowid) == set(rid); dup = int(d.rowid.duplicated().sum()); print(f"rowid set == eval.npz: {s}; duplicates {dup}"); ok &= s and dup == 0
p = d.predicted_probability.to_numpy(); fin = bool(np.isfinite(p).all()); rng_ok = bool((p >= 0).all() and (p <= 1).all())
print(f"finite {fin}; range [{p.min():.3g}, {p.max():.7f}] in [0, 1]: {rng_ok}"); ok &= fin and rng_ok
ref = pd.read_csv("adx/pool_rg/submission_r6_rg.csv", dtype={"rowid": str}, usecols=["rowid"])
o = bool((ref.rowid.to_numpy() == d.rowid.to_numpy()).all()); print(f"order == submission_r6_rg.csv: {o}"); ok &= o
if os.environ.get("PREV"):
    q = pd.read_csv(os.environ["PREV"], dtype={"rowid": str}); q = q.set_index("rowid").loc[d.rowid, "predicted_probability"].to_numpy()
    print(f"Spearman vs {os.path.basename(os.environ['PREV'])}: {spearmanr(p, q).correlation:.6f}")
if os.environ.get("PREV"):
    sp = spearmanr(p, q).correlation; mn = float(os.environ.get("SPMIN", 0)); ok &= sp >= mn
    if mn:
        print(f"Spearman vs PREV >= {mn}: {sp >= mn}")
# per-component val/ev distribution match (Marsellus 03:14): COMPS='name:va.npy:ev.npy,...' -> KS on standardised columns (stat < KSMAX)
if os.environ.get("COMPS"):
    from scipy.stats import ks_2samp
    kmax = float(os.environ.get("KSMAX", 0.05))
    for spec in os.environ["COMPS"].split(","):
        nm, fv, fe = spec.split(":"); a = np.load(fv).astype(float).ravel(); b = np.load(fe).astype(float).ravel()
        za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std(); k = ks_2samp(za, zb).statistic
        good = bool(np.isfinite(b).all() and len(b) == len(rid) and k < kmax); ok &= good
        print(f"  component {nm}: ev rows {len(b):,} finite {bool(np.isfinite(b).all())}; KS(std va, std ev) {k:.4f} {'OK' if good else 'CHECK'}")
if os.environ.get("VAL"):
    from sklearn.metrics import roc_auc_score
    y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"]; print(f"val side AUC {roc_auc_score(y, np.load(os.environ['VAL']).ravel()):.5f}")
print("PRECHECK", "PASS" if ok else "FAIL")
