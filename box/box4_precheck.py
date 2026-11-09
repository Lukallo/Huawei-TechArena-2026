#!/usr/bin/env python3
"""box4 independent precheck of a probe CSV built as OLD + g * offset (OFF convention).
  NEW=box2_PROBE_P6 OLD=box2_PROBE_P5 OFFVA=box4_s2pt_va.npy OFFEV=box4_s2pt_ev.npy G=0.024 [MD5=<posted>] [SHA=<posted prefix>] python box/box4_precheck.py
Downloads (fresh, into a scratch dir): NEW.csv + OLD.csv (box-candidates), NEW_va.npy + OLD_va.npy + the offset files (box-results).
Checks: md5 / sha256 vs posted; header; rows 529,390, unique, finite, range in (0, 1); rowid set == eval r_rowid; order == submission_r6_rg and == OLD;
10 rows per event; Spearman NEW vs OLD; val side NEW_va == OLD_va + G * OFFVA (max |d|) and the val AUCs; eval: corr(rank(NEW) - rank(OLD), OFFEV) > 0.
"""
import hashlib
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

NEW, OLD, OFFVA, OFFEV, G = os.environ["NEW"], os.environ["OLD"], os.environ["OFFVA"], os.environ["OFFEV"], float(os.environ["G"])
D = os.environ.get("D", "../box4_p5/chk_" + NEW); os.makedirs(D, exist_ok=True)
PY, GH = sys.executable, os.path.abspath("box/ghrel.py")
for rel, f in (("box-candidates", f"{NEW}.csv"), ("box-candidates", f"{OLD}.csv"), ("box-results", f"{NEW}_va.npy"), ("box-results", f"{OLD}_va.npy"),
               ("box-results", OFFVA), ("box-results", OFFEV)):
    if not os.path.exists(f"{D}/{f}"):
        subprocess.run([PY, GH, "download", rel, f], cwd=D, check=True, capture_output=True)
ok = True
def chk(name, cond, info=""):
    global ok
    ok &= bool(cond); print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")
raw = open(f"{D}/{NEW}.csv", "rb").read(); md5 = hashlib.md5(raw).hexdigest(); sha = hashlib.sha256(raw).hexdigest()
print(f"{NEW}.csv md5 {md5} sha256 {sha[:12]}")
if os.environ.get("MD5"): chk("md5 == posted", md5 == os.environ["MD5"])
if os.environ.get("SHA"): chk("sha256 prefix == posted", sha.startswith(os.environ["SHA"]))
n = pd.read_csv(f"{D}/{NEW}.csv"); o = pd.read_csv(f"{D}/{OLD}.csv"); E = np.load("data/eval.npz")
chk("header", list(n.columns) == ["rowid", "predicted_probability"], str(list(n.columns)))
p = n.predicted_probability.values
chk("rows / unique / finite / range", len(n) == 529390 and n.rowid.nunique() == 529390 and np.isfinite(p).all() and p.min() > 0 and p.max() < 1,
    f"{len(n)} rows, range [{p.min():.2e}, {p.max():.7f}]")
chk("rowid set == eval", set(n.rowid) == set(E["r_rowid"].astype(str)))
sub = pd.read_csv("adx/pool_rg/submission_r6_rg.csv", usecols=["rowid"]); chk("order == submission_r6_rg and == OLD", n.rowid.equals(sub.rowid) and n.rowid.equals(o.rowid))
evs = pd.Series(E["r_ev"], index=E["r_rowid"].astype(str)).loc[n.rowid]; vc = evs.value_counts(); chk("10 rows per event", (vc == 10).all(), f"{len(vc)} events")
rho = spearmanr(p, o.predicted_probability)[0]; chk("Spearman NEW vs OLD high", rho > 0.999, f"{rho:.6f}")
vn = np.load(f"{D}/{NEW}_va.npy").ravel(); vo = np.load(f"{D}/{OLD}_va.npy").ravel(); off = np.load(f"{D}/{OFFVA}").ravel()
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"]; dmax = float(np.abs(vn - (vo + G * off)).max())
chk("val side == OLD_va + G * OFFVA", dmax < 1e-6, f"max |d| {dmax:.2e}; val AUC NEW {roc_auc_score(y, vn):.5f} OLD {roc_auc_score(y, vo):.5f}")
oe = np.load(f"{D}/{OFFEV}").ravel(); pos = pd.Series(np.arange(len(E["r_rowid"])), index=E["r_rowid"].astype(str)).loc[n.rowid].values
dr = rankdata(p) - rankdata(o.predicted_probability.values); c = np.corrcoef(dr, oe[pos])[0, 1]
chk("eval: rank(NEW) - rank(OLD) moves with the offset", c > 0, f"corr {c:+.4f}")
print(f"PRECHECK {NEW}: {'PASS' if ok else 'FAIL'}")
