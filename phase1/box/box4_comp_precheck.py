#!/usr/bin/env python3
"""box4 component precheck for the ratkoV95 build (Marsellus 03:14): every bundle component's ev file vs its va file.
Checks per component: md5; ev rows == eval.npz rows and va rows == pool va rows; finite; non-constant; [E] columns constant within
eval events (eval.npz r_ev) and val events; KS distance of the standardised va vs ev columns (also of the within-event parts) — a
large KS flags a scale / construction mismatch between sides (threshold 0.10).
  COMPS='tag:va_path:ev_path,...' python box/box4_comp_precheck.py
"""
import hashlib
import os

import numpy as np
from scipy.stats import ks_2samp

E = np.load("data/eval.npz"); T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
evE = E["r_ev"].astype(np.int64); evV = T["r_ev"][Z["va_rowidx"]].astype(np.int64)
_, iE = np.unique(evE, return_inverse=True); _, iV = np.unique(evV, return_inverse=True)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
zs = lambda v: (v - v.mean()) / (v.std() + 1e-12)
def parts(v, inv):
    m = (np.bincount(inv, weights=v) / np.bincount(inv))[inv]; return m, v - m
allok = True
print(f"{'tag':22s} {'md5 va':8s} {'md5 ev':8s} rows  fin  E/W  sd(within)va/ev   KS(std)  KS(within)  verdict")
for x in os.environ["COMPS"].split(","):
    t, pv, pe = x.split(":")
    va = np.load(pv).astype(np.float64).ravel(); ev = np.load(pe).astype(np.float64).ravel()
    rows = len(va) == len(evV) and len(ev) == len(evE); fin = np.isfinite(va).all() and np.isfinite(ev).all() and va.std() > 0 and ev.std() > 0
    mV, wV = parts(va, iV); mE, wE = parts(ev, iE); fw_v = wV.std() / va.std(); fw_e = wE.std() / ev.std()
    kind = "E" if fw_v < 1e-6 else "W"
    econst = (kind == "W") or (fw_e < 1e-6)                     # an E column must be event-constant on the ev side too
    ks = ks_2samp(zs(va), zs(ev)).statistic
    ksw = ks_2samp(zs(wV), zs(wE)).statistic if kind == "W" else float("nan")
    ok = rows and fin and econst and ks < 0.10 and (kind == "E" or ksw < 0.10) and abs(fw_v - fw_e) < 0.1
    allok &= ok
    print(f"{t:22s} {md5(pv)} {md5(pe)} {'ok' if rows else 'BAD'}   {'ok' if fin else 'BAD'}  {kind:3s}  {fw_v:.3f}/{fw_e:.3f}       {ks:.4f}   {ksw:.4f}      {'PASS' if ok else 'FAIL'}")
print(f"COMPONENT PRECHECK: {'PASS' if allok else 'FAIL'}")
