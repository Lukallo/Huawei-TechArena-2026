#!/usr/bin/env python3
"""Shared validation split and eval alignment for mixing Luka's predictions with ours (issue #23 pt2).

Luka's data/*.npz come from the newer convert.py (ties broken by event hash), so event indices and a handful of
"first events" differ; row indices (CSV order) are the same. This writes:
  data/pt2x_{yva,Rva,Xva}.npy, data/pt2x_cols.txt     the 47,909 VAL_DAY=4 events both splits share (our row order)
  data/l1x/<family>_va.npy                             every family with validation predictions, on that split
  data/l1x/<family>_ev.npy                             eval predictions aligned with OUR data/final_Rev.npy
  python pt2_shared.py
"""
import csv
import glob
import os

import numpy as np

D, L = "data", "data/luka/data"
os.makedirs(f"{D}/l1x", exist_ok=True)
E = np.load(f"{D}/eval.npz")
mR = np.load(f"{D}/ovn_Rva.npy")
sR = np.load(f"{L}/s4_Rva.npy")
keep = np.isin(mR, sR)                                  # our row order, rows both splits have
R = mR[keep]
pos_s = {r: i for i, r in enumerate(sR.tolist())}
s_idx = np.array([pos_s[r] for r in R.tolist()])
np.save(f"{D}/pt2x_Rva.npy", R)
np.save(f"{D}/pt2x_yva.npy", np.load(f"{D}/pt2wb_yva.npy")[keep])
np.save(f"{D}/pt2x_Xva.npy", np.load(f"{D}/pt2wb_Xva.npy", mmap_mode="r")[keep])
open(f"{D}/pt2x_cols.txt", "w").write(open(f"{D}/pt2wb_cols.txt").read())

my_rid = E["r_rowid"][np.load(f"{D}/final_Rev.npy")]
pos_m = {r: i for i, r in enumerate(my_rid.tolist())}
lk_rid = E["r_rowid"][np.load(f"{L}/final_Rev.npy")]
lk_to_m = np.array([pos_m[r] for r in lk_rid.tolist()])


def luka_ev(p):
    out = np.empty(len(p)); out[lk_to_m] = p
    return out


fam = {}  # name -> (val array on pt2x rows or None, eval array in our final_Rev order)
# ours: validation on ovn rows, eval aligned with our final_Rev
mine = {"gbdt_w14": ("pt2wb_pva_bag.npy", "l1/warm_k14_ev.npy"),
        "gbdt_w18": ("pt2wk18_pva_bag.npy", "l1/warm_k18_ev.npy"),
        "gbdt_w24": ("pt2wk24_pva_bag.npy", "l1/warm_k24_ev.npy")}
for n, (va, ev) in mine.items():
    if os.path.exists(f"{D}/{va}") and os.path.exists(f"{D}/{ev}"):
        fam[n] = (np.load(f"{D}/{va}")[keep], np.load(f"{D}/{ev}"))
for net in ("bce", "mnl"):
    vs = sorted(glob.glob(f"{D}/pt2wb_{net}_warm_k14_va_seed*.npy"))
    es = [v.replace("pt2wb_", "").replace("_va_", "_ev_") for v in vs]
    ok = [(v, e) for v, e in zip(vs, es) if os.path.exists(e)]
    if ok:
        fam[f"{net}_w14"] = (np.mean([np.load(v)[keep] for v, _ in ok], 0), np.mean([np.load(e) for _, e in ok], 0))
# Luka's: validation on his s4 rows, eval aligned with his final_Rev
fam["luka_bag"] = (np.load(f"{L}/s4_pva_bag.npy")[s_idx], luka_ev(np.load(f"{L}/l1/gbdt_ev.npy")))
fam["luka_mnl"] = (np.mean([np.load(f)[s_idx] for f in sorted(glob.glob(f"{L}/s4_mnl_va_seed*.npy"))], 0),
                   luka_ev(np.mean([np.load(f) for f in sorted(glob.glob(f"{L}/mnl_ev_seed*.npy"))], 0)))
fam["luka_nn"] = (None, luka_ev(np.mean([np.load(f) for f in sorted(glob.glob(f"{L}/nn_ev_seed*.npy"))], 0)))
v39 = {}
with open("data/luka/submission_v39_grand.csv", encoding="utf-8") as f:
    rd = csv.reader(f); next(rd)
    for r, p in rd:
        v39[r] = float(p)
fam["v39"] = (None, np.array([v39[r] for r in my_rid]))
for n, (va, ev) in fam.items():
    if va is not None:
        np.save(f"{D}/l1x/{n}_va.npy", va)
    np.save(f"{D}/l1x/{n}_ev.npy", ev)
    print(f"{n:10s} val {'yes' if va is not None else 'no '}  eval rows {len(ev):,}")
