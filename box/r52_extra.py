#!/usr/bin/env python3
"""box1 R52 multi-view net inputs: append the vector-dependent sph_* cache columns of OTHER item-vector lineages (production _lw =
box/work/k24, R18g = box/work/i2c_r18tw) to the J26 arm-a branch inputs, rows identical (asserted).
  MODE=val|final BASE=<mx_a prefix> OUT=<prefix> python box/r52_extra.py
"""
import os, numpy as np
MODE, BASE, OUT = os.environ["MODE"], os.environ["BASE"], os.environ["OUT"]
VIEWS = {"lw": "box/work/k24", "r18": "box/work/i2c_r18tw"}
cols = open("box/work/k24/v_cols.txt" if MODE == "val" else "box/work/k24/final_cols.txt").read().split()
sel = [i for i, c in enumerate(cols) if c.startswith("sph_")]; print("sph cols", [cols[i] for i in sel])
pre, te = ("v_", "v_Xva") if MODE == "val" else ("final_", "final_Xev")
bt, be = (f"{BASE}_tr.npy", f"{BASE}_va.npy") if MODE == "val" else (f"{BASE}_ftr.npy", f"{BASE}_fev.npy")
A, Bv = [np.load(bt)], [np.load(be)]
R0 = np.load(f"box/work/i2c_r25gb1/{pre}Rtr.npy"); E0 = np.load(f"box/work/i2c_r25gb1/{'v_Rva' if MODE == 'val' else 'final_Rev'}.npy")
for k, d in VIEWS.items():
    assert (np.load(f"{d}/{pre}Rtr.npy") == R0).all() and (np.load(f"{d}/{'v_Rva' if MODE == 'val' else 'final_Rev'}.npy") == E0).all(), k
    xt = np.load(f"{d}/{pre}Xtr.npy", mmap_mode="r"); xe = np.load(f"{d}/{te}.npy", mmap_mode="r")
    A.append(np.nan_to_num(np.asarray(xt[:, sel], np.float32))); Bv.append(np.nan_to_num(np.asarray(xe[:, sel], np.float32)))
tr, ev = np.concatenate(A, 1), np.concatenate(Bv, 1)
ot, oe = (f"{OUT}_tr.npy", f"{OUT}_va.npy") if MODE == "val" else (f"{OUT}_ftr.npy", f"{OUT}_fev.npy")
np.save(ot, tr); np.save(oe, ev); print(f"R52_INPUTS_OK {MODE}: {A[0].shape[1]} + {len(VIEWS)}x{len(sel)} = {tr.shape[1]} cols; train {tr.shape}, test {ev.shape}")
