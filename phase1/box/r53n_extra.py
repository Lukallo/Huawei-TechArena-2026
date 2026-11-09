#!/usr/bin/env python3
"""box1 R53n (osprey's proposal, Marsellus 12:5x): J26 arm-a branch inputs + taste x user-evidence products, from the R25 cache itself:
taste {sph_full, sph_roc, svd_full_cos, postU_pclick, post10_pclick} x evidence {log1p(u_clk), log1p(h_len), log1p(i_clk)} (15 cols),
plus the 3 evidence columns. No drift term in v1 (needs per-cut click splits). Rows = the cache rows (no join).
  MODE=val|final C=box/work/i2c_r25gb1 BASE=<mx_a prefix> OUT=<prefix> python box/r53n_extra.py
"""
import os, numpy as np
MODE, C, BASE, OUT = os.environ["MODE"], os.environ["C"], os.environ["BASE"], os.environ["OUT"]
cols = open(f"{C}/{'v_' if MODE == 'val' else 'final_'}cols.txt").read().split(); ix = {c: i for i, c in enumerate(cols)}
TASTE = ["sph_full", "sph_roc", "svd_full_cos", "postU_pclick", "post10_pclick"]; EVID = ["u_clk", "h_len", "i_clk"]
def build(X):
    t = np.nan_to_num(np.stack([np.asarray(X[:, ix[c]], np.float32) for c in TASTE], 1))
    e = np.log1p(np.maximum(np.nan_to_num(np.stack([np.asarray(X[:, ix[c]], np.float32) for c in EVID], 1)), 0))
    return np.concatenate([e, (t[:, :, None] * e[:, None, :]).reshape(len(t), -1)], 1).astype(np.float32)
if MODE == "val":
    xt, xe = np.load(f"{C}/v_Xtr.npy", mmap_mode="r"), np.load(f"{C}/v_Xva.npy", mmap_mode="r"); bt, be, ot, oe = f"{BASE}_tr.npy", f"{BASE}_va.npy", f"{OUT}_tr.npy", f"{OUT}_va.npy"
else:
    xt, xe = np.load(f"{C}/final_Xtr.npy", mmap_mode="r"), np.load(f"{C}/final_Xev.npy", mmap_mode="r"); bt, be, ot, oe = f"{BASE}_ftr.npy", f"{BASE}_fev.npy", f"{OUT}_ftr.npy", f"{OUT}_fev.npy"
A, B = np.load(bt), np.load(be); assert len(A) == len(xt) and len(B) == len(xe)
tr, te = np.concatenate([A, build(xt)], 1), np.concatenate([B, build(xe)], 1)
np.save(ot, tr); np.save(oe, te); print(f"R53N_INPUTS_OK {MODE}: {A.shape[1]} + 18 = {tr.shape[1]} cols; train {tr.shape}, test {te.shape}")
