#!/usr/bin/env python3
"""osprey (box6) pre-test 2 inputs: taste x exposure interaction block for the J26 all-blocks MNL net.
In r5b_slatenet_expo.py the exposure inputs (EXPO_TR/VA) go through their own MLP whose output is ADDED to the candidate
logit, so taste (cache X, the slate branch) and exposure can never interact. This appends explicit products to the exposure
branch input: for taste t in TASTE (cache X columns) and exposure e in EXPO (expo npz columns), standardised with TRAIN
mean/sd: t*e (30 cols incl. the event-centred version (t - ev mean)(e - ev mean)). Rows = the J26 inputs' rows (cache order).
  MODE=val|final DIR=box/work/k20 BASE=box/work/box6_j26k20/mx_a OUT=box/work/osprey/mx_ax python box/osprey_inter.py
Leak: only columns already in the J26 inputs / the cache are combined (no labels, no new data).
"""
import os

import numpy as np

MODE, DIR, BASE, OUT = os.environ["MODE"], os.environ["DIR"], os.environ["BASE"], os.environ["OUT"]
TASTE = os.environ.get("TASTE", "sph_full,ft_full,svd_full_cos,mf_score,postU_pclick").split(",")
EXPO = os.environ.get("EXPO", "ex_cos,ex1_17,g_lpi").split(",")
pre = "v_" if MODE == "val" else "final_"
te_tag = "Xva" if MODE == "val" else "Xev"
cols = open(f"{DIR}/{pre}cols.txt" if MODE == "val" else f"{DIR}/final_cols.txt").read().split()
ti = [cols.index(c) for c in TASTE]
z = np.load(f"{DIR}/expo_{MODE}.npz"); en = [str(n) for n in z["names"]]; ei = [en.index(c) for c in EXPO]
Xtr = np.load(f"{DIR}/{pre}Xtr.npy", mmap_mode="r"); Xte = np.load(f"{DIR}/{pre}{te_tag}.npy", mmap_mode="r")
Btr = np.load(f"{BASE}_{'tr' if MODE == 'val' else 'ftr'}.npy"); Bte = np.load(f"{BASE}_{'va' if MODE == 'val' else 'fev'}.npy")
assert len(Xtr) == len(Btr) == len(z["Ftr"]) and len(Xte) == len(Bte) == len(z["Ate"]), "row counts differ"
assert len(Xtr) % 10 == 0 and len(Xte) % 10 == 0


def block(X, F, mu=None):
    T = np.asarray(X[:, ti], np.float64); E = np.asarray(F[:, ei], np.float64)
    if mu is None:
        mu = (T.mean(0), T.std(0) + 1e-9, E.mean(0), E.std(0) + 1e-9)
    T = (T - mu[0]) / mu[1]; E = (E - mu[2]) / mu[3]
    Tc = T - T.reshape(-1, 10, T.shape[1]).mean(1).repeat(10, 0); Ec = E - E.reshape(-1, 10, E.shape[1]).mean(1).repeat(10, 0)
    P = np.einsum("nt,ne->nte", T, E).reshape(len(T), -1); Pc = np.einsum("nt,ne->nte", Tc, Ec).reshape(len(T), -1)
    return np.hstack([P, Pc]).astype(np.float32), mu


Ptr, mu = block(Xtr, z["Ftr"]); Pte, _ = block(Xte, z["Ate"], mu)
assert np.isfinite(Ptr).all() and np.isfinite(Pte).all()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.save(f"{OUT}_{'tr' if MODE == 'val' else 'ftr'}.npy", np.hstack([Btr, Ptr])); np.save(f"{OUT}_{'va' if MODE == 'val' else 'fev'}.npy", np.hstack([Bte, Pte]))
print(f"OSPREY_INTER_OK {MODE}: base {Btr.shape[1]} + {Ptr.shape[1]} interaction cols ({len(TASTE)} taste x {len(EXPO)} expo, raw + event-centred)"
      f" -> train {Btr.shape[0]:,} x {Btr.shape[1] + Ptr.shape[1]}, test {Bte.shape[0]:,}")
