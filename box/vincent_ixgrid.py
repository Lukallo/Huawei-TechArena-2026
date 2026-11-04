#!/usr/bin/env python3
"""vincent: grid of within-slate taste x Z interactions on independent taste sources (vin/feat_va.npz), gated on P5 with
select {0,1} / confirm {2,3}. BASE=path (default P5 val side). PAIRS=all|a:b,... ; writes vin/grid_<tag>.tsv"""
import os, sys; sys.path.insert(0, "box")
import numpy as np
from multiprocessing import Pool
from vincent_gate import base_of, within, gate, boot, fmt
F = dict(np.load("vin/feat_va.npz")); BASE = os.environ.get("BASE", "vin/dl/box2_PROBE_P5_va.npy")
TS = ["t_svd24", "t_svd8", "t_ppmi16"]; ZS = ["uev", "uclk", "ukeys", "hlen", "unc", "udays", "urec", "pop", "shows", "ctr", "iage", "irec", "rep"]
P = os.environ.get("PAIRS", "all")
pairs = [(t, z) for t in TS for z in ZS] if P == "all" else [tuple(p.split(":")) for p in P.split(",")]
b = base_of(BASE)
def col(a, c):
    x = (F[a].astype(float) - F[a].mean()) * (F[c].astype(float) - F[c].mean()); return within(x)
def run(p):
    ds, gs, outs = gate(b, col(*p)); Pc, q = boot(outs[1], b, B=500)
    return p, ds, gs, Pc, q
if __name__ == "__main__":
    with Pool(int(os.environ.get("NP", 4))) as pool:
        for p, ds, gs, Pc, q in pool.imap(run, pairs):
            ok = ds[:2].mean() > 0 and (ds[2:] > 0).all() and Pc >= 0.85
            print(fmt(f"{p[0]}x{p[1]}", ds, gs) + f" confP {Pc:.3f} p10 {q:+.6f}" + ("  PASS" if ok else ""), flush=True)
