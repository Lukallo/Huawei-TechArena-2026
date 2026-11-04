#!/usr/bin/env python3
"""vincent: taste-averaged interactions avg3 x Z (Z = user evidence / item stats; avg over svd24, svd8, ppmi16 of the std within
columns), plus item x user pairs, on base = probit-rank(P5) + G0 * pt3s2 (G0 env, default 0.025). select {0,1} / confirm {2,3}."""
import os, sys, itertools; sys.path.insert(0, "box"); import numpy as np
from multiprocessing import Pool
from vincent_gate import base_of, within, gate, boot, fmt
F = dict(np.load("vin/feat_va.npz")); G0 = float(os.environ.get("G0", 0.025))
b = base_of("vin/dl/box2_PROBE_P5_va.npy") + G0 * np.load("vin/out/vincent_pt3s2_va.npy").astype(float)
TS = ["t_svd24", "t_svd8", "t_ppmi16"]; US = ["uev", "uclk", "ukeys", "hlen", "unc", "udays", "urec"]; IS = ["pop", "shows", "ctr", "iage", "irec", "rep"]
c1 = lambda a, c: within((F[a].astype(float) - F[a].mean()) * (F[c].astype(float) - F[c].mean()))
jobs = [("avg3", z) for z in US + IS] + [(i, u) for i in IS for u in US] + list(itertools.combinations(IS, 2))
def run(p):
    col = within(sum(c1(t, p[1]) for t in TS)) if p[0] == "avg3" else c1(*p)
    ds, gs, outs = gate(b, col); P, q = boot(outs[1], b, B=500); return p, ds, gs, P, q
if __name__ == "__main__":
    with Pool(int(os.environ.get("NP", 3))) as pool:
        for p, ds, gs, P, q in pool.imap(run, jobs):
            ok = ds[:2].mean() > 0 and (ds[2:] > 0).all() and P >= 0.85
            print(fmt(f"{p[0]}x{p[1]}", ds, gs) + f" confP {P:.3f} p10 {q:+.6f}" + ("  PASS" if ok else ""), flush=True)
