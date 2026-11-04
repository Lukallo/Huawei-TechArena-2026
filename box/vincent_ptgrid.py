#!/usr/bin/env python3
"""vincent: pop x taste averaging grid. tastes: svd{8,16,24,32,48}, ppmi{8,16,32} (all built here, < cut); pop defs: pop (log1p clicks
< cut), pop48 (log1p clicks in the 48 h before cut). Each candidate = within(sum of std within-slate (t - m)(pop - m) columns [+ s2pt]).
Gated on P5 as a REPLACEMENT for nothing (P5 has no pop x taste) -> compare to pt3s2's own line; select {0,1} / confirm {2,3}."""
import os, sys; sys.path.insert(0, "box"); import numpy as np
from multiprocessing import Pool
from vincent_gate import base_of, within, gate, boot, fmt
F = dict(np.load("vin/feat_va.npz")); F.update(dict(np.load("vin/feat2_va.npz")))
b = base_of("vin/dl/box2_PROBE_P5_va.npy"); s2 = within(np.load("vin/dl/box4_s2pt_va.npy").astype(float).ravel())
c1 = lambda a, c: within((F[a].astype(float) - F[a].mean()) * (F[c].astype(float) - F[c].mean()))
T3 = ["t_svd24", "t_svd8", "t_ppmi16"]; T8 = T3 + ["t_svd16", "t_svd32", "t_svd48", "t_ppmi8", "t_ppmi32"]; TB = ["t_svd24", "t_svd32", "t_svd48", "t_ppmi16", "t_ppmi32"]
C = {f"{t}xpop": [(t, "pop")] for t in ["t_svd16", "t_svd32", "t_svd48", "t_ppmi8", "t_ppmi32"]}
C.update({"avg3xpop48": [(t, "pop48") for t in T3], "avg8xpop": [(t, "pop") for t in T8], "avgBxpop": [(t, "pop") for t in TB],
          "avg8xpop+pop48": [(t, p) for t in T8 for p in ("pop", "pop48")]})
def build(k, withs2):
    x = sum(c1(*p) for p in C[k]); x = within(x) if not withs2 else within(within(x) + s2); return x
jobs = [(k, w) for k in C for w in ((False,) if k.startswith("t_") else (False, True))] + [("pt3s2", None)]
def run(j):
    k, w = j
    col = np.load("vin/out/vincent_pt3s2_va.npy").astype(float) if k == "pt3s2" else build(k, w)
    ds, gs, outs = gate(b, col); P, q = boot(outs[1], b, B=500); return j, ds, gs, P, q
if __name__ == "__main__":
    with Pool(4) as pool:
        for (k, w), ds, gs, P, q in pool.imap(run, jobs):
            print(fmt(k + ("+s2pt" if w else ""), ds, gs) + f" confP {P:.3f} p10 {q:+.6f}", flush=True)
