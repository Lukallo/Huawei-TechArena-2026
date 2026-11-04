#!/usr/bin/env python3
"""vincent: own R152 day-6 gate. y = box5_d6_y, base = probit-rank(box5_d6_base_va) [+ refit composite of gA5 + tb14max when BASE=B],
house-style splits rng(0) on the 35,138 d6 events: select {0,1} / confirm {2,3}, confirm bootstrap = rep-1 stitched out-of-fold."""
import os, sys; sys.path.insert(0, "box"); import numpy as np
import vincent_gate as G
y6 = np.load("vin/dl/box5_d6_y.npy").astype(int); N = len(y6); E = N // 10
G.y = y6; G.N = N; G.E = E; r = np.random.default_rng(0); G.SPL = []
for _ in range(2):
    h = np.repeat(r.random(E) < 0.5, 10); G.SPL += [h, ~h]
b = G.pr(np.load("vin/dl/box5_d6_base_va.npy").astype(float))
zs = lambda x: (x - x.mean()) / x.std()
if os.environ.get("BASE") == "B":     # B176-like: add gA5 and tb14max at their full-d6 AUC-optimal g (in-sample on d6: generous to the base)
    for f in ("box1_gA5_d6", "box2_tb14max_d6"):
        c = zs(np.load(f"vin/dl/{f}.npy").astype(float)); gg = max(np.arange(-0.03, 0.061, 0.005), key=lambda g: G.AUC(y6, b + g * c)); b = b + gg * c; print(f, "g", round(gg, 3))
print("d6 base AUC %.5f" % G.AUC(y6, b))
for k in os.environ.get("COLS", "slateattlf,slatesim,avg3pop,avg3ctr,agevi").split(","):
    c = G.within(np.load(f"vin/out/vincent_{k}_d6.npy").astype(float)); ds, gs, outs = G.gate(b, c); P, q = G.boot(outs[1], b, B=1000)
    ok = ds[:2].mean() > 0 and (ds[2:] > 0).all() and P >= 0.85
    print(G.fmt(k + "_d6", ds, gs) + f" confP {P:.3f} p10 {q:+.6f}" + ("  PASS" if ok else ""), flush=True)
