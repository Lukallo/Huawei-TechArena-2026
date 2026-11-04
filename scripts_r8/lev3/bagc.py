# bag + event-centre: python bagc.py PREFIX NSEEDS OUTNAME  (PREFIX e.g. <scratch>/f5_h1_k20 ; files PREFIX_s{k}_o1_{mode}.npy)
import sys, numpy as np
R = "C:/Users/Adarsh Arun/Downloads/Huawei-TechArena-2026/"
pfx, ns, outn = sys.argv[1], int(sys.argv[2]), sys.argv[3]
P = np.load(R + "data/r8/pool_r6_rg.npz"); E = np.load(R + "data/eval.npz"); T = np.load(R + "data/train.npz")
ix = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}; perm = np.array([ix[r] for r in P["ev_rowid"].astype(str)])
evs = {"va": T["r_ev"][P["va_rowidx"]], "d6": np.load(R + "data/r8/d6/lev2_d6_ev.npy"), "ev": E["r_ev"][perm]}
for m, ev in evs.items():
    X = np.stack([np.load(f"{pfx}_s{s}_o1_{m}.npy").astype(float) for s in range(ns)]); Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True); b = Z.mean(0)
    u, inv = np.unique(ev, return_inverse=True); bc = b - (np.bincount(inv, weights=b) / np.bincount(inv))[inv]
    np.save(R + f"data/r8/d6/lev3/{outn}_{m}.npy", bc.astype(np.float32)); print(m, len(bc), round(bc.std(), 4))
