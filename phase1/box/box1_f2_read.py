#!/usr/bin/env python3
"""box1 F2 read on the real caches: arm b (no lag cols) vs arm a, by hrs_since_cut slice, 4 house event halves.
v_ : pool rows (v_Rva; scored at C4).  d6_ : d6 rows (d6_Rva), FRESH events only (not in the C4 pool), as the d6 gate leg."""
import numpy as np
from sklearn.metrics import roc_auc_score as A
T = np.load("data/train.npz"); vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
for pre in ("v", "d6"):
    yv = np.load(f"box/work/k24/{pre}_yva.npy"); R = np.load(f"box/work/k24/{pre}_Rva.npy"); h = np.load(f"box/work/k24/{pre}_Xva.npy", mmap_mode="r")[:, 0].astype(float)
    a, b = np.load(f"box/work/f2/arm_a_{pre}.npy"), np.load(f"box/work/f2/arm_b_{pre}.npy")
    keep = np.ones(len(yv), bool) if pre == "v" else ~np.isin(T["r_ev"][R], np.unique(T["r_ev"][vri]))
    ev = T["r_ev"][R]; ue, inv = np.unique(ev, return_inverse=True); r = np.random.default_rng(0); H = []
    for _ in range(2):
        m = r.random(len(ue)) < 0.5; H += [m[inv], ~m[inv]]
    print(f"== {pre}_ cache: scored rows {len(yv):,} (read on {keep.sum():,}{' fresh' if pre == 'd6' else ''}), lag pct 50/90/max {np.percentile(h[keep], [50, 90, 100]).round(1).tolist()}")
    for nm, s in {"all": np.ones(len(yv), bool), "<24h": h < 24, "24-48h": (h >= 24) & (h < 48), ">=48h": h >= 48}.items():
        s = s & keep
        if s.sum() < 1000: continue
        d = (A(yv[s], b[s]) - A(yv[s], a[s])) * 1e6; dh = [(A(yv[s & hh], b[s & hh]) - A(yv[s & hh], a[s & hh])) * 1e6 for hh in H]
        print(f"  {nm:7s} rows {s.sum():7,d} | a {A(yv[s], a[s]):.5f} | b-a {d:+7.1f}e-6 halves {np.round(dh, 1).tolist()}")
