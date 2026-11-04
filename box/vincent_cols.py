#!/usr/bin/env python3
"""vincent: export within-slate columns (va = pool va_rowidx order, ev = eval.npz row order), standardised within-event part.
avg3pop = within(sum over taste in {svd24, svd8, ppmi16} of within((t - mean)(pop - mean))); ppmi16ctr = within((t_ppmi16 - m)(ctr - m))"""
import sys; sys.path.insert(0, "box"); import numpy as np
from vincent_gate import within
for side in ("va", "ev"):
    F = dict(np.load(f"vin/feat_{side}.npz")); col = lambda a, c: within((F[a].astype(float) - F[a].mean()) * (F[c].astype(float) - F[c].mean()))
    out = {"avg3pop": within(col("t_svd24", "pop") + col("t_svd8", "pop") + col("t_ppmi16", "pop")),
           "ppmi16ctr": col("t_ppmi16", "ctr"), "avg3ctr": within(col("t_svd24", "ctr") + col("t_svd8", "ctr") + col("t_ppmi16", "ctr"))}
    if side == "ev": assert (np.load("data/eval.npz")["r_ev"] == F["evs"]).all()
    for k, v in out.items(): np.save(f"vin/out/vincent_{k}_{side}.npy", v.astype(np.float32)); print(side, k, v.shape, float(v.std()))
# combos with box4_s2pt (needs vin/dl/box4_s2pt_{va,ev}.npy): pt3s2 = within(avg3pop + within(s2pt)); pt3s2c = within(avg3pop + avg3ctr + within(s2pt))
for side in ("va", "ev"):
    L = lambda f: within(np.load(f).astype(float).ravel())
    a, c, s2 = L(f"vin/out/vincent_avg3pop_{side}.npy"), L(f"vin/out/vincent_avg3ctr_{side}.npy"), L(f"vin/dl/box4_s2pt_{side}.npy")
    np.save(f"vin/out/vincent_pt3s2_{side}.npy", within(a + s2).astype(np.float32)); np.save(f"vin/out/vincent_pt3s2c_{side}.npy", within(a + c + s2).astype(np.float32))
# item age x user evidence index (no taste): agevi = within(z(iage) * mean(z(uev), z(uclk), z(ukeys), z(hlen))), z on own side
for side in ("va", "ev"):
    F = dict(np.load(f"vin/feat_{side}.npz")); z = lambda k: (F[k].astype(float) - F[k].mean()) / F[k].std()
    np.save(f"vin/out/vincent_agevi_{side}.npy", within(z("iage") * (z("uev") + z("uclk") + z("ukeys") + z("hlen")) / 4).astype(np.float32))
