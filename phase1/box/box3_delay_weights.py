#!/usr/bin/env python3
"""Delay-weighted val leg weights (Marsellus 12:33, mia 12:32 spec; box3 / vincent / butch use the SAME file).
Label-free: from the hours-since-cut histograms only (val: e_ts − C4 over the C4 pool val events; eval: e_ts − C7 over eval events).
Bins: 6 h, [0, 6), ..., [66, 72); eval mass > 72 h (val has none) is POOLED into the last bin [66, 72) (declared rule).
w_bin = eval_share / val_share; capped at 5 × the event-mean weight, renormalised to event-mean 1. One weight per EVENT, copied to
its 10 rows, in pool va_rowidx order (479,090). Prints per-bin shares / weights, the pooled share, and n_eff = (Σw)² / Σw².
  python box/box3_delay_weights.py   -> box/work/r170/box3_delay_w_va.npy
"""
import hashlib
import numpy as np
T0, DAY = 1737331200, 86400; C4, C7 = T0 + 4 * DAY, T0 + 7 * DAY
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; ev_va = T["r_ev"][vri][::10]
assert (T["r_ev"][vri].reshape(-1, 10) == ev_va[:, None]).all()
hv = (T["e_ts"][ev_va] - C4) / 3600.0; he = (E["e_ts"] - C7) / 3600.0
assert hv.min() >= 0 and he.min() >= 0
edges = np.arange(0, 73, 6.0); nb = len(edges) - 1
bv = np.minimum(np.digitize(hv, edges) - 1, nb - 1); be = np.minimum(np.digitize(he, edges) - 1, nb - 1)   # > 72 h pooled into the last bin
sv = np.bincount(bv, minlength=nb) / len(bv); se = np.bincount(be, minlength=nb) / len(be)
assert (sv > 0).all(), "a val bin is empty"
wb = se / sv; w = wb[bv]; w = w / w.mean()
cap = 5.0; capped = int((w > cap).sum()); w = np.minimum(w, cap); w = w / w.mean()
neff = w.sum() ** 2 / (w ** 2).sum()
print(f"eval share > 72 h pooled into [66, 72): {(he >= 72).mean():.4f}; val events {len(hv)}, eval events {len(he)}")
for i in range(nb): print(f"  [{edges[i]:>4.0f}, {edges[i+1]:>4.0f}) h: val {sv[i]:.4f}  eval {se[i]:.4f}  w {wb[i]/ (wb[bv].mean()):.3f}")
print(f"capped events {capped} at {cap}x; n_eff {neff:,.0f} of {len(w):,} events ({neff / len(w):.3f})")
wr = np.repeat(w, 10).astype(np.float32); np.save("box/work/r170/box3_delay_w_va.npy", wr)
print("box3_delay_w_va.npy", hashlib.md5(open("box/work/r170/box3_delay_w_va.npy", "rb").read()).hexdigest()[:8], len(wr))
