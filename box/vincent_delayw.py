#!/usr/bin/env python3
"""vincent: DELAY-WEIGHTED val weights (Marsellus 12:33; mia 12:32 audit points), label-free.
h = hours since cut at the EVENT: val = e_ts - C4 (pool val events), eval = e_ts - C7 (eval.npz events). Fixed bins: 6 h wide,
[0,6), ..., [66,72); eval events with h >= 72 (no val support) are POOLED into the last bin [66,72) (declared rule).
w_bin = eval share / val share; event weight capped at 5 x mean, then renormalised to mean 1; copied to the event's 10 rows.
Prints per-bin shares / weights, the share of eval mass pooled from > 72 h, and n_eff = (sum w)^2 / sum w^2 over events.
  python box/vincent_delayw.py -> vin/out/vincent_delayw_va.npy (479,090 float64, pool va_rowidx order)"""
import numpy as np
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
C4, C7 = 1737676800, 1737936000
hv = (T["e_ts"][T["r_ev"][Z["va_rowidx"]][::10]] - C4) / 3600.0
he = (E["e_ts"] - C7) / 3600.0
edges = np.arange(0, 73, 6.0); nb = len(edges) - 1
bv = np.clip(np.digitize(hv, edges) - 1, 0, nb - 1); be = np.clip(np.digitize(he, edges) - 1, 0, nb - 1)   # >= 72 h -> last bin
sv = np.bincount(bv, minlength=nb) / len(bv); se = np.bincount(be, minlength=nb) / len(be)
wb = np.where(sv > 0, se / np.maximum(sv, 1e-12), 0.0); w = wb[bv]
w = np.minimum(w, 5 * w.mean()); w = w / w.mean()
print(f"val events {len(hv)} (max h {hv.max():.1f}), eval events {len(he)}; eval share pooled from >= 72 h: {(he >= 72).mean():.4f}")
print("bin      val_share eval_share  weight")
for k in range(nb): print(f"[{edges[k]:4.0f},{edges[k+1]:4.0f}) {sv[k]:.4f}    {se[k]:.4f}    {wb[k]:.3f}")
print(f"capped events {(wb[bv] > 5 * wb[bv].mean()).sum()}, n_eff = {w.sum() ** 2 / (w ** 2).sum():.0f} of {len(w)} events")
np.save("vin/out/vincent_delayw_va.npy", np.repeat(w, 10).astype(np.float64))
