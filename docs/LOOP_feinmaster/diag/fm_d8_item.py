"""fm-discoverer round 8, F31: ITEM-side (joint user x item) posterior predictive (F25 cache data/fm_d7_item_joint_va.npy,
fm_d7_item.py, K resamples of u AND of each item v under the joint b14 MNL) as an OFFSET over P5 (F25 only read it over combo6).
Columns: std(log p_joint); its part orthogonal to f24 (OLS residual on fm_f24_va, which P5 already holds at 0.07);
the same restricted to rows with rare items (<= 5 pre-C4 clicks), zero elsewhere.
Leak-free: as F25/F24 (events < C4, warm-up clicks < T0); val labels only in AUCs / cross-fitted g.
"""
from fm_d8_common import *

pj = np.log(np.load(f"{FMR}/data/fm_d7_item_joint_va.npy").astype(np.float64) + 1e-12)
f24 = np.load(f"{FMR}/data/fm_f24_va.npy").astype(np.float64)
a = np.polyfit(f24, pj, 1); res = pj - np.polyval(a, f24)
print(f"corr(log p_joint, f24) {np.corrcoef(pj, f24)[0, 1]:.4f}; residual sd {res.std():.3f} vs {pj.std():.3f}", flush=True)
C = T["e_ts"] < C4
NI = int(T["r_item"].max()) + 1
rows = np.flatnonzero(C[T["r_ev"]])
ic = np.bincount(T["r_item"][rows], weights=T["r_click"][rows], minlength=NI)
rare = ic[T["r_item"][ri]] <= 5
print(f"rare-item rows {rare.mean():.4f}", flush=True)
gate(std(pj), "F31 log p_joint (user x item predictive)")
gate(std(res), "F31 log p_joint orthogonal to f24")
gate(std(np.where(rare, std(res), 0.0)), "F31 orth part, rare-item rows only")
