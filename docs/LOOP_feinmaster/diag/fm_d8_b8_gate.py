"""fm-discoverer round 8, F34 gate: F24-type user posterior predictive at (beta 8, c 4.0), the held-out-NLL optimum of the
unit-sphere outside-option MNL with the joint b14 MAP U, V (fm_d8_consider.out: day-3 NLL 1.21405 vs beta 14 c 6.5 1.36218,
beta 10 1.23597). F24 = same IS posterior at beta 14 / c 3.5. Read over P5 as ADD, orthogonal-to-f24 ADD, and SWAP
(base P5 - 0.07 f24, then new column vs f24 through the same cross-fitted gate). Leak-free as F24.
"""
import os as _os
from fm_d8_common import *
import fm_d8_common as C8
from fm_d3_common import Gate as G3

f24 = np.load(f"{FMR}/data/fm_f24_va.npy").astype(np.float64)
runs = ["K96_b0_s0", "K96_b0_s2", "K192_b0_s1"]
P = np.stack([np.load(f"{FMR}/data/fm_d8_ubeta_B8c4_{r}_va.npy").astype(np.float64) for r in runs])
print("run corr of log p", np.round(np.corrcoef(np.log(P + 1e-12)), 4).tolist(), flush=True)
lp = std(np.log(P.mean(0) + 1e-12))
res = lp - np.polyval(np.polyfit(f24, lp, 1), f24)
print(f"corr(lp, f24) {np.corrcoef(lp, f24)[0, 1]:.4f}; AUC lp {AUC(y, lp):.5f}, AUC f24 {AUC(y, f24):.5f}", flush=True)
gate(lp, "F34 log p (beta 8, c 4.0) ADD")
gate(std(res), "F34 orthogonal to f24 ADD")
sw = s0 - 0.07 * f24
C8.s0 = sw; C8.G = G3(y, sw, E)
print(f"SWAP base P5 - 0.07 f24: AUC {AUC(y, sw):.5f}", flush=True)
d_f, _, o_f, _ = gate(f24, "SWAP ref: f24 back in (cross-fitted g)")
d_n, _, o_n, _ = gate(lp, "SWAP: F34 column instead of f24")
dd = np.array([AUC(y[C8.G.fold == f], o_n[C8.G.fold == f]) - AUC(y[C8.G.fold == f], o_f[C8.G.fold == f]) for f in range(4)])
print(f"  SWAP F34 - f24: {dd.mean():+.6f} folds {np.round(dd, 5)} ({(dd > 0).sum()}/4)", flush=True)
