"""fm-discoverer round 8, F32 gate: per-user-beta posterior predictive (fm_d8_ubeta.py caches) over P5.
Columns: std(log mean_k p_k) over the beta_u runs (BUA 0.45: K96 s0, K96 ks0.5 s2, K192 s1); its part orthogonal to f24
(OLS on fm_f24_va, which P5 holds at 0.07); the SWAP form P5 - 0.07 f24 + g col is read as the ADD of (col - f24 scaled);
between-only (event log P(any)) and within-only (cen) parts; BUA 0.25 single run; and posterior-mean beta_u (event-level) as
a column. Leak-free: caches use events < C4 + warm-up clicks < T0; val labels only in AUCs / cross-fitted g.
"""
import os as _os
from fm_d8_common import *

f24 = np.load(f"{FMR}/data/fm_f24_va.npy").astype(np.float64)
runs = ["K192_b0.45_s0", "K192_b0.45_s2", "K192_b0.45_s1"]
runs = [r for r in runs if _os.path.exists(f"{FMR}/data/fm_d8_ubeta_{r}_va.npy")]
P = np.stack([np.load(f"{FMR}/data/fm_d8_ubeta_{r}_va.npy").astype(np.float64) for r in runs])
print("runs", runs, "run corr of log p", np.round(np.corrcoef(np.log(P + 1e-12)), 4).tolist() if len(runs) > 1 else "", flush=True)
lp = np.log(P.mean(0) + 1e-12)
a = np.polyfit(f24, lp, 1); res = lp - np.polyval(a, f24)
print(f"corr(lp, f24) {np.corrcoef(lp, f24)[0, 1]:.4f}; AUC lp {AUC(y, lp):.5f}", flush=True)
noise(1)
gate(std(lp), "F32 log p (u, beta_u posterior predictive)")
gate(std(res), "F32 log p orthogonal to f24")
pany = np.repeat(np.log(P.mean(0).reshape(-1, 10).sum(1)), 10)
gate(std(pany), "F32 event log P(any) (between only)")
gate(cen(lp), "F32 cen(log p) (within only)")
eb = np.mean([np.load(f"{FMR}/data/fm_d8_ubeta_{r}_ebeta.npy") for r in runs], 0)
gate(evcol(std(np.log(eb[vuser]))), "F32 posterior mean log beta_u (event-level)")
if _os.path.exists(f"{FMR}/data/fm_d8_ubeta_K192_b0.25_s0_va.npy"):
    l25 = np.log(np.load(f"{FMR}/data/fm_d8_ubeta_K192_b0.25_s0_va.npy").astype(np.float64) + 1e-12)
    gate(std(l25 - np.polyval(np.polyfit(f24, l25, 1), f24)), "F32 BUA 0.25 orthogonal to f24")
