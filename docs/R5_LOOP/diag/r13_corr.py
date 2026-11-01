# Discoverer round 13: where Luka's sf diversity comes from (global and within-event rank correlation, VAL_DAY=4 shared rows).
import numpy as np
from scipy.stats import rankdata
D, L = "data", "data/luka_v94/data"
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{L}/s4_Rva.npy"); keep = np.isin(mR, sR)
pos_s = {r: i for i, r in enumerate(sR.tolist())}; s_idx = np.array([pos_s[r] for r in mR[keep].tolist()])
F = {}
for k in (16, 20, 24): F[f"tsf_k{k}"] = np.load(f"{D}/pt2tsf{k}_pva_bag.npy")[keep]
for k in (20, 24): F[f"tsfs_k{k}"] = np.load(f"{D}/pt2tsfs{k}_pva_bag.npy")[keep]
F["warm_k24"] = np.load(f"{D}/pt2wk24_pva_bag.npy")[keep]; F["warm_k14"] = np.load(f"{D}/pt2wb_pva_bag.npy")[keep]
for k in (16, 20, 24): F[f"L_sf_k{k}"] = np.load(f"{L}/s4sf_k{k}_pva_bag.npy")[s_idx]
F["L_lw_k14"] = np.load(f"{L}/s4lw_pva_bag.npy")[s_idx]
F["tsfx24g"] = np.load(f"{D}/pt2tsx24g_pva_bag.npy")[keep]; F["tsfx16g"] = np.load(f"{D}/pt2tsx16g_pva_bag.npy")[keep]
n = len(F["tsf_k24"]); assert n % 10 == 0
def within(a):
    a = a.reshape(-1, 10); r = a.argsort(1).argsort(1).astype(float); return (r - r.mean(1, keepdims=True)).ravel()
G = {k: rankdata(v) for k, v in F.items()}; W = {k: within(v) for k, v in F.items()}
c = lambda A, a, b: np.corrcoef(A[a], A[b])[0, 1]
for a, b in [("tsf_k24", "tsfs_k24"), ("tsf_k24", "L_sf_k24"), ("tsfs_k24", "L_sf_k24"), ("tsf_k20", "L_sf_k20"), ("tsf_k16", "L_sf_k16"),
             ("tsf_k24", "tsf_k20"), ("tsf_k24", "tsf_k16"), ("tsf_k24", "warm_k24"), ("L_sf_k24", "warm_k24"),
             ("L_sf_k24", "L_sf_k20"), ("L_sf_k24", "L_sf_k16"), ("warm_k14", "L_lw_k14"), ("tsf_k24", "tsfx24g"), ("tsfx24g", "tsfx16g"), ("tsfx16g", "L_sf_k16")]:
    print(f"{a:>9s} vs {b:<9s} global {c(G, a, b):.4f} within {c(W, a, b):.4f}")
