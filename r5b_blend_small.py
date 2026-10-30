#!/usr/bin/env python3
"""Light Q11 board CSV (no full team greedy; that run was reaped for memory). Pool = the families the full team
greedy picked on validation (r5b_team_greedy_valonly.py: tsfx24e 30, mnl_tsf_k16_seed1 5, mnl_warm_k12_seed0 4,
L_mnlsf_k20 9) + the exposure MNL net mnlx_tsf_k24_seed0, and the pre-Q11 team-greedy pool's top members as control.
Caruana (48 steps) on rank-normalised predictions, held-out 2x2 event folds, then full-val weights -> CSV.
  python r5b_blend_small.py   -> submission_r5b_expo_blend.csv (not uploaded)
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D, L = "data", "data/luka_v94/data"
rk = lambda s: rankdata(s) / len(s)
E = np.load(f"{D}/eval.npz"); my_rid = E["r_rowid"][np.load(f"{D}/final_Rev.npy")]
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{L}/s4_Rva.npy"); keep = np.isin(mR, sR)
y = np.load(f"{D}/ovn_yva.npy")[keep]
pos_s = {r: i for i, r in enumerate(sR.tolist())}; s_idx = np.array([pos_s[r] for r in mR[keep].tolist()])
pos_m = {r: i for i, r in enumerate(my_rid.tolist())}
lk_to_m = np.array([pos_m[r] for r in E["r_rowid"][np.load(f"{L}/final_Rev.npy")].tolist()])
def luka_ev(p):
    out = np.empty(len(p)); out[lk_to_m] = p; return out
fams = {
    "tsfx24e": (np.load(f"{D}/pt2tsx24e_pva_bag.npy")[keep], np.load(f"{D}/l1/tsfx24e_ev.npy")),
    "mnlx_tsf_k24_s0": (np.load(f"{D}/pt2tsx24e_mnlx_tsf_k24_va_seed0.npy")[keep], np.load(f"{D}/mnlx_tsf_k24_ev_seed0.npy")),
    "mnl_tsf_k16_s1": (np.load(f"{D}/pt2tsn16_mnl_tsf_k16_va_seed1.npy")[keep], np.load(f"{D}/mnl_tsf_k16_ev_seed1.npy")),
    "mnl_warm_k12_s0": (np.load(f"{D}/pt2wk12_mnl_warm_k12_va_seed0.npy")[keep], np.load(f"{D}/mnl_warm_k12_ev_seed0.npy")),
    "L_mnlsf_k20": (np.load(f"{L}/s4sf_k20_mnlsf_va_seed0.npy")[s_idx],
                    luka_ev(np.mean([rk(np.load(f"{L}/mnlsf_k20_ev_seed{s}.npy")) for s in (0, 1)], 0))),
    "tsf_k20": (np.load(f"{D}/pt2tsf20_pva_bag.npy")[keep], np.load(f"{D}/l1/tsf_k20_ev.npy")),
    "tsf_k24": (np.load(f"{D}/pt2tsf24_pva_bag.npy")[keep], np.load(f"{D}/l1/tsf_k24_ev.npy")),
}
names = list(fams)
Xva = np.column_stack([rk(fams[n][0]) for n in names]); Xev = np.column_stack([rk(fams[n][1]) for n in names])
assert np.isfinite(Xva).all() and np.isfinite(Xev).all() and len(Xev) == 529390
for j, n in enumerate(names):
    print(f"  {n:18s} val {roc_auc_score(y, Xva[:, j]):.5f}", flush=True)
def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        b = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[b] += 1; cur = (cur * t + X[:, b]) / (t + 1)
    return cnt
expo = np.array([n in ("tsfx24e", "mnlx_tsf_k24_s0") for n in names])
nE = len(y) // 10; rng = np.random.default_rng(0); res = {"all": [], "no-expo": []}
for rep in range(2):
    half = np.repeat(rng.random(nE) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr
        for k, cols in (("all", np.ones(len(names), bool)), ("no-expo", ~expo)):
            w = caruana(Xva[tr][:, cols], y[tr]); res[k].append(roc_auc_score(y[te], Xva[te][:, cols] @ w / w.sum()))
d = np.array(res["all"]) - np.array(res["no-expo"])
print(f"held-out: with exposure families {np.mean(res['all']):.5f}, without {np.mean(res['no-expo']):.5f}, "
      f"diff {d.mean():+.5f} folds {np.round(d, 5)}", flush=True)
w = caruana(Xva, y)
print("full-val weights:", {n: int(c) for n, c in zip(names, w) if c}, f"val {roc_auc_score(y, Xva @ w / w.sum()):.5f}")
p = rk(Xev @ w / w.sum())
with open("submission_r5b_expo_blend.csv", "w", encoding="utf-8", newline="") as f:
    f.write("rowid,predicted_probability\n"); f.writelines(f"{r},{v:.6g}\n" for r, v in zip(my_rid, p))
print("wrote submission_r5b_expo_blend.csv")
