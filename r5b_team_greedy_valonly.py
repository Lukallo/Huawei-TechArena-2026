#!/usr/bin/env python3
"""VAL-ONLY variant (no CSV). Round-5b copy of team_greedy.py with the Q11 exposure families (tsfx24e GBDT bag, mnlx_* nets picked up by the
glob). Writes submission_r5b_team_greedy_expo.csv. Original docstring: Team greedy blend (28 Oct): Caruana selection over Adarsh's and Luka's families on the shared VAL_DAY=4 split.

Adarsh's families as in super_v2.py (warm, tsf, tsfs GBDT bags; warm SlateNets). Luka's from agent-exchange
(data/luka_v94/data): sf_k20/k24 GBDT bags, mnlsf_k20/k24 MNL nets, lw_k14 GBDT bag; all with VAL_DAY=4 files
aligned with his s4_Rva and eval files aligned with his final_Rev. Validation runs on the 47,909 events both
splits share. Held-out check: 2-fold over events, team greedy vs each side's own greedy.

  python team_greedy.py        # writes submission_r5b_team_greedy_expo.csv
"""
import glob
import os

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D, L = "data", "data/luka_v94/data"
rk = lambda s: rankdata(s) / len(s)
E = np.load(f"{D}/eval.npz")
my_rid = E["r_rowid"][np.load(f"{D}/final_Rev.npy")]
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{L}/s4_Rva.npy")
keep = np.isin(mR, sR)
y = np.load(f"{D}/ovn_yva.npy")[keep]
pos_s = {r: i for i, r in enumerate(sR.tolist())}; s_idx = np.array([pos_s[r] for r in mR[keep].tolist()])
assert (np.load(f"{L}/s4_yva.npy")[s_idx] == y).all(), "labels disagree after mapping"
pos_m = {r: i for i, r in enumerate(my_rid.tolist())}
lk_to_m = np.array([pos_m[r] for r in E["r_rowid"][np.load(f"{L}/final_Rev.npy")].tolist()])


def luka_ev(p):
    out = np.empty(len(p)); out[lk_to_m] = p
    return out


def ok_rows(pre):
    f = f"{D}/{pre}Rva.npy"
    return os.path.exists(f) and (np.load(f) == mR).all()


fams = {}   # name -> (val in our kept rows, eval in our eval order, side)
for tag, pre in [("k14", "pt2wb_"), ("k12", "pt2wk12_"), ("k16", "pt2wk16_"), ("k18", "pt2wk18_"), ("k20", "pt2wk20_"),
                 ("k24", "pt2wk24_"), ("k28", "pt2wk28_")]:
    if ok_rows(pre):
        fams[f"warm_{tag}"] = (np.load(f"{D}/{pre}pva_bag.npy")[keep], np.load(f"{D}/l1/warm_{tag}_ev.npy"), "A")
for k in (14, 16, 18, 20, 24, 28):
    fams[f"tsf_k{k}"] = (np.load(f"{D}/pt2tsf{k}_pva_bag.npy")[keep], np.load(f"{D}/l1/tsf_k{k}_ev.npy"), "A")
for k in (20, 24):
    fams[f"tsfs_k{k}"] = (np.load(f"{D}/pt2tsfs{k}_pva_bag.npy")[keep], np.load(f"{D}/l1/tsfs_k{k}_ev.npy"), "A")
# Q11 (round 5b): tsf K24 GBDT bag + exposure features (r5b_q11_family.py); its control bag is left out of the pool
if ok_rows("pt2tsx24e_"):   # val-only check: eval file may not exist yet
    fams["tsfx24e"] = (np.load(f"{D}/pt2tsx24e_pva_bag.npy")[keep], np.zeros(529390), "A")
for va_f in sorted(glob.glob(f"{D}/pt2*_*_va_seed*.npy")):
    pre, rest = os.path.basename(va_f).split("_", 1)
    ev_f = f"{D}/{rest.replace('_va_', '_ev_')}"
    if not os.path.exists(ev_f):
        print(f"  skip {rest}: no eval file"); continue
    if ok_rows(pre + "_") and "control" not in rest:
        fams[rest.replace("_va_", "_")[:-4]] = (np.load(va_f)[keep], np.load(ev_f), "A")
for k in (20, 24):
    fams[f"L_sf_k{k}"] = (np.load(f"{L}/s4sf_k{k}_pva_bag.npy")[s_idx], luka_ev(np.load(f"{L}/l1/sf_k{k}_ev.npy")), "L")
    ev = np.mean([rk(np.load(f)) for f in sorted(glob.glob(f"{L}/mnlsf_k{k}_ev_seed*.npy"))], 0)
    fams[f"L_mnlsf_k{k}"] = (np.load(f"{L}/s4sf_k{k}_mnlsf_va_seed0.npy")[s_idx], luka_ev(ev), "L")
fams["L_lw_k14"] = (np.load(f"{L}/s4lw_pva_bag.npy")[s_idx], luka_ev(np.load(f"{L}/l1/lw_k14_ev.npy")), "L")

names = list(fams); side = np.array([fams[n][2] for n in names])
Xva = np.column_stack([rk(fams[n][0]) for n in names]); Xev = np.column_stack([rk(fams[n][1]) for n in names])
assert np.isfinite(Xva).all() and np.isfinite(Xev).all()
for j, n in enumerate(names):
    print(f"  {n:22s} {side[j]}  val {roc_auc_score(y, Xva[:, j]):.5f}")


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt


nE = len(y) // 10; rng = np.random.default_rng(0)
res = {"team": [], "A only": [], "L only": []}
for rep in range(2):
    half = np.repeat(rng.random(nE) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr
        for k, cols in (("team", np.ones(len(names), bool)), ("A only", side == "A"), ("L only", side == "L")):
            w = caruana(Xva[tr][:, cols], y[tr])
            res[k].append(roc_auc_score(y[te], Xva[te][:, cols] @ w / w.sum()))
for k, v in res.items():
    print(f"held-out greedy, {k:6s}: {np.mean(v):.5f}  (folds {np.round(v, 5)})")
d_a = np.array(res["team"]) - np.array(res["A only"]); d_l = np.array(res["team"]) - np.array(res["L only"])
print(f"team vs A only {d_a.mean():+.5f} (all folds {'>' if (d_a > 0).all() else 'not all >'} 0); "
      f"team vs L only {d_l.mean():+.5f}")

# with vs without the exposure family, same folds
j = names.index("tsfx24e"); rng = np.random.default_rng(0); out = {"with": [], "without": []}
for rep in range(2):
    half = np.repeat(rng.random(nE) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr
        for k, cols in (("with", np.ones(len(names), bool)), ("without", np.arange(len(names)) != j)):
            w = caruana(Xva[tr][:, cols], y[tr]); out[k].append(roc_auc_score(y[te], Xva[te][:, cols] @ w / w.sum()))
d = np.array(out["with"]) - np.array(out["without"])
print(f"held-out team greedy with tsfx24e {np.mean(out['with']):.5f} vs without {np.mean(out['without']):.5f}: {d.mean():+.5f} folds {np.round(d, 5)}")
w = caruana(Xva, y); print("full-val weights:", {n: int(c) for n, c in zip(names, w) if c})
