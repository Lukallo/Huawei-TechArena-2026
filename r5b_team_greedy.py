#!/usr/bin/env python3
"""Round-5b copy of team_greedy.py with the Q11 exposure families (tsfx24e GBDT bag, mnlx_* nets picked up by the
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
if os.path.exists(f"{D}/l1/tsfx24e_ev.npy") and ok_rows("pt2tsx24e_"):
    fams["tsfx24e"] = (np.load(f"{D}/pt2tsx24e_pva_bag.npy")[keep], np.load(f"{D}/l1/tsfx24e_ev.npy"), "A")
# Q11 follow-up: same family + learned bilinear exposure score (r5b_bilx_family.py)
for t in ("q", "g"):   # q: Q28 rounds re-tuned; g: + Q23 group columns (both at n*, K24 final cache)
    if os.path.exists(f"{D}/l1/tsfx24{t}_ev.npy") and ok_rows(f"pt2tsx24{t}_"):
        fams[f"tsfx24{t}"] = (np.load(f"{D}/pt2tsx24{t}_pva_bag.npy")[keep], np.load(f"{D}/l1/tsfx24{t}_ev.npy"), "A")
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
    print(f"  {n:22s} {side[j]}  val {roc_auc_score(y, Xva[:, j]):.5f}", flush=True)


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt


del fams
OUT = os.environ.get("OUT", "submission_r5b_team_greedy_expo.csv")
expo = np.array([n.startswith("tsfx24") or n.startswith("mnlx") for n in names])
print("exposure families:", [n for n, e in zip(names, expo) if e], flush=True)
nE = len(y) // 10; rng = np.random.default_rng(0)
# Q29 (round 8): signed-weight logistic stack on probit ranks over the families the Caruana run picked (picked on the
# training fold), C from {0.01, 0.1, 1} on inner 2-fold events of the training fold
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
pz = lambda X: norm.ppf(np.clip(X, 1e-6, 1 - 1e-6))


def stack(X, yy, ev_half):
    best = None
    for C in (0.01, 0.1, 1.0):
        a = [roc_auc_score(yy[~h], LogisticRegression(C=C, max_iter=1000).fit(pz(X[h]), yy[h]).decision_function(pz(X[~h])))
             for h in (ev_half, ~ev_half)]
        if best is None or np.mean(a) > best[0]:
            best = (np.mean(a), C)
    return LogisticRegression(C=best[1], max_iter=1000).fit(pz(X), yy), best[1]


res = {"team": [], "no-expo": [], "stack": []}
for rep in range(2):
    half = np.repeat(rng.random(nE) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr
        for k, cols in (("team", np.ones(len(names), bool)), ("no-expo", ~expo)):
            w = caruana(Xva[tr][:, cols], y[tr])
            res[k].append(roc_auc_score(y[te], Xva[te][:, cols] @ w / w.sum()))
            if k == "team":
                sel = w > 0; ytr_ = y[tr]; inner = np.repeat(np.random.default_rng(1).random(len(ytr_) // 10) < 0.5, 10)
                lr, C = stack(Xva[tr][:, sel], ytr_, inner)
                res["stack"].append(roc_auc_score(y[te], lr.decision_function(pz(Xva[te][:, sel]))))
        print(f"  fold done: team {res['team'][-1]:.5f} no-expo {res['no-expo'][-1]:.5f} stack {res['stack'][-1]:.5f} (C {C})", flush=True)
for k, v in res.items():
    print(f"held-out greedy, {k:7s}: {np.mean(v):.5f}  (folds {np.round(v, 5)})")
d = np.array(res["team"]) - np.array(res["no-expo"])
print(f"team vs no-expo {d.mean():+.5f} folds {np.round(d, 5)} (all > 0: {(d > 0).all()})", flush=True)
d2 = np.array(res["stack"]) - np.array(res["team"])
print(f"Q29 stack vs Caruana {d2.mean():+.5f} folds {np.round(d2, 5)} (all >= +0.0001: {(d2 >= 1e-4).all()})", flush=True)

w = caruana(Xva, y)
print("team weights:", {n: int(c) for n, c in zip(names, w) if c},
      f"| Luka share {w[side == 'L'].sum() / w.sum():.2f} | full-val {roc_auc_score(y, Xva @ w / w.sum()):.5f}")
p = rankdata(Xev @ w / w.sum()) / (len(Xev) + 1)          # strictly inside (0, 1)
assert len(p) == 529390 and np.isfinite(p).all()
tag = os.path.splitext(OUT)[0].replace("submission_", "")
np.save(f"{D}/{tag}_ev.npy", p); np.save(f"{D}/{tag}_va.npy", rk(Xva @ w / w.sum()))
with open(OUT, "w", encoding="utf-8", newline="") as f:
    f.write("rowid,predicted_probability\n")
    f.writelines(f"{r},{v:.6g}\n" for r, v in zip(my_rid, p))
print(f"wrote {OUT} and {D}/{tag}_ev.npy / _va.npy")

# Q29 eval file (written whatever the held-out verdict; the verdict line above decides whether it is used)
sel = w > 0; inner = np.repeat(np.random.default_rng(1).random(nE) < 0.5, 10)
lr, C = stack(Xva[:, sel], y, inner)
coef = lr.coef_.ravel(); wn = w[sel] / w.sum()
print("Q29 coefs (C %s):" % C, {n: round(float(c), 3) for n, c in zip(np.array(names)[sel], coef)},
      f"| max|coef|/sum(coef) {np.abs(coef).max() / coef.sum():.3f} vs 3x max Caruana share {3 * wn.max():.3f}"
      f" -> {'OK' if np.abs(coef).max() / coef.sum() <= 3 * wn.max() else 'REJECT (extrapolation risk)'}")
q = rankdata(lr.decision_function(pz(Xev[:, sel]))) / (len(Xev) + 1)
print(f"Q29 full-val {roc_auc_score(y, lr.decision_function(pz(Xva[:, sel]))):.5f}; eval Spearman vs Caruana file "
      f"{np.corrcoef(rankdata(q), rankdata(p))[0, 1]:.5f}")
np.save(f"{D}/{tag}_q29_ev.npy", q)
OUT2 = OUT.replace(".csv", "_q29.csv")
with open(OUT2, "w", encoding="utf-8", newline="") as f:
    f.write("rowid,predicted_probability\n")
    f.writelines(f"{r},{v:.7f}\n" for r, v in zip(my_rid, q))
print(f"wrote {OUT2} and {D}/{tag}_q29_ev.npy")
