#!/usr/bin/env python3
"""Super v2 blend (issue #23 pt2): every finished family, grouped, weights fitted on the shared VAL_DAY=4 split.

Groups (each a rank average of its members, re-ranked):
  gbdt  : warm GBDT bags (K_SVD 12/14/16/18/20/24 + svd55) and TARGETS=all warm bags, all with VAL_DAY=4 predictions
  nets  : warm MNL/BCE SlateNets (ours, per config) + Luka's MNL (validated); Luka's BCE nets join at eval only
  v39   : Luka's non-warm 7-config blend (eval only, no validation): optional small weight for diversity
Validation: the 47,909 events shared with Luka's split (pt2_shared.py). Writes CSVs to the repo root.

  python super_v2.py
"""
import glob
import os

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D, L = "data", "data/luka/data"
rk = lambda s: rankdata(s) / len(s)
E = np.load(f"{D}/eval.npz")
my_rid = E["r_rowid"][np.load(f"{D}/final_Rev.npy")]
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{L}/s4_Rva.npy")
keep = np.isin(mR, sR)
y = np.load(f"{D}/ovn_yva.npy")[keep]
pos_s = {r: i for i, r in enumerate(sR.tolist())}; s_idx = np.array([pos_s[r] for r in mR[keep].tolist()])
pos_m = {r: i for i, r in enumerate(my_rid.tolist())}
lk_to_m = np.array([pos_m[r] for r in E["r_rowid"][np.load(f"{L}/final_Rev.npy")].tolist()])


def luka_ev(p):
    out = np.empty(len(p)); out[lk_to_m] = p
    return out


def ok_rows(pre):
    f = f"{D}/{pre}Rva.npy"
    return os.path.exists(f) and (np.load(f) == mR).all()


fams = {"gbdt": {}, "nets": {}}
# warm GBDT bags: (validation prefix, eval file)
for tag, pre in [("k14", "pt2wb_"), ("k18", "pt2wk18_"), ("k24", "pt2wk24_"), ("k12", "pt2wk12_"), ("k16", "pt2wk16_"),
                 ("k20", "pt2wk20_"), ("k28", "pt2wk28_"), ("svd55", "pt2wsvd55_")]:
    va, ev = f"{D}/{pre}pva_bag.npy", f"{D}/l1/warm_{tag}_ev.npy"
    if os.path.exists(va) and os.path.exists(ev) and ok_rows(pre):
        fams["gbdt"][f"warm_{tag}"] = (np.load(va)[keep], np.load(ev))
for tag in ("k14", "k16", "k18", "k20", "k24", "k28"):
    for name, pre, ev in ((f"tall_{tag}", f"pt2ta{tag}_", f"{D}/l1/tall_{tag}_ev.npy"),
                          (f"tsf_{tag}", f"pt2tsf{tag[1:]}_", f"{D}/l1/tsf_{tag}_ev.npy"),  # warm + TARGETS=all + SPHFIT
                          (f"tsfs_{tag}", f"pt2tsfs{tag[1:]}_", f"{D}/l1/tsfs_{tag}_ev.npy")):  # same, PIPE_SEED=1
        va = f"{D}/{pre}pva_bag.npy"
        if os.path.exists(va) and os.path.exists(ev) and ok_rows(pre):
            fams["gbdt"][name] = (np.load(va)[keep], np.load(ev))
# our SlateNets: {pre}{net}_warm_{tag}_va_seed*.npy  <->  {net}_warm_{tag}_ev_seed*.npy
for va_f in sorted(glob.glob(f"{D}/pt2*_*_va_seed*.npy")):
    base = os.path.basename(va_f); pre, rest = base.split("_", 1)[0] + "_", base.split("_", 1)[1]
    ev_f = f"{D}/{rest.replace('_va_', '_ev_')}"
    if os.path.exists(ev_f) and ok_rows(pre):
        fams["nets"][rest.replace("_va_", "_")[:-4]] = (np.load(va_f)[keep], np.load(ev_f))
fams["nets"]["luka_mnl"] = (np.mean([np.load(f)[s_idx] for f in sorted(glob.glob(f"{L}/s4_mnl_va_seed*.npy"))], 0),
                            luka_ev(np.mean([np.load(f) for f in sorted(glob.glob(f"{L}/mnl_ev_seed*.npy"))], 0)))
luka_nn_ev = luka_ev(np.mean([np.load(f) for f in sorted(glob.glob(f"{L}/nn_ev_seed*.npy"))], 0))
import csv
v39 = {}
with open("data/luka/submission_v39_grand.csv", encoding="utf-8") as f:
    rd = csv.reader(f); next(rd)
    for r, p in rd:
        v39[r] = float(p)
v39_ev = np.array([v39[r] for r in my_rid])

A = lambda s: roc_auc_score(y, s)
for g, members in fams.items():
    print(f"[{g}]")
    for n, (va, _) in members.items():
        print(f"  {n:28s} val {A(va):.5f}")


def group(g, which, extra_ev=()):
    xs = [rk(m[0 if which == "va" else 1]) for m in fams[g].values()] + list(extra_ev)
    return rk(np.mean(xs, 0))


G_va, N_va = group("gbdt", "va"), group("nets", "va")
print(f"gbdt group val {A(G_va):.5f} ({len(fams['gbdt'])} members); nets group val {A(N_va):.5f} ({len(fams['nets'])})")
rng = np.random.default_rng(0); nE = len(y) // 10


def ci(a, b, n=300):
    d = []
    for _ in range(n):
        e = rng.integers(0, nE, nE); r = (e[:, None] * 10 + np.arange(10)).ravel()
        d.append(roc_auc_score(y[r], b[r]) - roc_auc_score(y[r], a[r]))
    return f"{np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]"


grid = {w: A((1 - w) * G_va + w * N_va) for w in (0, 0.15, 0.25, 0.35, 0.5)}
print("nets weight on val:", {k: round(v, 5) for k, v in grid.items()})
ref = fams["gbdt"].get("warm_k14", (G_va,))[0]
print("gbdt group vs single warm k14:", ci(rk(ref), G_va), "| + nets 0.3 vs gbdt group:", ci(G_va, 0.7 * G_va + 0.3 * N_va))

G_ev = group("gbdt", "ev"); N_ev = rk(np.mean([group("nets", "ev"), rk(luka_nn_ev)], 0))


def write(name, p):
    p = rk(p)
    assert len(p) == 529390 and np.isfinite(p).all()
    with open(name, "w", encoding="utf-8", newline="") as f:
        f.write("rowid,predicted_probability\n")
        f.writelines(f"{r},{v:.6g}\n" for r, v in zip(my_rid, p))
    print("wrote", name)


def caruana(Xva, steps=40):
    """Greedy forward selection with replacement on validation AUC; returns member counts."""
    cnt = np.zeros(Xva.shape[1]); cur = np.zeros(len(Xva))
    for t in range(steps):
        best = max(range(Xva.shape[1]), key=lambda j: roc_auc_score(yy_, (cur * t + Xva[:, j]) / (t + 1)))
        cnt[best] += 1; cur = (cur * t + Xva[:, best]) / (t + 1)
    return cnt


names = [f"{g}:{n}" for g in fams for n in fams[g]]
Xva = np.column_stack([rk(m[0]) for g in fams for m in fams[g].values()])
Xev = np.column_stack([rk(m[1]) for g in fams for m in fams[g].values()])
# 2-fold CV over events: select on one half, score the other, against the equal-weight group blend 0.75/0.25
half = np.repeat(rng.random(nE) < 0.5, 10); cv = []
for tr in (half, ~half):
    yy_ = y[tr]; w = caruana(Xva[tr])
    te = ~tr; s_sel = Xva[te] @ w / w.sum(); s_eq = 0.75 * G_va[te] + 0.25 * N_va[te]
    cv.append(roc_auc_score(y[te], s_sel) - roc_auc_score(y[te], s_eq))
print(f"greedy selection vs 0.75/0.25 group blend, 2-fold CV: {np.round(cv, 5)} (mean {np.mean(cv):+.5f})")
yy_ = y; w_all = caruana(Xva)
print("selected weights:", {n: int(c) for n, c in zip(names, w_all) if c})
write("submission_pt2_super_v2_greedy.csv", Xev @ w_all / w_all.sum() + 0 * luka_nn_ev)
write("submission_pt2_super_v2_n25.csv", 0.75 * G_ev + 0.25 * N_ev)
write("submission_pt2_super_v2_n35.csv", 0.65 * G_ev + 0.35 * N_ev)
write("submission_pt2_super_v2_v39.csv", 0.60 * G_ev + 0.15 * rk(v39_ev) + 0.25 * N_ev)
