# Round 7 copy of r6_team_greedy.py with env Z=1 (probit-z columns) and STEPS (Caruana steps).
#!/usr/bin/env python3
"""Round-6 copy of r5b_team_greedy.py with a paired base/candidate held-out check.
  NEW=a,b      families (name prefixes) left out of the base pool; held-out delta cand - base per fold
  DROP=a,b     families left out of both pools
  EXTRA=name:valprefix:evpath,...   GBDT bags data/{valprefix}_pva_bag.npy (+ _Rva.npy) with eval file evpath
  VALONLY=1    families without an eval file are allowed (eval zeros) and no CSV is written
Round-5b copy of team_greedy.py with the Q11 exposure families (tsfx24e GBDT bag, mnlx_* nets picked up by the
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


VALONLY = os.environ.get("VALONLY", "0") == "1"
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
    if not os.path.exists(ev_f) and not VALONLY:
        print(f"  skip {rest}: no eval file"); continue
    if ok_rows(pre + "_") and "control" not in rest:
        fams[rest.replace("_va_", "_")[:-4]] = (np.load(va_f)[keep], np.load(ev_f) if os.path.exists(ev_f) else np.zeros(529390), "A")
for k in (20, 24):
    fams[f"L_sf_k{k}"] = (np.load(f"{L}/s4sf_k{k}_pva_bag.npy")[s_idx], luka_ev(np.load(f"{L}/l1/sf_k{k}_ev.npy")), "L")
    ev = np.mean([rk(np.load(f)) for f in sorted(glob.glob(f"{L}/mnlsf_k{k}_ev_seed*.npy"))], 0)
    fams[f"L_mnlsf_k{k}"] = (np.load(f"{L}/s4sf_k{k}_mnlsf_va_seed0.npy")[s_idx], luka_ev(ev), "L")
fams["L_lw_k14"] = (np.load(f"{L}/s4lw_pva_bag.npy")[s_idx], luka_ev(np.load(f"{L}/l1/lw_k14_ev.npy")), "L")

for spec in filter(None, os.environ.get("EXTRA", "").split(",")):
    nm, vp, evp = spec.split(":")
    if not ok_rows(vp + "_"):
        print(f"  skip {nm}: {vp}_Rva does not match"); continue
    if not os.path.exists(evp) and not VALONLY:
        print(f"  skip {nm}: no eval file {evp}"); continue
    fams[nm] = (np.load(f"{D}/{vp}_pva_bag.npy")[keep], np.load(evp) if os.path.exists(evp) else np.zeros(529390), "A")
lst = lambda k: [s for s in os.environ.get(k, "").split(",") if s]
DROP, NEW = lst("DROP"), lst("NEW")
for n in [n for n in fams if any(n.startswith(d) for d in DROP)]:
    del fams[n]
names = list(fams); side = np.array([fams[n][2] for n in names])
# R7: Z=1 builds probit-z columns norm.ppf(rank/(n+1)) instead of ranks; STEPS sets the Caruana steps (default 48)
from scipy.stats import norm
cv = (lambda s: norm.ppf(rankdata(s) / (len(s) + 1))) if os.environ.get("Z", "0") == "1" else rk
STEPS = int(os.environ.get("STEPS", "48"))
Xva = np.column_stack([cv(fams[n][0]) for n in names]); Xev = np.column_stack([cv(fams[n][1]) for n in names])
assert np.isfinite(Xva).all() and np.isfinite(Xev).all()
for j, n in enumerate(names):
    print(f"  {n:22s} {side[j]}  val {roc_auc_score(y, Xva[:, j]):.5f}", flush=True)
del fams
isnew = np.array([any(n.startswith(p) for p in NEW) for n in names])
print("new families:", [n for n, e in zip(names, isnew) if e], "| dropped prefixes:", DROP, flush=True)


def caruana(X, yy, steps=None):
    steps = steps or STEPS
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt


nE = len(y) // 10; rng = np.random.default_rng(0)
res = {"cand": [], "base": []}
for rep in range(2):
    half = np.repeat(rng.random(nE) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr
        for k, cols in (("cand", np.ones(len(names), bool)), ("base", ~isnew)):
            if k == "base" and not isnew.any():
                res[k].append(res["cand"][-1]); continue
            w = caruana(Xva[tr][:, cols], y[tr])
            res[k].append(roc_auc_score(y[te], Xva[te][:, cols] @ w / w.sum()))
        print(f"  fold done: cand {res['cand'][-1]:.5f} base {res['base'][-1]:.5f}", flush=True)
REF = np.array([0.81457, 0.81622, 0.81510, 0.81561])   # r5b team greedy K24 (board 0.829024)
for k, v in res.items():
    print(f"held-out greedy, {k}: {np.mean(v):.5f}  (folds {np.round(v, 5)})")
d = np.array(res["cand"]) - np.array(res["base"]); d0 = np.array(res["cand"]) - REF
print(f"cand vs base {d.mean():+.5f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0)")
print(f"cand vs 0.81538 baseline {d0.mean():+.5f} folds {np.round(d0, 5)} ({(d0 > 0).sum()}/4 > 0)", flush=True)
w = caruana(Xva, y)
print("cand weights:", {n: int(c) for n, c in zip(names, w) if c},
      f"| Luka share {w[side == 'L'].sum() / w.sum():.2f} | full-val {roc_auc_score(y, Xva @ w / w.sum()):.5f}", flush=True)
if VALONLY:
    raise SystemExit(0)
assert not (Xev[:, w > 0] == Xev[0, w > 0]).all(0).any(), "a picked family has a constant eval column"
OUT = os.environ.get("OUT", "submission_r6_team.csv")
p = rankdata(Xev @ w / w.sum()) / (len(Xev) + 1)          # strictly inside (0, 1)
assert len(p) == 529390 and np.isfinite(p).all()
tag = os.path.splitext(OUT)[0].replace("submission_", "")
np.save(f"{D}/{tag}_ev.npy", p); np.save(f"{D}/{tag}_va.npy", rk(Xva @ w / w.sum()))
with open(OUT, "w", encoding="utf-8", newline="") as f:
    f.write("rowid,predicted_probability\n")
    f.writelines(f"{r},{v:.6g}\n" for r, v in zip(my_rid, p))
print(f"wrote {OUT} and {D}/{tag}_ev.npy / _va.npy")
