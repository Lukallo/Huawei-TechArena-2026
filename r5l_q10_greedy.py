#!/usr/bin/env python3
"""Q10: team greedy with validation events reweighted to the eval cohort mix (delay since cutoff x history length).

Cohorts: delay 0-12/12-24/24-48/48+ h x h_len 0/1-4/5-9/10-19/20. Eval delay 48-168 h maps onto the val 48+ cell.
Event weight = p_eval(cohort) / p_val(cohort). Pool = the families that existed when submission_team_greedy_tsn.csv
was built (29 Oct 04:19): team_greedy.py's pool minus the MNL nets fitted later (POOL=tsn, default) or the full
current pool (POOL=all). Held-out: same 2 reps x 2 halves over events as team_greedy.py; each fold's selection is
scored on the other half by weighted and unweighted AUC.

  python r5l_q10_greedy.py            # report + submission_r5_q10.csv if weights move
"""
import os

import numpy as np
from sklearn.metrics import roc_auc_score

src = open("team_greedy.py", encoding="utf-8").read()
exec(src[:src.index("nE = len(y)")])            # fams, names, Xva, Xev, y, keep, mR, my_rid, caruana, rk, side

POOL = os.environ.get("POOL", "tsn")
LATE = {"mnl_tsf_k16_seed0", "mnl_tsf_k16_seed1", "mnl_tsf_k24_seed0", "mnl_tsf_k24_seed1"}
if POOL == "tsn":
    sel = np.array([n not in LATE for n in names])
    names = [n for n, s in zip(names, sel) if s]; Xva = Xva[:, sel]; Xev = Xev[:, sel]; side = side[sel]
print(f"pool {POOL}: {len(names)} families")

# cohorts
cols = open("data/final_cols.txt").read().split()
assert (np.load("data/pt2tsf20_Rva.npy") == mR).all()
Xv = np.load("data/pt2tsf20_Xva.npy", mmap_mode="r"); vcols = open("data/pt2tsf20_cols.txt").read().split()
v_hrs = np.asarray(Xv[:, vcols.index("hrs_since_cut")])[keep]; v_hl = np.asarray(Xv[:, vcols.index("h_len")])[keep]
Xe = np.load("data/final_Xev.npy", mmap_mode="r")
e_hrs = np.asarray(Xe[:, cols.index("hrs_since_cut")]); e_hl = np.asarray(Xe[:, cols.index("h_len")])
DB = np.array([12, 24, 48]); HB = np.array([1, 5, 10, 20])
coh = lambda h, l: np.digitize(h, DB) * 5 + np.digitize(l, HB)
cv = coh(v_hrs, v_hl); ce = coh(e_hrs, e_hl)
pv = np.bincount(cv, minlength=20) / len(cv); pe = np.bincount(ce, minlength=20) / len(ce)   # row shares = event shares
assert (pv > 0).all()
cw = pe / pv; wrow = cw[cv]
print("cohort (delay bin, h_len bin): val share, eval share, weight")
for c in range(20):
    print(f"  d{c // 5} h{c % 5}: {pv[c]:.4f} {pe[c]:.4f} {cw[c]:.3f}")
print(f"effective sample size ratio {wrow.sum() ** 2 / (wrow ** 2).sum() / len(wrow):.3f}")


def auc_w(yy, s, ww):
    return roc_auc_score(yy, s, sample_weight=ww)


def caruana_w(X, yy, ww, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: auc_w(yy, (cur * t + X[:, j]) / (t + 1), ww))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt


nE = len(y) // 10; rng = np.random.default_rng(0)
rows = []
for rep in range(2):
    half = np.repeat(rng.random(nE) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr
        w_old = caruana(Xva[tr], y[tr]); w_new = caruana_w(Xva[tr], y[tr], wrow[tr])
        so, sn = Xva[te] @ w_old / w_old.sum(), Xva[te] @ w_new / w_new.sum()
        r = (auc_w(y[te], so, wrow[te]), auc_w(y[te], sn, wrow[te]), roc_auc_score(y[te], so), roc_auc_score(y[te], sn))
        rows.append(r)
        print(f"fold {len(rows)}: weighted AUC old {r[0]:.5f} new {r[1]:.5f} ({r[1] - r[0]:+.5f}) | "
              f"unweighted old {r[2]:.5f} new {r[3]:.5f} ({r[3] - r[2]:+.5f})", flush=True)
R = np.array(rows)
print(f"held-out mean: weighted old {R[:, 0].mean():.5f} new {R[:, 1].mean():.5f} ({(R[:, 1] - R[:, 0]).mean():+.5f}); "
      f"unweighted old {R[:, 2].mean():.5f} new {R[:, 3].mean():.5f} ({(R[:, 3] - R[:, 2]).mean():+.5f})")

w_old = caruana(Xva, y); w_new = caruana_w(Xva, y, wrow)
print("full-data picks (old -> new):")
moved = 0
for n, a, b in zip(names, w_old, w_new):
    if a or b:
        print(f"  {n:24s} {int(a):3d} -> {int(b):3d}")
    moved += abs(a - b)
print(f"total |pick change| {int(moved)} of {2 * 48}; max per family {int(np.abs(w_old - w_new).max())}")
print(f"in-sample weighted AUC old {auc_w(y, Xva @ w_old / 48, wrow):.5f} new {auc_w(y, Xva @ w_new / 48, wrow):.5f}")

# eval check: rebuilt old blend vs board CSV
import polars as pl
from scipy.stats import spearmanr
d = pl.read_csv("submission_team_greedy_tsn.csv"); m = dict(zip(d["rowid"].to_list(), d["predicted_probability"].to_numpy()))
board = np.array([m[r] for r in my_rid.tolist()])
p_old = rk(Xev @ w_old / w_old.sum()); p_new = rk(Xev @ w_new / w_new.sum())
print(f"eval Spearman: rebuilt old vs board {spearmanr(p_old, board).correlation:.6f}; "
      f"new vs board {spearmanr(p_new, board).correlation:.6f}")
if np.abs(w_old - w_new).max() >= 3 or os.environ.get("FORCE"):
    assert len(p_new) == 529390 and np.isfinite(p_new).all()
    out = os.environ.get("OUT", "submission_r5_q10.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write("rowid,predicted_probability\n")
        f.writelines(f"{r},{v:.6g}\n" for r, v in zip(my_rid, p_new))
    print("wrote", out)
np.save("data/r5l_q10_wrow.npy", wrow)
