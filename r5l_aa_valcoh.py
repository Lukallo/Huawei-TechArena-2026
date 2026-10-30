#!/usr/bin/env python3
"""Q0: our VAL_DAY=4 AUC on ACTOR-ALCHEMIST's Jan24 audit cohorts (same 47,928 events), next to theirs.

Their Jan24 split (first event per user in [Jan24, Jan27), 47,928 events) is our VAL_DAY=4 split, so the
numbers in data/aa/repo/.../final_v31/audit_24.json are directly comparable with ours on these rows.
Reuses team_greedy.py's family loading (exec of its top half), refits Caruana weights on all events, and saves
the team val blend to data/aa/team_va.npy (in ovn_Rva order, restricted to team_greedy's kept rows) and the
eval blend to data/aa/team_ev.npy (our eval-row order).
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

src = open("team_greedy.py", encoding="utf-8").read()
exec(src[:src.index("nE = len(y)")])            # defines fams, names, Xva, Xev, y, keep, mR, my_rid, caruana, rk

w = caruana(Xva, y)
print("team weights:", {n: int(c) for n, c in zip(names, w) if c})
pva = Xva @ w / w.sum(); pev = rk(Xev @ w / w.sum())
print(f"team val AUC (in-sample weights) {roc_auc_score(y, pva):.5f}")
E = np.load("data/eval.npz"); Rv = np.load("data/final_Rev.npy")
team_ev = np.empty(len(Rv)); team_ev[Rv] = pev
np.save("data/aa/team_va.npy", pva); np.save("data/aa/team_ev.npy", team_ev); np.save("data/aa/team_va_keep.npy", keep)

import polars as pl
d = pl.read_csv("submission_team_greedy_tsn.csv"); m = dict(zip(d["rowid"].to_list(), d["predicted_probability"].to_numpy()))
board = np.array([m[r] for r in E["r_rowid"].tolist()])
from scipy.stats import spearmanr
print(f"rebuilt team eval vs board CSV Spearman {spearmanr(team_ev, board).correlation:.5f}")

# cohorts on our rows
X = np.load("data/pt2tsf20_Xva.npy", mmap_mode="r"); cols = open("data/pt2tsf20_cols.txt").read().split()
g = lambda c: np.asarray(X[:, cols.index(c)])[keep]
hl, hrs, uimp = g("h_len"), g("hrs_since_cut"), g("u_imp")
tsf = np.load("data/pt2tsf20_pva_lgb.npy")[keep]
ev = np.repeat(np.arange(len(y) // 10), 10)
dt = None
try:
    dt = g("e_dt")
except ValueError:
    pass
coh = {"all": np.ones(len(y), bool), "known_user (u_imp>0)": uimp > 0, "new_user (u_imp=0)": uimp == 0,
       "empty_history": hl == 0, "short_history 1-4": (hl >= 1) & (hl < 5), "history5_19": (hl >= 5) & (hl < 20),
       "history20": hl >= 20, "delay0_24": hrs < 24, "delay24_48": (hrs >= 24) & (hrs < 48), "delay48plus": hrs >= 48}
aud = json.load(open("data/aa/repo/full_project/archive/competition/final_v31/audit_24.json"))
theirs = {"all": aud["new_auc"], **{k: v["new_auc"] for k, v in aud["cohorts"].items()}}
tmap = {"known_user (u_imp>0)": "known_user", "new_user (u_imp=0)": "new_user", "short_history 1-4": "short_history"}
print(f"\n{'cohort':22s} events   AA V31   our tsf20 LGB   our team    team-AA")
lines = []
for k, msk in coh.items():
    t = theirs.get(tmap.get(k, k)); ne = msk.sum() // 10
    a1 = roc_auc_score(y[msk], tsf[msk]); a2 = roc_auc_score(y[msk], pva[msk])
    line = f"{k:22s} {ne:6d}   {t:.4f}   {a1:.4f}          {a2:.4f}     {a2 - t:+.4f}"
    print(line); lines.append(line)
open("data/aa/valcoh.txt", "w").write("\n".join(lines) + "\n")
