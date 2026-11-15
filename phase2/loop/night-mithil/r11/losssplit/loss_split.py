#!/usr/bin/env python3
"""Round-N loss split by segment (Adarsh's note coord/notes/2026-11-15_adarsh-to-luka-mithil_r3labels-loss-split.md,
rule fixed there before the labels).  python loss_split.py INPUT_DIR LABELS.csv OURS.csv
Clicked row = x_pred row whose pooled slate has a click. Win = our pick == the clicked item (off-slate pick = loss).
Loss classes (the clicked item when we lost): (a) another of the user's valid past clicks (feedback clicks, valid at the
row time); (b) a fresh item in the top-50 smoothed CTR of the round's feedback (prior 50); (c) any other fresh item.
Segments: warm/cold (valid past click at the row time), the user's row order in the round (1-3 / 4-10 / 11+), hours since
the user's last feedback click (<=48 / 48-96 / 96+, cold = none), pooled slate size (1 / 2-3 / 4+).
Per segment: share of clicked rows, win rate +- user bootstrap SE (500), md5(user) % 2 halves, a/b/c split of losses.
Rule: build a learned model for S only if S >= 10 % of clicked rows AND win(S) <= overall - 2.5 SE(S) AND (b)+(c) >= 50 %
of S's losses. Mostly (a) -> the job is which past click (residual picker / #123). Warm slates mostly size 1 -> cold rows decide."""
import sys, os, json, hashlib
import numpy as np, pandas as pd
INP, LAB, OURS = sys.argv[1:4]
rd = lambda s: pd.read_parquet(f"{INP}/{s}.parquet") if os.path.exists(f"{INP}/{s}.parquet") else pd.read_csv(f"{INP}/{s}.csv")
x = rd("x_pred")[["rowid", "user_id", "timestamp"]].astype({"rowid": str, "user_id": str})
x = x.sort_values(["user_id", "timestamp", "rowid"]); x["order"] = x.groupby("user_id").cumcount() + 1
cat = rd("catalog").astype({"itemID": str})
cat["vf"] = pd.to_numeric(cat.valid_from, errors="coerce").fillna(-np.inf); cat["vt"] = pd.to_numeric(cat.valid_to, errors="coerce").fillna(np.inf)
import glob
parts = sorted(glob.glob(f"{INP}/feedback_long.part*of*.parquet"))
fb = pd.concat([pd.read_parquet(p) for p in parts]) if parts and not os.path.exists(f"{INP}/feedback_long.parquet") else rd("feedback_long")
fb = fb[["user_id", "timestamp", "itemID", "clicked"]].astype({"user_id": str, "itemID": str})
clk = fb[fb.clicked == 1]
g = fb.clicked.mean(); it = fb.groupby("itemID").clicked.agg(["sum", "size"]); ctr = (it["sum"] + 50 * g) / (it["size"] + 50)
TOP50 = set(ctr[ctr.index.isin(set(cat.itemID))].sort_values(ascending=False).index[:50])
L = pd.read_csv(LAB, dtype={"user_id": str, "itemID": str, "event_id": str})
xk = x[~x.duplicated(["user_id", "timestamp"], keep=False)]
e = L.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]].merge(xk, on=["user_id", "timestamp"]).drop_duplicates("rowid")
S = L.merge(e[["event_id", "rowid"]], on="event_id").drop_duplicates(["rowid", "itemID"])
R = e.set_index("rowid")
R["size"] = S.groupby("rowid").size()
R["win"] = S[S.clicked == 1].drop_duplicates("rowid").set_index("rowid").itemID
R = R[R.win.notna()].copy()
R["ours"] = pd.read_csv(OURS, dtype=str).set_index("rowid").itemID.reindex(R.index)
# valid past clicks at the row time, last click time
pc = R.reset_index()[["rowid", "user_id", "timestamp"]].merge(clk.rename(columns={"timestamp": "cts"})[["user_id", "itemID", "cts"]], on="user_id")
pc = pc.merge(cat[["itemID", "vf", "vt"]], on="itemID"); pc = pc[(pc.vf <= pc.timestamp) & (pc.timestamp < pc.vt)]
R["warm"] = R.index.isin(set(pc.rowid))
lastc = clk.groupby("user_id").timestamp.max(); R["h_since"] = (R.timestamp - R.user_id.map(lastc)) / 3600
pcs = set(zip(pc.rowid, pc.itemID))
R["won"] = (R.ours == R.win)
R["cls"] = np.where(R.won, "", np.where([(r, w) in pcs for r, w in zip(R.index, R.win)], "a", np.where(R.win.isin(TOP50), "b", "c")))
R["half"] = [int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in R.user_id]
uu, inv = np.unique(R.user_id, return_inverse=True); BW = np.random.default_rng(0).poisson(1.0, (500, len(uu)))
def rate(m):
    w = R.won.to_numpy(float); s = np.bincount(inv[m], w[m], len(uu)); c = np.bincount(inv[m], minlength=len(uu)).astype(float)
    return s.sum() / c.sum(), ((BW @ s) / np.maximum(BW @ c, 1)).std()
seg = {"all": np.ones(len(R), bool), "warm": R.warm.to_numpy(), "cold": ~R.warm.to_numpy(),
       "order 1-3": (R.order <= 3).to_numpy(), "order 4-10": R.order.between(4, 10).to_numpy(), "order 11+": (R.order >= 11).to_numpy(),
       "h<=48": (R.h_since <= 48).to_numpy(), "h48-96": ((R.h_since > 48) & (R.h_since <= 96)).to_numpy(), "h96+": (R.h_since > 96).to_numpy(),
       "h none (no click)": R.h_since.isna().to_numpy(),
       "slate 1": (R["size"] == 1).to_numpy(), "slate 2-3": R["size"].between(2, 3).to_numpy(), "slate 4+": (R["size"] >= 4).to_numpy()}
W0, _ = rate(seg["all"]); n = len(R)
ONS = set(zip(S.rowid, S.itemID))
print(f"clicked rows {n:,}; overall win {W0:.4f}; ours on slate {np.mean([(r, o) in ONS for r, o in zip(R.index, R.ours)]):.3f}; top-50 CTR items valid {len(TOP50)}")
print(f"{'segment':<18} {'share':>6} {'win':>7} {'SE':>6} {'half0':>6} {'half1':>6} {'losses':>7} {'a':>5} {'b':>5} {'c':>5}  rule")
out = {}
for k, m in seg.items():
    if m.sum() == 0: continue
    w, se = rate(m); h = [R.won[m & (R.half == j).to_numpy()].mean() for j in (0, 1)]
    lo = R[m & ~R.won.to_numpy()]; sp = lo.cls.value_counts(normalize=True).reindex(["a", "b", "c"]).fillna(0)
    share = m.sum() / n; build = k != "all" and share >= 0.10 and w <= W0 - 2.5 * se and sp.b + sp.c >= 0.5
    why = "BUILD learned model" if build else ("" if k == "all" else ("mostly (a): which past click" if sp.a > 0.5 and share >= 0.10 and w <= W0 - 2.5 * se else "-"))
    print(f"{k:<18} {share:6.1%} {w:7.4f} {se:6.4f} {h[0]:6.3f} {h[1]:6.3f} {len(lo):7,} {sp.a:5.1%} {sp.b:5.1%} {sp.c:5.1%}  {why}")
    out[k] = dict(share=share, win=w, se=se, halves=h, losses=len(lo), a=sp.a, b=sp.b, c=sp.c, build=bool(build))
ws = R[R.warm]; print(f"warm clicked slates of size 1: {(ws['size'] == 1).mean():.1%} (note: 'mostly size 1' -> rivals converged, cold rows decide)")
