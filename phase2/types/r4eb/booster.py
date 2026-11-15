"""#164 EB booster for r4fast (Adarsh). Drop next to r4fast's solution.py; r4fast calls adjust() through its booster hook
(time-boxed; crash / timeout / invalid item -> the rule's pick stands). numpy/pandas only.

EB: for each (user, past-clicked item), n = displays of the item to the user in events AFTER the user's first click of it,
k = clicks among those. p = (k + kappa*mu) / (n + kappa); mu = sum k / sum n, kappa fitted by beta-binomial ML (grid 1..300).
Override ONLY where EB has evidence: warm rows whose user has n > 0 for at least one past click valid at the row time.
Then offer the valid past click with max p (ties -> most recent click). Rows without such evidence keep r4fast's pick.
Env EB_MIN_N (default 1): minimum re-shows on some valid candidate before EB overrides a row.
Env EB_DELTA (default 0): override only if p(EB pick) - p(rule pick) >= delta (rule pick must be a past click).
Env EB_KMULT (default 1): multiply the fitted kappa (stronger prior)."""
import os, time
from math import lgamma
import numpy as np
import pandas as pd


def _load(d):
    p = os.path.join(d, "feedback_long.parquet")
    fb = pd.read_parquet(p, columns=["event_id", "user_id", "timestamp", "itemID", "clicked"]) if os.path.exists(p) \
        else pd.read_csv(os.path.join(d, "feedback_long.csv"), usecols=["event_id", "user_id", "timestamp", "itemID", "clicked"])
    p = os.path.join(d, "x_pred.parquet")
    x = pd.read_parquet(p) if os.path.exists(p) else pd.read_csv(os.path.join(d, "x_pred.csv"))
    cat = pd.read_csv(os.path.join(d, "catalog.csv"))
    return fb, x, cat


def adjust(data_dir, picks_df, deadline):
    t0 = time.time()
    fb, x, cat = _load(data_dir)
    fb = fb.astype({"user_id": str, "itemID": str})
    fb["clicked"] = fb["clicked"].fillna(0).astype(int)
    x = x.astype({"rowid": str, "user_id": str})
    cl = fb[fb.clicked == 1]
    pc = cl.groupby(["user_id", "itemID"]).timestamp.agg(ft="min", lt="max").reset_index()   # first / last click
    rs = fb[["user_id", "itemID", "timestamp", "clicked"]].merge(pc[["user_id", "itemID", "ft"]], on=["user_id", "itemID"])
    rs = rs[rs["timestamp"] > rs["ft"]]
    nk = rs.groupby(["user_id", "itemID"]).clicked.agg(n="size", k="sum").reset_index()
    if not len(nk) or time.time() > deadline - 5:
        return picks_df.iloc[0:0]
    mu = min(max(float(nk.k.sum()) / float(nk.n.sum()), 1e-3), 0.999)
    pr = nk.groupby(["n", "k"]).size().reset_index(name="w")
    lg = np.vectorize(lgamma)
    nn, kk, ww = pr.n.values.astype(float), pr.k.values.astype(float), pr.w.values.astype(float)

    def ll(kap):
        a, b = kap * mu, kap * (1 - mu)
        return float((ww * (lg(a + kk) + lg(b + nn - kk) - lg(a + b + nn) - lg(a) - lg(b) + lg(a + b))).sum())
    kap = max(range(1, 301), key=ll) * float(os.environ.get("EB_KMULT", "1"))
    pc = pc.merge(nk, on=["user_id", "itemID"], how="left").fillna({"n": 0, "k": 0})
    pc["p"] = (pc.k + kap * mu) / (pc.n + kap)
    vf = dict(zip(cat.itemID.astype(str), cat.valid_from)); vt = dict(zip(cat.itemID.astype(str), cat.valid_to))
    pc = pc[pc.itemID.isin(vf)]
    pc["vf"] = pc.itemID.map(vf); pc["vt"] = pc.itemID.map(vt)
    pc = pc.sort_values(["user_id", "p", "lt"], ascending=[True, False, False])   # best first, ties -> most recent
    min_n = float(os.environ.get("EB_MIN_N", "1"))
    U = {u: (g.itemID.values, g.vf.values, g.vt.values, g.n.values) for u, g in pc.groupby("user_id", sort=False)}
    delta = float(os.environ.get("EB_DELTA", "0"))
    P = dict(zip(zip(pc.user_id.values, pc.itemID.values), pc.p.values))
    rule = dict(zip(picks_df.rowid.astype(str).values, picks_df.itemID.astype(str).values))
    xr = x[x.user_id.isin(U)]
    rows, items = [], []
    for rid, u, t in zip(xr.rowid.values, xr.user_id.values, xr.timestamp.values):
        its, a, b, n = U[u]
        v = (a <= t) & (t < b)
        if not v.any() or n[v].max() < min_n:
            continue
        j = int(np.argmax(v)); best = its[j]
        if delta > 0:
            rp = P.get((u, rule.get(rid)))
            if rp is None or P[(u, best)] - rp < delta:
                continue
        rows.append(rid); items.append(best)
    print(f"[eb-booster] mu {mu:.4f} kappa {kap} user-items with re-shows {len(nk)}; override rows {len(rows)} "
          f"({time.time() - t0:.1f}s)", flush=True)
    return pd.DataFrame({"rowid": rows, "itemID": items})
