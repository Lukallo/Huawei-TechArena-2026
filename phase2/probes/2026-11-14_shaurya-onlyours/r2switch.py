"""Describe round-2 mode-4 switches (our r2 offer != mode-2 pick) from the round-2 input: click count of the switched item, rival share."""
import collections, sys, numpy as np, pandas as pd, polars as pl
S = sys.argv[1]  # folder holding venue_data/ from branch luka/round1-labels; run from the repo root
D = f"{S}/r2in/venue_data/round-2/phase-2-round-2-input"
fb = pl.read_parquet(f"{D}/feedback_long.parquet").with_columns(pl.col("timestamp").cast(pl.Int64))
ev = (fb.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("itemID").alias("items"),
      pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("clk")).sort(["timestamp", "event_id"]))
cat = pl.read_parquet(f"{D}/catalog.parquet"); vf = dict(zip(cat["itemID"], cat["valid_from"])); vt = dict(zip(cat["itemID"], cat["valid_to"]))
x1 = pl.read_csv("data/round-1/phase-2-round-1-input/x_pred.csv").join(pl.read_csv(f"{S}/r2in/venue_data/round-1/r1_ours_submitted_model_r1sf.csv"), on="rowid")
o1 = {(u, t): i for u, t, i in x1.select("user_id", "timestamp", "itemID").iter_rows()}
U = collections.defaultdict(lambda: {"clk": [], "np": 0, "rs": collections.Counter(), "po": collections.Counter()})
for u, t, items, c in zip(ev["user_id"], ev["timestamp"], ev["items"], ev["clk"]):
    s = U[u]
    if t >= 1736380800:
        o = o1.get((u, t)); s["np"] += 1
        if o: s["po"][o] += 1
        for it in set(items):
            if it != o: s["rs"][it] += 1
    if c is not None: s["clk"].append((t, c))
x2 = pd.read_csv(f"{D}/x_pred.csv").merge(pd.read_csv(f"{S}/r2in/venue_data/round-2/r2_ours_submitted_model_r2m4.csv"), on="rowid")
rows = []
for u, t, o in zip(x2.user_id, x2.timestamp, x2.itemID):
    s = U.get(u)
    if not s or not s["clk"]: continue
    cnt = collections.Counter(); last = {}
    for ts, it in s["clk"]:
        if it in vf and vf[it] <= t < vt[it]: cnt[it] += 1; last[it] = ts
    if not cnt: continue
    m2 = max(cnt, key=lambda i: (cnt[i], last[i]))
    inf = s["np"] - s["po"][o]
    rows.append(dict(user=u, sw=o != m2, k=cnt.get(o, 0), m2k=cnt[m2], rsh=s["rs"][o] / inf if inf > 0 else np.nan,
                     rsh_m2=s["rs"][m2] / max(s["np"] - s["po"][m2], 1), r1ours=s["po"][o] > 0))
R = pd.DataFrame(rows); W = R[R.sw]
print(f"warm rows {len(R):,}; switched {len(W):,} ({100*W.shape[0]/len(R):.1f} %)")
print("switched item click count:", W.k.clip(upper=3).value_counts(normalize=True).sort_index().round(3).to_dict())
print("mode-2 item click count on switched rows:", W.m2k.clip(upper=3).value_counts(normalize=True).sort_index().round(3).to_dict())
print("switched item rival share (round-1 rows where we did not offer it):", W.rsh.describe().round(3).to_dict())
print("share with rival share 0:", round((W.rsh == 0).mean(), 3), " n/a:", round(W.rsh.isna().mean(), 3), "; we offered switched item in r1:", round(W.r1ours.mean(), 3))
print("mode-2 pick rival share on switched rows: mean", round(W.rsh_m2.mean(), 3))
