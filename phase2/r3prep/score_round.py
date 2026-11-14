"""Realised score of prediction CSVs on a round's labels: share of clicked x_pred rows where our item == clicked item,
paired difference vs the FIRST file with a user-bootstrap SE, and the split new / known users.
Usage: score_round.py ROUND_INPUT_DIR LABELS_CSV PRED1.csv [PRED2.csv ...]
Checked on round 2: r2ad 42.40, r3 missdecay 50.74 (matches the official-scale agent)."""
import sys, json, hashlib, numpy as np, pandas as pd
inp, labf, preds = sys.argv[1], sys.argv[2], sys.argv[3:]
lab = pd.read_csv(labf, dtype={"timestamp": np.int64})
x = pd.read_csv(f"{inp}/x_pred.csv", dtype={"timestamp": np.int64})
seen = set(pd.read_csv(f"{inp}/feedback_long.csv", usecols=["user_id"]).user_id)
ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"), clicked=("clicked", "max"))
ck = lab[lab.clicked == 1][["event_id", "itemID"]].rename(columns={"itemID": "ci"})
ev = ev.reset_index().merge(ck, on="event_id", how="left").merge(x, on=["user_id", "timestamp"], how="inner")
c = ev[ev.clicked == 1].reset_index(drop=True)
c["new"] = ~c.user_id.isin(seen)
print(f"x_pred rows matched {len(ev)} / {len(x)}, clicked {len(c)}, new-user clicked rows {int(c.new.sum())}")
ref = None
for f in preds:
    p = pd.read_csv(f, dtype=str).rename(columns={"itemID": "ours"})
    m = c.merge(p, on="rowid", how="left")
    h = (m.ours == m.ci).to_numpy(float)
    if ref is None: ref = h
    d = h - ref
    g = pd.DataFrame({"u": m.user_id, "d": d}).groupby("u").d.sum().to_numpy()
    idx = np.random.default_rng(0).integers(0, len(g), (400, len(g)))
    se = (g[idx].sum(1) / len(m) * 100).std()
    nw = m.new.to_numpy()
    hf = m.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2).to_numpy()
    h0, h1 = d[hf == 0].mean() * 100, d[hf == 1].mean() * 100
    flag = "  <-- PASSES (>2 SE, both halves +)" if d.mean() * 100 > 2 * se and h0 > 0 and h1 > 0 and se > 0 else ""
    print(f"{f.replace(chr(92),'/').split('/')[-1]:28s} all {h.mean()*100:6.2f}  new {h[nw].mean()*100:6.2f}  known {h[~nw].mean()*100:6.2f}"
          f"  diff {d.mean()*100:+.2f} (SE {se:.2f}) halves {h0:+.2f}/{h1:+.2f}{flag}")
