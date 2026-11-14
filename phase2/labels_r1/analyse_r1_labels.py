#!/usr/bin/env python3
"""Round-1 labels review: reproduce our realised score and score a-priori re-offer rules on the pooled slates.

    python phase2/labels_r1/analyse_r1_labels.py [ROUND_INPUT_DIR] [LABELS_CSV_or_.gz] [OURS_CSV]

Defaults: data/round-1/phase-2-round-1-input, venue_data/round-1/phase-2-round-1-labels.csv.gz,
venue_data/round-1/r1_ours_submitted_model_r1sf.csv. Score = 100 * P(our item == clicked | the slate has a click).
A rule's pick is scored exactly when it is already on the slate (merged duplicates: the slate does not change);
rows where it is not on the slate are reported separately (lower bound counts them as losses). ~1 min on a laptop.
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "data/round-1/phase-2-round-1-input"
LAB = sys.argv[2] if len(sys.argv) > 2 else "venue_data/round-1/phase-2-round-1-labels.csv.gz"
OURS = sys.argv[3] if len(sys.argv) > 3 else "venue_data/round-1/r1_ours_submitted_model_r1sf.csv"
W0 = 1736380800                                   # round-1 window start (the labels file also holds earlier feedback)

lab = pd.read_csv(LAB, dtype={"event_id": str, "user_id": str, "itemID": str})
r = lab[lab.timestamp >= W0]
x = pd.read_csv(f"{D}/x_pred.csv", dtype=str)
x["timestamp"] = x.timestamp.astype(int)
ev = r.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"), size=("itemID", "size"))
ev["clicked_item"] = r[r.clicked == 1].set_index("event_id").itemID
m = x.merge(ev.reset_index(), on=["user_id", "timestamp"], how="left").drop_duplicates("rowid")
m["slate"] = m.event_id.map(r.groupby("event_id").itemID.apply(set))
m["ours"] = m.rowid.map(pd.read_csv(OURS, dtype=str).set_index("rowid").itemID)
mc = m[m.clicked_item.notna()]
print(f"events {len(ev)}, x_pred matched {m.event_id.notna().mean():.2%}, slate size mean {ev['size'].mean():.2f}, "
      f"clicked {len(mc) / len(m):.3f}")
print(f"ours: score {100 * (mc.ours == mc.clicked_item).mean():.2f}; random slate item {100 * (1 / mc['size']).mean():.2f}")

cat = pd.read_csv(f"{D}/catalog.csv", dtype={"itemID": str}).set_index("itemID")
vf, vt = cat.valid_from.to_dict(), cat.valid_to.to_dict()
fb = pd.read_json(f"{D}/feedback.jsonl", lines=True, dtype=False)
clk = fb[fb.clicked_item.notna()].sort_values("timestamp")
uh = {u: list(zip(d.clicked_item, d.timestamp)) for u, d in clk.groupby("user_id")}
hist = {u: {i for i, _ in h} for u, h in uh.items()}
print(f"winner was a pre-round past click of the user: "
      f"{np.mean([w in hist.get(u, set()) for w, u in zip(mc.clicked_item, mc.user_id)]):.1%}")


def recent(u, t):
    h = [i for i, ts in uh.get(u, []) if i in vf and vf[i] <= t < vt[i]]
    return h[-1] if h else None


pick = [recent(u, t) or o for u, t, o in zip(mc.user_id, mc.timestamp, mc.ours)]
ins = np.array([p in s for p, s in zip(pick, mc.slate)])
win = np.array([p == w for p, w in zip(pick, mc.clicked_item)])
print(f"rule 'most recent valid past click, else ours': on slate {ins.mean():.1%}, "
      f"score on-slate rows {100 * win[ins].mean():.2f}, lower bound {100 * win.mean():.2f}")
