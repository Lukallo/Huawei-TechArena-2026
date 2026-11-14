"""Round labels (long CSV: event_id,user_id,timestamp,itemID,clicked) -> feedback.jsonl rows
(event_id, user_id, timestamp, displayed_items, clicked_item|null), for build_zip.sh EXTRA_EVENTS / prepare --events.
usage: labels_to_jsonl.py LABELS.csv OUT.jsonl"""
import sys, json, pandas as pd
lab = pd.read_csv(sys.argv[1], dtype={"event_id": str, "user_id": str, "itemID": str})
lab = lab.sort_values(["timestamp", "event_id"], kind="stable")
n = 0
with open(sys.argv[2], "w") as o:
    for e, g in lab.groupby("event_id", sort=False):
        c = g.itemID[g.clicked == 1]
        o.write(json.dumps({"event_id": e, "user_id": g.user_id.iloc[0], "timestamp": int(g.timestamp.iloc[0]),
                            "displayed_items": list(dict.fromkeys(g.itemID)),
                            "clicked_item": c.iloc[0] if len(c) else None}) + "\n")
        n += 1
print(f"{n} events -> {sys.argv[2]}")
