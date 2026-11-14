#!/usr/bin/env python3
"""#72 step 1: turn a round's input folder into a time-split "mock round" that our real solution can run on.

  python tanmai/make_holdout.py data/round-1/phase-2-round-1-input /tmp/ho --holdout-hours 24

Writes:
  /tmp/ho/data/    feedback.jsonl (the TRAIN part only), catalog.csv, x_pred.csv, round_config.json
                   -> a normal round folder: build_zip.sh / dump_preds.py run on it unchanged (lane A).
  /tmp/ho/labels.csv   rowid, user_id, timestamp, clicked_item, displayed (kept OUTSIDE data/, so no leak)

Split: feedback events at or after (last feedback time - holdout) are held out. Each held-out event WITH a click
becomes one x_pred row. Histories are frozen at the cut, like the real round (feedback ends, then 5 days of rows).
Catalogue: every item in catalog.csv or in the feedback, valid from 0 with no end. The real catalogue's windows
start at the prediction window, so they don't apply to held-out (earlier) times.
Stdlib only.
"""
import argparse
import csv
import json
import os


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--holdout-hours", type=float, default=24.0)
    a = ap.parse_args(argv)

    # read every feedback event (one JSON object per line)
    events = [json.loads(line) for line in open(os.path.join(a.data_dir, "feedback.jsonl"), encoding="utf-8")
              if line.strip()]
    # the cut time: everything from here on is the hidden "exam"
    t_end = max(e["timestamp"] for e in events)
    cut = t_end - a.holdout_hours * 3600
    train = [e for e in events if e["timestamp"] < cut]
    hold = [e for e in events if e["timestamp"] >= cut and e.get("clicked_item")]

    # item universe: the real catalogue plus anything seen in feedback (so no pick is "off-catalogue")
    items = []
    with open(os.path.join(a.data_dir, "catalog.csv"), encoding="utf-8-sig", newline="") as f:
        items += [r["itemID"] for r in csv.DictReader(f)]
    for e in events:
        items += list(e.get("displayed_items") or []) + ([e["clicked_item"]] if e.get("clicked_item") else [])
    items = list(dict.fromkeys(items))   # dedupe, keep order

    d = os.path.join(a.out_dir, "data")
    os.makedirs(d, exist_ok=True)
    # train feedback, same format as the organisers'
    with open(os.path.join(d, "feedback.jsonl"), "w", encoding="utf-8") as f:
        for e in train:
            f.write(json.dumps(e) + "\n")
    # open-ended catalogue
    with open(os.path.join(d, "catalog.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["itemID", "valid_from", "valid_to"])
        w.writerows([i, 0, ""] for i in items)
    # x_pred rows + their answers (answers go outside data/)
    with open(os.path.join(d, "x_pred.csv"), "w", newline="", encoding="utf-8") as fx, \
            open(os.path.join(a.out_dir, "labels.csv"), "w", newline="", encoding="utf-8") as fl:
        wx, wl = csv.writer(fx), csv.writer(fl)
        wx.writerow(["rowid", "user_id", "timestamp"])
        wl.writerow(["rowid", "user_id", "timestamp", "clicked_item", "displayed"])
        for k, e in enumerate(hold):
            rid = f"h{k:07d}"
            wx.writerow([rid, e["user_id"], e["timestamp"]])
            wl.writerow([rid, e["user_id"], e["timestamp"], e["clicked_item"], "|".join(e["displayed_items"])])
    # minimal round_config (solution.py reads its file names and window if present)
    cfg = {"round_id": "holdout", "n_rows": len(hold), "window": [int(cut), int(t_end) + 1],
           "x_pred_file": "x_pred.csv", "catalog_file": "catalog.csv",
           "note": f"#72 time-split mock round, holdout {a.holdout_hours} h"}
    json.dump(cfg, open(os.path.join(d, "round_config.json"), "w"), indent=1)
    print(f"cut {int(cut)}: train {len(train)} events, holdout {len(hold)} click rows, catalogue {len(items)} items "
          f"-> {d}, labels {os.path.join(a.out_dir, 'labels.csv')}")


if __name__ == "__main__":
    main()
