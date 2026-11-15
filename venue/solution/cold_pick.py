#!/usr/bin/env python3
"""Recommend solution.py's `cold_items` list for a new round from the PREVIOUS round's labels.

  python venue/solution/cold_pick.py NEW_IN PREV_LABELS (--prev-in PREV_IN | --prev-window A B) [--min-slates 200]
         [--top 10] [--keep 3]

NEW_IN       the new round's input folder (catalog.csv, x_pred.csv; round_config.json window if present)
PREV_LABELS  the previous round's labels (event_id,user_id,timestamp,itemID,clicked; long format, .csv or .csv.gz)
--prev-in    the previous round's input folder: its round_config.json window is the previous round's window and its
             feedback.jsonl users are the "seen" users (cold = no event there, as solution.py's seen_users)
--prev-window A B   instead: the previous round's window [A, B); cold = no label event before A

Clicked slates = previous-window events with exactly one clicked item. For each item on a clicked slate of a cold user:
slates = how many such slates it was on, wins = how often it was the click, share = wins / slates (SE binomial).
Items with >= --min-slates slates, ranked by share, are kept if they are in the new catalogue and valid at some
x_pred row's time; `cold_items` = the first --keep of them (best first). Prints a table and the JSON for config.json.
Caveat: a high share on few slates is a winner's-curse risk; check the days split (--split-day) before trusting it.
"""
import argparse
import json
import math
import os
import sys

import pandas as pd


def window_of(d):
    p = os.path.join(d, "round_config.json")
    if os.path.exists(p):
        w = json.load(open(p)).get("window")
        if w and len(w) == 2:
            return float(w[0]), float(w[1])
    t = pd.read_csv(os.path.join(d, "x_pred.csv"), usecols=["timestamp"])["timestamp"].astype(float)
    return float(t.min()), float(t.max()) + 1


def feedback_users(d):
    us = set()
    with open(os.path.join(d, "feedback.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    u = json.loads(line).get("user_id")
                except ValueError:
                    continue
                if u is not None:
                    us.add(u)
    return us


def item_table(lab, cold_users, a, b):
    w = lab[(lab.timestamp >= a) & (lab.timestamp < b)]
    w = w[w.user_id.isin(cold_users)]
    nclk = w.groupby("event_id").clicked.transform("sum")
    w = w[nclk == 1]
    g = w.groupby("itemID").agg(slates=("event_id", "nunique"), wins=("clicked", "sum"))
    g["share"] = g.wins / g.slates
    g["se"] = (g.share * (1 - g.share) / g.slates).map(math.sqrt)
    return g, int(w.event_id.nunique())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("new_in")
    ap.add_argument("prev_labels")
    ap.add_argument("--prev-in")
    ap.add_argument("--prev-window", nargs=2, type=float)
    ap.add_argument("--min-slates", type=int, default=200)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--split-day", type=float, default=None,
                    help="also show shares before / after this many days into the previous window (hold-out check)")
    a = ap.parse_args(argv)
    if not a.prev_in and not a.prev_window:
        ap.error("give --prev-in or --prev-window")
    lab = pd.read_csv(a.prev_labels, dtype={"event_id": str, "user_id": str, "itemID": str})
    if a.prev_window:
        pa, pb = a.prev_window
        cold_users = set(lab.user_id) - set(lab.user_id[lab.timestamp < pa])
    else:
        pa, pb = window_of(a.prev_in)
        cold_users = set(lab.user_id) - feedback_users(a.prev_in)
    g, n_sl = item_table(lab, cold_users, pa, pb)
    print(f"previous window [{pa:.0f}, {pb:.0f}): {len(cold_users)} cold users, {n_sl} clicked cold slates, "
          f"{len(g)} items on them")
    if a.split_day:
        cut = pa + a.split_day * 86400
        g1, n1 = item_table(lab, cold_users, pa, cut)
        g2, n2 = item_table(lab, cold_users, cut, pb)
        g = g.join(g1[["share", "slates"]].add_suffix("_early")).join(g2[["share", "slates"]].add_suffix("_late"))
        print(f"split at day {a.split_day:g}: {n1} early / {n2} late clicked cold slates")

    # new catalogue: valid at any x_pred row's time; also the share of rows it is valid for
    cat = pd.read_csv(os.path.join(a.new_in, "catalog.csv"), dtype={"itemID": str})
    xt = pd.read_csv(os.path.join(a.new_in, "x_pred.csv"), usecols=["timestamp"])["timestamp"].astype(float).values
    vf = pd.to_numeric(cat.valid_from, errors="coerce").fillna(-math.inf).values
    vt = pd.to_numeric(cat.valid_to, errors="coerce").fillna(math.inf).values
    import numpy as np
    xs = np.sort(xt)
    rows_valid = {}
    for it, f, e in zip(cat.itemID.values, vf, vt):
        n = int(np.searchsorted(xs, e, "left") - np.searchsorted(xs, f, "left"))   # rows with f <= t < e
        rows_valid[it] = rows_valid.get(it, 0) + max(n, 0)
    nw, nwb = window_of(a.new_in)
    print(f"new round: window [{nw:.0f}, {nwb:.0f}), {cat.itemID.nunique()} catalogue items, {len(xt)} x_pred rows")

    g = g[g.slates >= a.min_slates].sort_values(["share", "slates"], ascending=False)
    g["rows_valid_new"] = [min(rows_valid.get(i, 0), len(xt)) / max(len(xt), 1) for i in g.index]
    g["keep"] = g.rows_valid_new > 0
    pd.set_option("display.width", 200)
    print(f"\nitems with >= {a.min_slates} clicked cold slates, best win share first (rows_valid_new = share of the new "
          f"round's x_pred rows at which the item is valid):")
    print(g.head(a.top).to_string(float_format=lambda v: f"{v:.3f}"))
    keep = [i for i in g.index[g.keep]][: a.keep]
    print("\ncold_items (config.json settings):")
    print(json.dumps({"cold_items": keep}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
