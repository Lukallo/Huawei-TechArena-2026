#!/usr/bin/env python3
"""Build-time step of build_zip.sh: venue round data -> the market format venue/build.py trains on, plus the files
solution.py reads next to itself. Reads everything through solution.py's COLS / FILES (one column map).

  python venue/solution/prepare.py DATA_DIR MARKET_OUT EXTRAS_OUT [--events PATH ...]

Training rows come from the event JSONL (organisers' facts 13 Nov: event_id, user_id, timestamp, displayed_items =
the pooled slate of every team, clicked_item = null for no click): one row per displayed item, clicked = 1 for the
clicked one. Cumulative snapshots are deduplicated by event_id. --events adds more JSONL files / folders (e.g. an
older release) to DATA_DIR's.
MARKET_OUT  history.parquet (event_id, user_id, item_id, timestamp, clicked; dense int ids, epoch seconds),
            catalogue.parquet (item_id: every dense id)
The build STOPS ("!!", exit 1) when more than PREPARE_MAX_OFFCAT (default 0.03) of the displayed impressions are not
catalogue items: the slates changed shape and training would be on junk keys (#93; real round 1: 0.28 %).
EXTRAS_OUT  item_ids.json   dense model id -> item key (catalogue items first, then event-only items)
            popular.json    item keys by clicks in the last 7 days, then all clicks (top 1000)
            prep.json       counts and the columns used
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import solution as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("market_out")
    ap.add_argument("extras_out")
    ap.add_argument("--events", action="append", default=[])
    a = ap.parse_args()
    os.makedirs(a.market_out, exist_ok=True)
    os.makedirs(a.extras_out, exist_ok=True)
    cat, cf = S.read_catalog(a.data)
    evs, info = S.read_events([a.data] + a.events)
    if not info["events"]:
        raise SystemExit(f"!! no events in {info['files']} (looked for {S.FILES['events']}): edit FILES / COLS")
    for k in ("user", "displayed", "ts"):
        if not info["cols"] or info["cols"].get(k) is None:
            raise SystemExit(f"!! events have no {k} field (looked for {S.COLS['events'][k]}); found {info['cols']}")
    keys = list(cat.keys)
    idx = dict(cat.index)
    users = {}
    E, U, I, T, C = [], [], [], [], []
    n_skip = n_disp = n_off = 0
    slate_len = []
    n_cat = len(keys)
    for e, (u, t, disp, c) in enumerate(zip(evs["user"], evs["t"].tolist(), evs["displayed"], evs["clicked"])):
        if u is None or t != t:
            n_skip += 1
            continue
        uu = users.setdefault(u, len(users))
        items = list(dict.fromkeys(disp))                  # pooled slate: an item offered by several teams once
        n_slate = len(items)
        slate_len.append(n_slate)
        n_disp += n_slate
        if c is not None and c not in items:
            items.append(c)
        for k, it in enumerate(items):
            if it not in idx:
                j = cat.lookup(it)                         # a catalogue item spelled differently (' 1005' vs 1005)
                if j >= 0:
                    idx[it] = j
                else:
                    idx[it] = len(keys)
                    keys.append(it)
            n_off += k < n_slate and idx[it] >= n_cat      # a displayed impression that is not a catalogue item
            E.append(e)
            U.append(uu)
            I.append(idx[it])
            T.append(int(np.floor(t)))
            C.append(1 if it == c else 0)
    off = n_off / max(n_disp, 1)
    max_off = float(os.environ.get("PREPARE_MAX_OFFCAT", "0.03"))
    sl = np.array(slate_len or [0])
    shape = {"slate_len_min_med_max": [int(sl.min()), float(np.median(sl)), int(sl.max())],
             "displayed_not_in_catalog": round(off, 4)}
    if off > max_off:
        raise SystemExit(f"!! {off:.1%} of displayed impressions are not in {cf} ({n_off}/{n_disp}; limit "
                         f"{max_off:.0%}, real round 1 was 0.28%): displayed_items changed shape? {shape} "
                         f"first slate as read: {next((d for d in evs['displayed'] if d), [])[:4]}. Fix "
                         f"_list_items / COLS in solution.py, or set PREPARE_MAX_OFFCAT if this is expected")
    h = pl.DataFrame({"event_id": np.array(E, np.int64), "user_id": np.array(U, np.int64),
                      "item_id": np.array(I, np.int64), "timestamp": np.array(T, np.int64),
                      "clicked": np.array(C, np.int8)}).sort(["timestamp", "event_id", "item_id"])
    if not h.height or not h["clicked"].sum():
        raise SystemExit(f"!! no training rows with a click ({h.height} rows): check COLS['events']")
    h.write_parquet(os.path.join(a.market_out, "history.parquet"))
    pl.DataFrame({"item_id": np.arange(len(keys), dtype=np.int64)}).write_parquet(
        os.path.join(a.market_out, "catalogue.parquet"))
    json.dump(keys, open(os.path.join(a.extras_out, "item_ids.json"), "w"))
    cl = h.filter(pl.col("clicked") == 1)
    tmax = int(cl["timestamp"].max())
    rec = cl.filter(pl.col("timestamp") >= tmax - 7 * 86400)["item_id"].value_counts(sort=True)["item_id"].to_list()
    allc = cl["item_id"].value_counts(sort=True)["item_id"].to_list()
    pop = [keys[i] for i in dict.fromkeys(rec + allc)][:1000]
    json.dump(pop, open(os.path.join(a.extras_out, "popular.json"), "w"))
    out = {"catalog_file": cf, "catalog_cols": cat.cols_used, "catalog_items": cat.n, "catalog_id_kind": cat.kind,
           "events": info, "events_skipped": n_skip, "history_rows": h.height, "users": len(users),
           "items_dense": len(keys), "clicks": int(h["clicked"].sum()), **shape,
           "events_with_click": round(int(h["clicked"].sum()) / max(len(slate_len), 1), 4),
           "history_md5": hashlib.md5(open(os.path.join(a.market_out, "history.parquet"), "rb").read()).hexdigest()}
    json.dump(out, open(os.path.join(a.extras_out, "prep.json"), "w"), indent=1, default=str)
    print("prepare: " + json.dumps({k: v for k, v in out.items() if k != "events"}, default=str)
          + f" events {info['events']} (dup {info['duplicates']}, bad {info['bad_lines']}) cols {info['cols']}",
          flush=True)


if __name__ == "__main__":
    main()
