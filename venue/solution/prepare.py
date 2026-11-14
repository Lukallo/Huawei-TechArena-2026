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

RECENT_S = 86400.0      # the off-catalogue guard looks at the last day of feedback only
MAX_OFFCAT = 0.20       # above this share of unknown displayed ids there: stop (env PREPARE_MAX_OFFCAT overrides)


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
    n_cat = len(keys)                                      # dense ids < n_cat are catalogue items
    users = {}
    E, U, I, T, C = [], [], [], [], []
    n_skip = 0
    tt = [t for t in evs["t"].tolist() if t == t]
    t_recent = (max(tt) - RECENT_S) if tt else float("inf")
    n_recent = n_recent_off = n_all_off = 0
    slate_len = []
    for e, (u, t, disp, c) in enumerate(zip(evs["user"], evs["t"].tolist(), evs["displayed"], evs["clicked"])):
        if u is None or t != t:
            n_skip += 1
            continue
        uu = users.setdefault(u, len(users))
        items = list(dict.fromkeys(disp))                  # pooled slate: an item offered by several teams once
        slate_len.append(len(items))
        if c is not None and c not in items:
            items.append(c)
        for it in items:
            if it not in idx:
                j = cat.lookup(it)                         # a catalogue item spelled differently (' 1005' vs 1005)
                if j >= 0:
                    idx[it] = j
                else:
                    idx[it] = len(keys)
                    keys.append(it)
            off = idx[it] >= n_cat
            n_all_off += off
            if t >= t_recent:
                n_recent += 1
                n_recent_off += off
            E.append(e)
            U.append(uu)
            I.append(idx[it])
            T.append(int(np.floor(t)))
            C.append(1 if it == c else 0)
    # Shape guard (#93): if displayed_items / clicked_item change format (dicts, prefixed ids, ...), every slate entry
    # becomes an unknown key and the model trains on junk WITHOUT failing. Old events naturally hold expired items
    # (feedback is cumulative), so measure only the last RECENT_S of feedback. Round 1: 0.17 % off-catalogue there.
    offcat_recent = n_recent_off / n_recent if n_recent else 0.0
    max_off = float(os.environ.get("PREPARE_MAX_OFFCAT", MAX_OFFCAT))
    sl = np.array(slate_len or [0])
    shape = {"slate_len_min": int(sl.min()), "slate_len_median": float(np.median(sl)), "slate_len_max": int(sl.max()),
             "click_share": round(sum(c is not None for c in evs["clicked"]) / max(len(evs["clicked"]), 1), 4),
             "offcat_recent": round(offcat_recent, 4), "offcat_all": round(n_all_off / max(len(I), 1), 4)}
    if offcat_recent > max_off:
        ex = [k for k in keys[n_cat:n_cat + 3]]
        raise SystemExit(f"!! {offcat_recent:.1%} of displayed items in the last {RECENT_S / 3600:.0f} h of feedback "
                         f"are not in the catalogue (limit {max_off:.0%}; round 1 had 0.17 %): the event or catalogue "
                         f"id format changed. Unknown ids look like {ex}. Fix COLS / the reader (cheat sheet D1); "
                         f"PREPARE_MAX_OFFCAT=1 overrides. {shape}")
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
    # item appeal prior for solution.py (appeal_alpha): smoothed CTR (clicks + 20 m) / (rows + 20) per dense id, as logit
    imp = np.bincount(h["item_id"].to_numpy(), minlength=len(keys)).astype(np.float64)
    clk = np.bincount(h["item_id"].to_numpy(), weights=h["clicked"].to_numpy().astype(np.float64), minlength=len(keys))
    m = float(clk.sum() / max(imp.sum(), 1.0))
    ctr = (clk + 20.0 * m) / (imp + 20.0)
    # league (cold_score "league"): clicks on CLICKED slates / sum of 1/|slate| there = adjusted share given click
    ev_clk = h.group_by("event_id").agg(pl.col("clicked").max().alias("any"))
    hc = h.join(ev_clk, on="event_id").filter(pl.col("any") == 1)
    # #112: each appearance weighted by 1/|slate| (distinct items of that event) -> adjusted share, as phase2/pooled/league.py
    hc = hc.join(hc.group_by("event_id").agg(pl.len().alias("nslate")), on="event_id")
    lon = np.bincount(hc["item_id"].to_numpy(), weights=1.0 / hc["nslate"].to_numpy().astype(np.float64),
                      minlength=len(keys))
    lclk = np.bincount(hc["item_id"].to_numpy(), weights=hc["clicked"].to_numpy().astype(np.float64), minlength=len(keys))
    json.dump({"a": 20.0, "m": m, "prior_logit": float(np.log(m / (1 - m))),
               "logit": [round(float(x), 5) for x in np.log(ctr / (1 - ctr))],
               "clk": [int(x) for x in clk], "imp": [int(x) for x in imp],
               "lclk": [int(x) for x in lclk], "lon": [round(float(x), 6) for x in lon]},
              open(os.path.join(a.extras_out, "item_ctr.json"), "w"))
    out = {"catalog_file": cf, "catalog_cols": cat.cols_used, "catalog_items": cat.n, "catalog_id_kind": cat.kind,
           "events": info, "events_skipped": n_skip, "history_rows": h.height, "users": len(users),
           "items_dense": len(keys), "clicks": int(h["clicked"].sum()), "shape": shape,
           "history_md5": hashlib.md5(open(os.path.join(a.market_out, "history.parquet"), "rb").read()).hexdigest()}
    json.dump(out, open(os.path.join(a.extras_out, "prep.json"), "w"), indent=1, default=str)
    print("prepare: " + json.dumps({k: v for k, v in out.items() if k != "events"}, default=str)
          + f" events {info['events']} (dup {info['duplicates']}, bad {info['bad_lines']}) cols {info['cols']}",
          flush=True)


if __name__ == "__main__":
    main()
