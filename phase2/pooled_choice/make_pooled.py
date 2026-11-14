#!/usr/bin/env python3
"""#95 L1 stage 2: round-N feedback or labels -> one row per event (the pooled slate and the pick).

  python phase2/pooled_choice/make_pooled.py SRC OUT.jsonl [--window LO,HI | --window-from ROUND_DIR]
         [--ours preds.csv [--xpred x_pred.csv]] [--min-match 0.5]

SRC is any of (the labels format was not published in advance; nihal/review_round.py accepts the same three):
  - events JSONL: event_id, user_id, timestamp, displayed_items (list), clicked_item (null = no click) [, rowid]
  - long CSV: event_id, user_id, timestamp, itemID, clicked (one row per displayed item) [, rowid]
  - a round input directory: feedback.jsonl (canonical) else feedback_long.csv; cut it with --window / --window-from
    (e.g. round-2 input cut to round 1's window, if it carries the round-1 pooled events)
--ours: CSV rowid,itemID (nihal/dump_preds.py) = what we offered. Matched by rowid if SRC has one, else via --xpred
  (rowid,user_id,timestamp) on (user_id, timestamp). There is no team column (organisers, 13 Nov).

OUT.jsonl, one line per event: event_id, user_id, timestamp, items (distinct, first-seen order), mult (entries per
item: > 1 only if the slates keep cross-team duplicates), n_entries, slate_size (= len(items)), chosen (item or
null), ours (item or null), rowid (if any).
Anything unexpected -> a line starting with '!!' on stderr and exit code 2. Nothing is guessed.
"""
import argparse
import json
import os
import sys
from collections import Counter

import pandas as pd

EV_COLS = ["event_id", "user_id", "timestamp", "displayed_items", "clicked_item"]
LONG_COLS = ["event_id", "user_id", "timestamp", "itemID", "clicked"]


class Bad(Exception):
    pass


def die(msg):
    print(f"!! {msg}", file=sys.stderr)
    sys.exit(2)


def _int_ts(s, what):
    t = pd.to_numeric(s, errors="coerce")
    if t.isna().any():
        raise Bad(f"{what}: {int(t.isna().sum())} timestamps are not numbers (e.g. {s[t.isna()].iloc[0]!r})")
    if (t % 1 != 0).any():
        raise Bad(f"{what}: non-integer timestamps (seconds expected)")
    if t.min() < 1e9 or t.max() > 1e10:
        raise Bad(f"{what}: timestamps outside epoch seconds ({t.min()}..{t.max()}): ms or another unit?")
    return t.astype("int64")


def from_events(ev, what):
    miss = [c for c in EV_COLS if c not in ev.columns]
    if miss:
        raise Bad(f"{what}: events are missing {miss}; columns are {list(ev.columns)}")
    ev = ev.copy()
    ev["event_id"] = ev["event_id"].astype(str)
    ev["user_id"] = ev["user_id"].astype(str)
    ev["timestamp"] = _int_ts(ev["timestamp"], what)
    bad = ev["displayed_items"].map(lambda x: not isinstance(x, list) or len(x) == 0)
    if bad.any():
        raise Bad(f"{what}: {int(bad.sum())} events with displayed_items not a non-empty list "
                  f"(e.g. {ev.loc[bad, 'displayed_items'].iloc[0]!r})")
    dup = ev["event_id"].duplicated(keep=False)
    if dup.any():                                       # cumulative snapshots: identical repeats are fine
        key = ev.loc[dup].assign(d=ev.loc[dup, "displayed_items"].map(json.dumps),
                                 c=ev.loc[dup, "clicked_item"].map(json.dumps))
        conflict = key.groupby("event_id")[["user_id", "timestamp", "d", "c"]].nunique().gt(1).any(axis=1)
        if conflict.any():
            raise Bad(f"{what}: {int(conflict.sum())} event_ids repeated with different content "
                      f"(e.g. {conflict[conflict].index[0]})")
        ev = ev.drop_duplicates("event_id")
    rows = []
    for r in ev.itertuples(index=False):
        disp = [str(x) for x in r.displayed_items]
        c = r.clicked_item
        c = None if c is None or (isinstance(c, float) and c != c) else str(c)
        if c is not None and c not in disp:
            raise Bad(f"{what}: event {r.event_id}: clicked_item {c} is not in displayed_items")
        cnt = Counter(disp)
        items = list(dict.fromkeys(disp))
        d = {"event_id": r.event_id, "user_id": r.user_id, "timestamp": int(r.timestamp), "items": items,
             "mult": [cnt[i] for i in items], "n_entries": len(disp), "slate_size": len(items), "chosen": c}
        if "rowid" in ev.columns:
            d["rowid"] = None if pd.isna(getattr(r, "rowid")) else str(getattr(r, "rowid"))
        rows.append(d)
    return rows


def from_long(lg, what):
    miss = [c for c in LONG_COLS if c not in lg.columns]
    if miss:
        raise Bad(f"{what}: long rows are missing {miss}; columns are {list(lg.columns)}")
    lg = lg.copy()
    for c in ("event_id", "user_id", "itemID"):
        if lg[c].isna().any():
            raise Bad(f"{what}: {int(lg[c].isna().sum())} null {c}")
        lg[c] = lg[c].astype(str)
    lg["timestamp"] = _int_ts(lg["timestamp"], what)
    cl = pd.to_numeric(lg["clicked"], errors="coerce")
    if cl.isna().any() or not cl.isin([0, 1]).all():
        raise Bad(f"{what}: clicked must be 0/1; found {sorted(pd.unique(lg['clicked'].astype(str)))[:5]}")
    lg["clicked"] = cl.astype(int)
    g = lg.groupby("event_id", sort=False)
    nu = g[["user_id", "timestamp"]].nunique()
    if (nu > 1).any(axis=None):
        raise Bad(f"{what}: {int((nu > 1).any(axis=1).sum())} events with more than one user_id/timestamp")
    ncl = g["clicked"].sum()
    if (ncl > 1).any():
        # the same item offered by two teams and clicked: both entries may carry clicked = 1
        two = lg[lg["event_id"].isin(ncl[ncl > 1].index) & (lg["clicked"] == 1)].groupby("event_id")["itemID"].nunique()
        if (two > 1).any():
            raise Bad(f"{what}: {int((two > 1).sum())} events with clicks on two different items")
    has_rowid = "rowid" in lg.columns
    rows = []
    for eid, part in g:
        disp = part["itemID"].tolist()
        ch = part.loc[part["clicked"] == 1, "itemID"]
        cnt = Counter(disp)
        items = list(dict.fromkeys(disp))
        d = {"event_id": eid, "user_id": part["user_id"].iloc[0], "timestamp": int(part["timestamp"].iloc[0]),
             "items": items, "mult": [cnt[i] for i in items], "n_entries": len(disp), "slate_size": len(items),
             "chosen": ch.iloc[0] if len(ch) else None}
        if has_rowid:
            rv = part["rowid"].dropna().astype(str).unique()
            d["rowid"] = rv[0] if len(rv) == 1 else None   # several rowids (one per team?) -> unusable for --ours
        rows.append(d)
    return rows


def read_src(src):
    if os.path.isdir(src):
        for f, kind in (("feedback.jsonl", "events"), ("feedback_long.csv", "long")):
            p = os.path.join(src, f)
            if os.path.exists(p):
                return read_src(p)
        raise Bad(f"{src}: no feedback.jsonl or feedback_long.csv")
    if not os.path.exists(src):
        raise Bad(f"{src}: no such file")
    ext = os.path.splitext(src)[1].lower()
    if ext in (".jsonl", ".json"):
        try:
            ev = pd.read_json(src, lines=True, convert_dates=False, dtype=False)
        except ValueError as e:
            raise Bad(f"{src}: not JSON lines ({e})")
        if "displayed_items" in ev.columns:
            return from_events(ev, src)
        return from_long(ev, src)
    if ext == ".csv":
        lg = pd.read_csv(src, dtype=str, keep_default_na=False, na_values=[""])
        if "displayed_items" in lg.columns:
            raise Bad(f"{src}: CSV with a displayed_items column (list in a CSV cell) is not a known format")
        return from_long(lg, src)
    raise Bad(f"{src}: unknown extension {ext!r} (expected .jsonl/.json/.csv or a directory)")


def attach_ours(rows, ours_path, xpred_path, min_match):
    ours = pd.read_csv(ours_path, dtype=str)
    if not {"rowid", "itemID"} <= set(ours.columns):
        raise Bad(f"{ours_path}: expected columns rowid,itemID; found {list(ours.columns)}")
    if ours["rowid"].duplicated().any():
        raise Bad(f"{ours_path}: duplicate rowids")
    om = dict(zip(ours["rowid"], ours["itemID"]))
    if any(r.get("rowid") for r in rows):
        key = {r["event_id"]: om.get(r.get("rowid")) for r in rows}
        how = "rowid"
    else:
        if not xpred_path:
            raise Bad("SRC has no rowid: pass --xpred x_pred.csv to match --ours by (user_id, timestamp)")
        x = pd.read_csv(xpred_path, dtype=str)
        x["timestamp"] = _int_ts(x["timestamp"], xpred_path)
        x["our_item"] = x["rowid"].map(om)
        k = x.dropna(subset=["our_item"]).drop_duplicates(["user_id", "timestamp"], keep=False)
        km = {(u, int(t)): i for u, t, i in zip(k["user_id"], k["timestamp"], k["our_item"])}
        key = {r["event_id"]: km.get((r["user_id"], r["timestamp"])) for r in rows}
        how = "user_id+timestamp"
    n_match = n_on = 0
    for r in rows:
        it = key.get(r["event_id"])
        r["ours"] = None
        if it is None:
            continue
        n_match += 1
        if it in r["items"]:
            r["ours"] = it
            n_on += 1
    rate = n_match / max(len(rows), 1)
    print(f"ours: matched {n_match:,}/{len(rows):,} events by {how} ({rate:.1%}); our item on the slate in "
          f"{n_on:,} ({n_on / max(n_match, 1):.1%} of matched)")
    if rate < min_match:
        raise Bad(f"--ours matched only {rate:.1%} of events (< {min_match:.0%}): wrong round or key")
    if n_match and n_on / n_match < 0.9:
        raise Bad(f"our item is on the pooled slate in only {n_on / n_match:.1%} of matched events (< 90%): "
                  f"the pooled slate is not what we think, or --ours is from another model")


def convert(src, out, window=None, ours=None, xpred=None, min_match=0.5):
    rows = read_src(src)
    if window is not None:
        rows = [r for r in rows if window[0] <= r["timestamp"] < window[1]]
    if not rows:
        raise Bad(f"{src}: no events" + (f" in window {window}" if window else ""))
    if ours:
        attach_ours(rows, ours, xpred, min_match)
    else:
        for r in rows:
            r["ours"] = None
    rows.sort(key=lambda r: (r["timestamp"], r["event_id"]))
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ss = pd.Series([r["slate_size"] for r in rows])
    ne = pd.Series([r["n_entries"] for r in rows])
    clicked = sum(r["chosen"] is not None for r in rows)
    dup = float((ne > ss).mean())
    print(f"{out}: {len(rows):,} events, {clicked:,} with a pick ({clicked / len(rows):.1%}); slate size min "
          f"{ss.min()} median {ss.median():.0f} max {ss.max()}; slates with cross-team duplicates {dup:.1%}; "
          f"time {rows[0]['timestamp']}..{rows[-1]['timestamp']}")
    print("slate-size histogram: " + ", ".join(f"{k}:{v}" for k, v in ss.value_counts().sort_index().items()))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--window")
    ap.add_argument("--window-from")
    ap.add_argument("--ours")
    ap.add_argument("--xpred")
    ap.add_argument("--min-match", type=float, default=0.5)
    a = ap.parse_args(argv)
    try:
        w = None
        if a.window:
            lo, hi = a.window.split(",")
            w = (int(lo), int(hi))
        elif a.window_from:
            cfg = json.load(open(os.path.join(a.window_from, "round_config.json")))
            if not cfg.get("window") or len(cfg["window"]) != 2:
                raise Bad(f"{a.window_from}/round_config.json has no window")
            w = tuple(int(x) for x in cfg["window"])
        convert(a.src, a.out, w, a.ours, a.xpred, a.min_match)
    except Bad as e:
        die(str(e))


if __name__ == "__main__":
    main()
