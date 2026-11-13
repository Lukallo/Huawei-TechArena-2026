#!/usr/bin/env python3
"""Synthetic venue round (venue-v2 format guess) from the phase2/market world (same generator as make_synth.py).

  python venue/solution/make_round.py OUT_DIR [--rows 10000] [--users 3000] [--items 400] [--seed 0]
         [--string-ids] [--ts epoch|ms|iso] [--names default|alt]

Writes OUT_DIR/
  catalog.csv        item, valid_from, valid_to. Most items open-ended; ~10% DELISTED before the x_pred window
                     (popular ones included), ~5% NOT YET VALID (start after it), ~6% valid for only part of it, a few
                     NEW items (no history) and one item listed twice with two windows
  feedback_r1.csv    flat long table (event, user, item, timestamp, clicked, team), first 60% of the history
  feedback_r2.csv    cumulative: ALL of it (so r1's rows are duplicates: dedupe by event id)
  events.jsonl       the same events as JSON lines
  x_pred.csv         rowid, user, timestamp in the day after the history; ~15% cold-start users; 3 duplicated rowids
                     only with --dup-rows
  round_config.json  file names with SHA-256
--names alt uses other column names (userID/itemID/rowID, validFrom/validTo, team_name) to exercise the column map.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "phase2", "market")]

NAMES = {"default": dict(item="item_id", user="user_id", row="rowid", vf="valid_from", vt="valid_to", team="team",
                         ev="event_id", ts="timestamp", clk="clicked"),
         "alt": dict(item="itemID", user="userID", row="rowID", vf="validFrom", vt="validTo", team="team_name",
                     ev="eventID", ts="time", clk="click")}


def fmt_ts(x, mode):
    x = np.asarray(x, np.float64)
    if mode == "ms":
        return [None if not np.isfinite(v) else int(v * 1000) for v in x]
    if mode == "iso":
        return [None if not np.isfinite(v) else datetime.fromtimestamp(v, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                for v in x]
    return [None if not np.isfinite(v) else int(v) for v in x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rows", type=int, default=10000)
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--items", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--string-ids", action="store_true")
    ap.add_argument("--ts", choices=["epoch", "ms", "iso"], default="epoch")
    ap.add_argument("--names", choices=list(NAMES), default="default")
    ap.add_argument("--dup-rows", action="store_true")
    ap.add_argument("--cold-frac", type=float, default=0.15)
    a = ap.parse_args()
    import sim
    N = NAMES[a.names]
    rng = np.random.default_rng([a.seed, 5])
    w, hist = sim.World.generate(a.users, a.items, a.seed)
    n_new = max(3, a.items // 50)
    n_all = a.items + n_new
    ikey = (lambda i: f"it_{i:05d}") if a.string_ids else (lambda i: 1000 + i)
    ukey = (lambda u: f"u{u:06d}") if a.string_ids else (lambda u: 50000 + u)
    t_lo, t_hi = int(hist["timestamp"].min()), int(hist["timestamp"].max())
    x_lo, x_hi = t_hi + 60, t_hi + 86400
    # validity windows
    vf = np.full(n_all, t_lo - 30 * 86400, np.float64)
    vt = np.full(n_all, np.nan)
    pop = hist.filter(pl.col("clicked") == 1)["item_id"].value_counts(sort=True)["item_id"].to_list()
    order = pop + [i for i in range(a.items) if i not in set(pop)]
    perm = rng.permutation(a.items)
    delist = set(order[:3]) | set(perm[: a.items // 10].tolist())          # top-3 popular items delisted too
    later = [i for i in perm[a.items // 10: a.items // 10 + a.items // 20] if i not in delist]
    part = [i for i in perm[a.items // 10 + a.items // 20: a.items // 10 + a.items // 20 + a.items // 16]
            if i not in delist]
    for i in delist:
        vt[i] = x_lo - rng.integers(3600, 3 * 86400)
    for i in later:
        vf[i] = x_hi + rng.integers(60, 86400)
    for i in part:
        if rng.random() < 0.5:
            vt[i] = x_lo + rng.random() * (x_hi - x_lo)
        else:
            vf[i] = x_lo + rng.random() * (x_hi - x_lo)
    vf[a.items:] = x_lo - 3600                                              # new items, no history
    cat_items = list(range(n_all))
    cat_vf, cat_vt = list(vf), list(vt)
    twice = order[3]                                                         # popular, two windows, gap in the middle
    k = cat_items.index(twice)
    mid = (x_lo + x_hi) / 2
    cat_vt[k] = mid - 3600
    cat_items.append(twice)
    cat_vf.append(mid + 3600)
    cat_vt.append(np.nan)
    os.makedirs(a.out, exist_ok=True)
    pl.DataFrame({N["item"]: [ikey(i) for i in cat_items], N["vf"]: fmt_ts(cat_vf, a.ts),
                  N["vt"]: fmt_ts(cat_vt, a.ts)}).write_csv(os.path.join(a.out, "catalog.csv"))
    # feedback: teams per row, our rows include rejections
    teams = np.array(["self", "rivalA", "rivalB"])[rng.integers(0, 3, hist.height)]
    fb = pl.DataFrame({N["ev"]: [f"e{e}" for e in hist["event_id"].to_list()] if a.string_ids
                       else (hist["event_id"] + 7).to_list(),
                       N["user"]: [ukey(u) for u in hist["user_id"].to_list()],
                       N["item"]: [ikey(i) for i in hist["item_id"].to_list()],
                       N["ts"]: fmt_ts(hist["timestamp"].to_numpy(), a.ts),
                       N["clk"]: hist["clicked"].to_list(), N["team"]: teams.tolist()})
    cut = int(fb.height * 0.6)
    fb.head(cut).write_csv(os.path.join(a.out, "feedback_r1.csv"))
    fb.write_csv(os.path.join(a.out, "feedback_r2.csv"))
    with open(os.path.join(a.out, "events.jsonl"), "w") as f:
        for r in fb.head(2000).iter_rows(named=True):
            f.write(json.dumps(r) + "\n")
    # x_pred
    n = a.rows
    cold = rng.random(n) < a.cold_frac
    us = np.where(cold, a.users + rng.integers(0, max(1, n // 5), n), rng.integers(0, a.users, n))
    ts = np.sort(rng.integers(x_lo, x_hi, n))
    rid = [f"r{i:07d}" for i in range(n)] if a.string_ids else list(range(1, n + 1))
    df = pl.DataFrame({N["row"]: rid, N["user"]: [ukey(int(u)) for u in us], N["ts"]: fmt_ts(ts, a.ts)})
    if a.dup_rows:
        df = pl.concat([df, df.slice(5, 3)])
    df.write_csv(os.path.join(a.out, "x_pred.csv"))
    files = sorted(f for f in os.listdir(a.out) if f != "round_config.json")
    cfg = {"round": 2, "files": {f: hashlib.sha256(open(os.path.join(a.out, f), "rb").read()).hexdigest()
                                 for f in files}}
    json.dump(cfg, open(os.path.join(a.out, "round_config.json"), "w"), indent=1)
    print(f"round {a.out}: catalog {len(cat_items)} rows ({len(delist)} delisted, {len(later)} not yet valid, "
          f"{len(part)} partial, {n_new} new, 1 twice); feedback {fb.height} rows; x_pred {df.height} rows "
          f"({int(cold.sum())} cold); ids {'str' if a.string_ids else 'int'}, ts {a.ts}, names {a.names}")


if __name__ == "__main__":
    main()
