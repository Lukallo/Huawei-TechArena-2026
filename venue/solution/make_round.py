#!/usr/bin/env python3
"""Synthetic venue round in the organisers' format (facts 13 Nov) from the phase2/market world (make_synth.py's
generator).

  python venue/solution/make_round.py OUT_DIR [--rows 10000] [--users 3000] [--items 400] [--seed 0]
         [--string-ids] [--ts epoch|ms|iso] [--dup-rows] [--quirks] [--repeat-windows N] [--parquet]

Writes OUT_DIR/
  catalog.csv      itemID, valid_from, valid_to ([from, to), Unix seconds; empty valid_to = open-ended). ~10% DELISTED
                   before the x_pred window (the top-3 popular ones included), ~5% NOT YET VALID, ~6% valid for only
                   part of it, a few NEW items (no events), one popular item listed twice with a gap
  feedback.jsonl   event_id, user_id, timestamp (int s), displayed_items (pooled slate), clicked_item (null = no
                   click): every event. --snapshots: also events_r1.jsonl = the first 60% again (dedupe by event_id)
  feedback_long.csv/.parquet  event_id, user_id, timestamp, itemID, clicked 0/1 (organisers' long table; unused)
  x_pred.csv       rowid, user_id, timestamp in the day after the events; ~15% cold-start users
  round_config.json  file names with SHA-256 and a reference time
Options: --dup-rows repeats 3 rowids; --quirks: open-ended valid_to written as the 9999-12-31 placeholder
253402300799 (most of the column), some valid_from/valid_to as NA / null / blank tokens, 5 x_pred timestamps NA and
2 null rowids; --repeat-windows N adds N repeated catalogue rows (same items, more windows; the timing review case);
--parquet writes catalog.parquet / x_pred.parquet copies (int dtype for int ids).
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
PLACEHOLDER = 253402300799


def fmt_ts(x, mode):
    out = []
    for v in np.asarray(x, np.float64):
        if not np.isfinite(v):
            out.append("")
        elif mode == "ms":
            out.append(str(int(v * 1000)))
        elif mode == "iso":
            out.append(datetime.fromtimestamp(v, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        else:
            out.append(str(int(v)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rows", type=int, default=10000)
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--items", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--string-ids", action="store_true")
    ap.add_argument("--ts", choices=["epoch", "ms", "iso"], default="epoch")
    ap.add_argument("--dup-rows", action="store_true")
    ap.add_argument("--quirks", action="store_true")
    ap.add_argument("--repeat-windows", type=int, default=0)
    ap.add_argument("--parquet", action="store_true")
    ap.add_argument("--id-quirks", action="store_true",
                    help="BOM + quoted mixed-case headers; itemID cells ' 1005' / '01006' / '+1007'; extra x_pred "
                         "rows with rowids '01', '+2', ' 3' (the same int values as 1, 2, 3: must be skipped)")
    ap.add_argument("--snapshots", action="store_true", help="also events_r1.jsonl (a duplicate earlier snapshot)")
    ap.add_argument("--rowid-style", choices=["plain", "padded", "prefixed"], default="plain",
                    help="plain 1..n; padded: '001', '5', '0042' mixed (numeric-looking strings); prefixed row_...")
    ap.add_argument("--dead-zone", type=float, default=0.0,
                    help="a band of this fraction of the x_pred day (centred) where NO item is valid")
    ap.add_argument("--split-windows", type=int, default=0,
                    help="cut every catalogue row into K disjoint windows (1 s gaps): K x more windows, none merge")
    ap.add_argument("--cold-frac", type=float, default=0.15)
    a = ap.parse_args()
    import sim
    rng = np.random.default_rng([a.seed, 5])
    w, hist = sim.World.generate(a.users, a.items, a.seed)
    n_new = max(3, a.items // 50)
    n_all = a.items + n_new
    ikey = (lambda i: f"itm_{i:05d}") if a.string_ids else (lambda i: str(1000 + i))
    ukey = (lambda u: f"usr_{u:06d}") if a.string_ids else (lambda u: 50000 + u)
    t_lo, t_hi = int(hist["timestamp"].min()), int(hist["timestamp"].max())
    x_lo, x_hi = t_hi + 60, t_hi + 86400
    vf = np.full(n_all, float(t_lo - 30 * 86400))
    vt = np.full(n_all, np.nan)
    pop = hist.filter(pl.col("clicked") == 1)["item_id"].value_counts(sort=True)["item_id"].to_list()
    order = pop + [i for i in range(a.items) if i not in set(pop)]
    perm = rng.permutation(a.items)
    delist = set(order[:3]) | set(perm[: a.items // 10].tolist())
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
    vf[a.items:] = x_lo - 3600
    cat_items, cat_vf, cat_vt = list(range(n_all)), list(vf), list(vt)
    twice = order[3]
    mid = (x_lo + x_hi) / 2
    cat_vt[cat_items.index(twice)] = mid - 3600
    cat_items.append(twice)
    cat_vf.append(mid + 3600)
    cat_vt.append(np.nan)
    for _ in range(a.repeat_windows):                     # repeated rows: the same windows again, or sub-windows
        j = int(rng.integers(0, len(cat_items) - 1))
        cat_items.append(cat_items[j])
        f0 = cat_vf[j]
        e0 = cat_vt[j]
        cat_vf.append(f0 if rng.random() < 0.5 else max(f0, x_lo - 86400) + 60)
        cat_vt.append(e0)
    if a.dead_zone > 0:                                    # cut [d0, d1) out of every window
        d0 = x_lo + (0.5 - a.dead_zone / 2) * (x_hi - x_lo)
        d1 = x_lo + (0.5 + a.dead_zone / 2) * (x_hi - x_lo)
        ni, nf, ne = [], [], []
        for it, f0, e0 in zip(cat_items, cat_vf, cat_vt):
            e1 = np.inf if np.isnan(e0) else e0
            for f2, e2 in ((f0, min(e1, d0)), (max(f0, d1), e1)):
                if f2 < e2:
                    ni.append(it)
                    nf.append(f2)
                    ne.append(np.nan if e2 == np.inf else e2)
        cat_items, cat_vf, cat_vt = ni, nf, ne
    if a.split_windows > 1:                                # K disjoint pieces inside [x_lo - 1 day, x_hi + 1 day]
        A, B = x_lo - 86400, x_hi + 86400
        ni, nf, ne = [], [], []
        for it, f0, e0 in zip(cat_items, cat_vf, cat_vt):
            e1 = np.inf if np.isnan(e0) else e0
            lo, hi = max(f0, A), min(e1, B)
            if hi - lo < 4 * a.split_windows:
                ni.append(it), nf.append(f0), ne.append(e0)
                continue
            edges = np.linspace(lo, hi, a.split_windows + 1)
            for k in range(a.split_windows):
                f2 = f0 if k == 0 else float(np.floor(edges[k]))
                e2 = e1 if k == a.split_windows - 1 else float(np.floor(edges[k + 1])) - 1
                ni.append(it)
                nf.append(f2)
                ne.append(np.nan if e2 == np.inf else e2)
        cat_items, cat_vf, cat_vt = ni, nf, ne
    sf, st = fmt_ts(cat_vf, a.ts), fmt_ts(cat_vt, a.ts)
    if a.quirks:
        open_ = [k for k, v in enumerate(st) if v == ""]
        for k in open_:
            st[k] = str(PLACEHOLDER) if a.ts != "iso" else "9999-12-31T23:59:59Z"
        toks = ["NA", "null", "", "None", "nan"]
        for k in rng.choice(open_, min(len(open_), 15), replace=False):
            st[k] = toks[int(rng.integers(0, len(toks)))]
        always = [k for k, i in enumerate(cat_items) if i not in delist and i not in later and i not in part
                  and i < a.items]
        for k in rng.choice(always, min(len(always), 10), replace=False):
            sf[k] = toks[int(rng.integers(0, len(toks)))]
    os.makedirs(a.out, exist_ok=True)
    pl.DataFrame({"itemID": [ikey(i) for i in cat_items], "valid_from": sf, "valid_to": st}).write_csv(
        os.path.join(a.out, "catalog.csv"))
    # events: one per market event (pooled slate of 10)
    ev = hist.group_by("event_id", maintain_order=True).agg(
        pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("item_id"),
        pl.col("item_id").filter(pl.col("clicked") == 1).first().alias("click"))
    ets = fmt_ts(ev["timestamp"].to_numpy(), a.ts)
    lines = []
    for (e, u, _, items, c), t in zip(ev.iter_rows(), ets):
        lines.append(json.dumps({"event_id": f"e{e}" if a.string_ids else int(e) + 7, "user_id": ukey(int(u)),
                                 "timestamp": t if a.ts == "iso" else int(t),
                                 "displayed_items": [ikey(i) if a.string_ids else int(ikey(i)) for i in items],
                                 "clicked_item": None if c is None else (ikey(c) if a.string_ids else int(ikey(c)))}))
    cut = int(len(lines) * 0.6)
    if a.snapshots:
        open(os.path.join(a.out, "events_r1.jsonl"), "w").write("\n".join(lines[:cut]) + "\n")
    open(os.path.join(a.out, "feedback.jsonl"), "w").write("\n".join(lines) + "\n")
    lg = hist.select(pl.col("event_id").cast(pl.Utf8), pl.col("user_id").map_elements(lambda u: str(ukey(u)),
                                                                                       return_dtype=pl.Utf8),
                     "timestamp", pl.col("item_id").map_elements(ikey, return_dtype=pl.Utf8).alias("itemID"),
                     "clicked")
    lg.write_csv(os.path.join(a.out, "feedback_long.csv"))
    lg.write_parquet(os.path.join(a.out, "feedback_long.parquet"))
    # x_pred
    n = a.rows
    cold = rng.random(n) < a.cold_frac
    us = np.where(cold, a.users + rng.integers(0, max(1, n // 5), n), rng.integers(0, a.users, n))
    ts = np.sort(rng.integers(x_lo, x_hi, n))
    if a.rowid_style == "padded":
        rid = [str(i).zfill([3, 1, 4][i % 3]) for i in range(1, n + 1)]     # '001', '2', '0003', '004', ...
    elif a.rowid_style == "prefixed":
        rid = [f"row_{i:07d}" for i in range(n)]
    else:
        rid = [str(i) for i in range(1, n + 1)]
    xts = fmt_ts(ts, a.ts)
    if a.quirks:
        for k in rng.choice(n, 5, replace=False):
            xts[k] = "NA"
        for k in rng.choice(n, 2, replace=False):
            rid[k] = ""
    df = pl.DataFrame({"rowid": rid, "user_id": [str(ukey(int(u))) for u in us], "timestamp": xts})
    if a.dup_rows:
        df = pl.concat([df, df.slice(5, 3)])
    df.write_csv(os.path.join(a.out, "x_pred.csv"))
    if a.parquet:
        # organisers' parquet types: itemID / rowid / user_id str, valid_from / valid_to / timestamp int64
        c = pl.read_csv(os.path.join(a.out, "catalog.csv"), infer_schema_length=0)
        c = c.with_columns([pl.col(k).cast(pl.Int64, strict=False) for k in ("valid_from", "valid_to")])
        c.write_parquet(os.path.join(a.out, "catalog.parquet"))
        x = pl.read_csv(os.path.join(a.out, "x_pred.csv"), infer_schema_length=0)
        x.with_columns(pl.col("timestamp").cast(pl.Int64, strict=False)).write_parquet(
            os.path.join(a.out, "x_pred.parquet"))
    if a.id_quirks and not a.string_ids:
        f = os.path.join(a.out, "catalog.csv")
        ls = open(f).read().splitlines()
        body = []
        for k, ln in enumerate(ls[1:]):
            it, rest = ln.split(",", 1)
            it = [f" {it}", f"0{it}", f"+{it}", it][k % 4]
            body.append(f"{it},{rest}")
        open(f, "w", encoding="utf-8").write('\ufeff"ItemID", Valid_From ,"valid_to"\n' + "\n".join(body) + "\n")
        f = os.path.join(a.out, "x_pred.csv")
        ls = open(f).read().splitlines()
        ex = [ls[1].replace("1,", "01,", 1), ls[2].replace("2,", "+2,", 1), ls[3].replace("3,", " 3,", 1)]
        open(f, "w", encoding="utf-8").write("\ufeff" + "\n".join(ls + ex) + "\n")
    files = sorted(f for f in os.listdir(a.out) if f != "round_config.json")
    man = {}
    for f in files:                                       # files manifest: per dataset, canonical + parquet copy
        stem, ext = os.path.splitext(f)
        e = man.setdefault(stem, {})
        e["canonical" if ext in (".csv", ".jsonl") else "alternate"] = f
        e.setdefault("sha256", {})[f] = hashlib.sha256(open(os.path.join(a.out, f), "rb").read()).hexdigest()
    cfg = {"round": 2, "reference_time": int(x_lo), "files": man}
    json.dump(cfg, open(os.path.join(a.out, "round_config.json"), "w"), indent=1)
    if a.dead_zone > 0:
        print(f"dead zone: {float(((ts >= d0) & (ts < d1)).mean()):.3f} of x_pred rows have no valid item")
    print(f"round {a.out}: catalog {len(cat_items)} rows ({len(delist)} delisted, {len(later)} not yet valid, "
          f"{len(part)} partial, {n_new} new, 1 twice, {a.repeat_windows} repeated); events {len(lines)}; x_pred "
          f"{df.height} rows ({int(cold.sum())} cold); ids {'str' if a.string_ids else 'int'}, ts {a.ts}"
          f"{', quirks' if a.quirks else ''}")


if __name__ == "__main__":
    main()
