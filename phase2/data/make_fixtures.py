#!/usr/bin/env python3
"""Tiny raw-format fixture files for phase2/data/adapters.py (each < 50 KB). Deterministic; the committed files in
phase2/data/fixtures/ are this script's output.

    python phase2/data/make_fixtures.py [--out phase2/data/fixtures] [--scale 1]

Each file mimics the real raw format byte-for-byte in layout (separators, header or not, timestamp encoding, column
order and dtypes, newest-first order for Last.fm). The interactions come from a small latent-taste generator
(3 taste clusters) plus HAND-PLACED records that test_adapters.py checks exactly (marked 'hand' below).
--scale N multiplies users and items for the end-to-end smoke test (written to a temp dir, never committed).
"""
import argparse
import datetime as dt
import gzip
import json
import os

import numpy as np
import polars as pl

DAY = 86400
BASE = 1240185600          # 2009-04-20 00:00 UTC, a Monday (real-looking epoch for the fixtures)
SPAN = 42                  # days of activity


def taste_log(rng, n_users, n_items, per_user, span_days=SPAN, base=BASE):
    """(user, item, ts, affinity) streams: users prefer one of 3 item clusters; sessions of a few events."""
    cl_u = rng.integers(0, 3, n_users)
    cl_i = np.arange(n_items) % 3
    pop = rng.lognormal(0, 1, n_items)
    out = []
    for u in range(n_users):
        n = max(3, rng.poisson(per_user))
        n_sess = max(1, n // 5)
        starts = np.sort(base + rng.random(n_sess) * span_days * DAY)
        k = 0
        for s in starts:
            t = s
            for _ in range(5):
                if k >= n:
                    break
                w = pop * np.where(cl_i == cl_u[u], 6.0, 1.0)
                it = int(rng.choice(n_items, p=w / w.sum()))
                aff = 1.0 if cl_i[it] == cl_u[u] else 0.0
                out.append((u, it, int(t), aff))
                t += rng.integers(20, 400)
                k += 1
    return out


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def lastfm(rng, out, scale):
    """userid \\t timestamp \\t artist-mbid \\t artist-name \\t track-mbid \\t track-name ; newest first per user."""
    nu, ni = 8 * scale, 40 * scale
    tracks = [(f"{rng.integers(1 << 62):016x}-art{i % 9}", f"Artist {i % 9} Ünïcode", f"{rng.integers(1 << 62):016x}-trk{i}"
               if i % 7 else "", f"Track {i} (live)") for i in range(ni)]
    rows = []
    for u, it, t, aff in taste_log(rng, nu, ni, 45):
        rows.append((f"user_{u:06d}", t, *tracks[it]))
    # hand: user_000900 plays track 1 at t (gap 40 s -> skip), t+40 (play), t+400 (replay, last scrobble)
    h0 = BASE + 33 * DAY + 3600
    for dtt in (0, 40, 400):
        rows.append(("user_000900", h0 + dtt, *tracks[1]))
    rows.sort(key=lambda r: (r[0], -r[1]))          # the real file is newest first within a user
    with open(os.path.join(out, "lastfm-1k_sample.tsv"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write("\t".join([r[0], iso(r[1]), r[2], r[3], r[4], r[5]]) + "\n")


def movielens(rng, out, scale):
    """UserID::MovieID::Rating::Timestamp ; MovieLens users rate in bursts."""
    nu, ni = 10 * scale, 60 * scale
    rows = []
    for u, it, t, aff in taste_log(rng, nu, ni, 30, span_days=400, base=975000000):
        r = int(np.clip(round(3 + 1.5 * aff + rng.normal(0, 0.9)), 1, 5))
        rows.append((u + 1, it + 1, r, t))
    rows += [(901, 1, 4, 976000000), (901, 2, 3, 976000100), (901, 3, 5, 990000000)]   # hand
    seen = set()
    with open(os.path.join(out, "ml-1m_ratings_sample.dat"), "w") as f:
        for u, i, r, t in sorted(rows, key=lambda x: (x[0], x[3])):
            if (u, i) not in seen:                   # one rating per (user, movie) as in ML-1M
                seen.add((u, i))
                f.write(f"{u}::{i}::{r}::{t}\n")


def kuairand(rng, out, scale):
    """log_*.csv with the 19 official columns; every row is an exposure; is_rand marks random exposures."""
    nu, ni = 8 * scale, 50 * scale
    base = 1649347200        # 2022-04-08 00:00 UTC (KuaiRand logs start 4/08)
    cols = ["user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like", "is_follow", "is_comment",
            "is_forward", "is_hate", "long_view", "play_time_ms", "duration_ms", "profile_stay_time",
            "comment_stay_time", "is_profile_enter", "is_rand", "tab"]
    recs = []
    for u, it, t, aff in taste_log(rng, nu, ni, 45, span_days=30, base=base):
        rand = int(rng.random() < 0.1)
        clk = int(rng.random() < (0.55 if aff else 0.15))
        recs.append((u, it, t, clk, int(clk and rng.random() < 0.2), int(not clk and rng.random() < 0.03), rand))
    h0 = base + 26 * DAY + 7200      # hand: user 900: like (click+like), hate, random impression
    recs += [(900, 1, h0, 1, 1, 0, 0), (900, 2, h0 + 30, 0, 0, 1, 0), (900, 3, h0 + 60, 0, 0, 0, 1)]
    rows = []
    for u, it, t, clk, like, hate, rand in recs:
        d = dt.datetime.fromtimestamp(t, dt.timezone.utc)
        dur = int(rng.integers(5000, 60000))
        rows.append([u, it, int(d.strftime("%Y%m%d")), d.strftime("%H%M"), t * 1000 + int(rng.integers(0, 999)), clk,
                     like, 0, 0, 0, hate, int(clk and rng.random() < .5), int(dur * rng.random()) if clk else 0, dur,
                     0, 0, 0, rand, int(rng.integers(0, 4))])
    df = pl.DataFrame(rows, schema=cols, orient="row").sort(["user_id", "time_ms"])
    # the real data come as standard (non-random) and random logs; split the same way
    df.filter(pl.col("is_rand") == 0).write_csv(os.path.join(out, "kuairand_log_standard_sample.csv"))
    df.filter(pl.col("is_rand") == 1).write_csv(os.path.join(out, "kuairand_log_random_sample.csv"))


def yambda(rng, out, scale):
    """flat multi_event.parquet: uid u32, item_id u32, timestamp u32 (5 s bins), is_organic u8,
    event_type enum(listen, dislike, like, undislike, unlike), played_ratio_pct u16?, track_length_seconds u32?."""
    nu, ni = 8 * scale, 50 * scale
    base = 0                                         # Yambda timestamps are anonymised deltas
    recs = []
    for u, it, t, aff in taste_log(rng, nu, ni, 50, base=base):
        pct = int(np.clip(rng.normal(80 if aff else 35, 25), 1, 100))
        L = int(rng.integers(120, 300))
        org = int(rng.random() < 0.4)
        recs.append((u, it, t // 5, org, "listen", pct, L))
        if aff and rng.random() < 0.1:
            recs.append((u, it, t // 5 + 2, org, "like", None, None))
        if not aff and rng.random() < 0.05:
            recs.append((u, it, t // 5 + 2, org, "dislike", None, None))
    h0 = (base + 33 * DAY) // 5      # hand: user 900: listen 30 % (skip), 80 % (play), 90 % (replay), like, unlike
    recs += [(900, 1, h0, 0, "listen", 30, 200), (900, 1, h0 + 50, 1, "listen", 80, 200),
             (900, 1, h0 + 100, 1, "listen", 90, 200), (900, 1, h0 + 101, 1, "like", None, None),
             (900, 1, h0 + 102, 1, "unlike", None, None)]
    df = pl.DataFrame(recs, schema={"uid": pl.UInt32, "item_id": pl.UInt32, "timestamp": pl.UInt32,
                                    "is_organic": pl.UInt8, "event_type": pl.Utf8, "played_ratio_pct": pl.UInt16,
                                    "track_length_seconds": pl.UInt32}, orient="row")
    df = df.with_columns(pl.col("event_type").cast(pl.Enum(["listen", "dislike", "like", "undislike", "unlike"])))
    df.sort(["uid", "timestamp"]).write_parquet(os.path.join(out, "yambda_multi_event_sample.parquet"))


def retailrocket(rng, out, scale):
    """events.csv: timestamp (ms),visitorid,event,itemid,transactionid (empty unless a transaction)."""
    nu, ni = 10 * scale, 60 * scale
    base = 1430611200        # 2015-05-03, inside RetailRocket's period
    rows = []
    tid = 0
    for u, it, t, aff in taste_log(rng, nu, ni, 30, base=base):
        rows.append((t * 1000, u, "view", it, ""))
        if aff and rng.random() < 0.15:
            rows.append((t * 1000 + 30000, u, "addtocart", it, ""))
            if rng.random() < 0.5:
                tid += 1
                rows.append((t * 1000 + 90000, u, "transaction", it, str(tid)))
    h0 = (base + 33 * DAY) * 1000    # hand: visitor 900
    rows += [(h0, 900, "view", 5, ""), (h0 + 1000, 900, "addtocart", 5, ""), (h0 + 2000, 900, "transaction", 5, "999")]
    rows.sort()
    with open(os.path.join(out, "retailrocket_events_sample.csv"), "w") as f:
        f.write("timestamp,visitorid,event,itemid,transactionid\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")


def amazon(rng, out, scale):
    """ratings_Beauty.csv (user,item,rating,unix_ts; no header) and reviews_Beauty_5.json.gz (JSON lines)."""
    nu, ni = 10 * scale, 50 * scale
    users = [f"A{rng.integers(1 << 50):013X}"[:14] for _ in range(nu)]
    items = [f"B00{rng.integers(1 << 30):07X}"[:10] for _ in range(ni)]
    recs = []
    for u, it, t, aff in taste_log(rng, nu, ni, 25, span_days=900, base=1300000000):
        r = float(np.clip(round(3.6 + 1.2 * aff + rng.normal(0, 1)), 1, 5))
        recs.append((users[u], items[it], r, t // DAY * DAY))     # Amazon review times are whole days
    recs += [("AHANDUSER00001", items[0], 5.0, 1350000000 // DAY * DAY),
             ("AHANDUSER00001", items[1], 2.0, 1350000000 // DAY * DAY)]
    seen, keep = set(), []
    for r in recs:
        if (r[0], r[1]) not in seen:
            seen.add((r[0], r[1])); keep.append(r)
    with open(os.path.join(out, "amazon_ratings_Beauty_sample.csv"), "w") as f:
        for u, i, r, t in keep:
            f.write(f"{u},{i},{r},{t}\n")
    with gzip.GzipFile(os.path.join(out, "amazon_reviews_Beauty_5_sample.json.gz"), "wb", mtime=0) as g:
        for u, i, r, t in keep[: len(keep) // 2]:
            d = dt.datetime.fromtimestamp(t, dt.timezone.utc)
            o = {"reviewerID": u, "asin": i, "reviewerName": "x", "helpful": [0, 0], "reviewText": "ok",
                 "overall": r, "summary": "ok", "unixReviewTime": t, "reviewTime": d.strftime("%m %d, %Y")}
            g.write((json.dumps(o) + "\n").encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures"))
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for k, f in enumerate((lastfm, movielens, kuairand, yambda, retailrocket, amazon)):
        f(np.random.default_rng([a.seed, k]), a.out, a.scale)
    for fn in sorted(os.listdir(a.out)):
        print(f"{os.path.getsize(os.path.join(a.out, fn)):>9,}  {fn}")


if __name__ == "__main__":
    main()
