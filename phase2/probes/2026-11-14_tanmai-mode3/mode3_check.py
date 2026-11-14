#!/usr/bin/env python3
"""Independent check of #123 mode 3 / PR #126 tie_decay vs mode 2 (PREREG.md in this folder).

  python -I mode3_check.py ROUND2_INPUT_DIR ROUND1_CATALOG_PARQUET
"""
import sys
from bisect import bisect_right
from collections import defaultdict

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
DAY = 86400
T0 = 1736121600                     # 6 Jan 00:00 UTC
CUT = T0 + 6 * DAY                  # history strictly before 12 Jan
DECAY = 0.95


def pick(clicks, ev_ts, t, vf, vt, policy, rng=None):
    """clicks: [(ts, item)] oldest first; ev_ts: sorted timestamps of the user's feedback events before CUT."""
    n = len(ev_ts)
    cnt, dec, last = defaultdict(int), defaultdict(float), {}
    for ts, it in clicks:
        if it in vf and vf[it] <= t < vt[it]:
            cnt[it] += 1
            dec[it] += DECAY ** (n - bisect_right(ev_ts, ts))
            last[it] = ts
    if not cnt:
        return None
    if policy == "M2":
        return max(cnt, key=lambda i: (cnt[i], last[i]))
    if policy == "TD":
        return max(cnt, key=lambda i: (cnt[i], dec[i], last[i]))
    if policy == "M3":
        return max(cnt, key=lambda i: (dec[i], last[i]))
    if policy == "M2 random tie":
        top = max(cnt.values())
        c = sorted(i for i in cnt if cnt[i] == top)
        return c[rng.integers(len(c))]
    raise ValueError(policy)


def main():
    d, cat_p = sys.argv[1], sys.argv[2]
    fb = pl.read_parquet(f"{d}/feedback_long.parquet").with_columns(pl.col("timestamp").cast(pl.Int64),
                                                                       pl.col("clicked").cast(pl.Int8))
    cat = pl.read_parquet(cat_p)
    vf = dict(zip(cat["itemID"].to_list(), cat["valid_from"].cast(pl.Int64).to_list()))
    vt = dict(zip(cat["itemID"].to_list(), cat["valid_to"].cast(pl.Int64).to_list()))
    pre = fb.filter(pl.col("timestamp") < CUT)
    ev = pre.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first())
    evts = defaultdict(list)
    for u, t in zip(ev["user_id"].to_list(), ev["timestamp"].to_list()):
        evts[u].append(t)
    for u in evts:
        evts[u].sort()
    c = pre.filter(pl.col("clicked") == 1).sort("timestamp")
    clicks = defaultdict(list)
    for u, it, ts in zip(c["user_id"].to_list(), c["itemID"].to_list(), c["timestamp"].to_list()):
        clicks[u].append((ts, it))

    win = fb.filter((pl.col("timestamp") >= CUT) & (pl.col("timestamp") < CUT + 2 * DAY))
    sl = win.group_by("event_id").agg(pl.col("itemID"), pl.col("user_id").first(), pl.col("timestamp").first(),
                                      pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("won"))
    sl = sl.filter(pl.col("won").is_not_null()).sort("timestamp")
    rng = np.random.default_rng(0)
    pols = ["TD", "M3", "M2 random tie"]
    rows = []                                   # (day, user, hit M2, hits..., on-slate info)
    for items, u, t, won in zip(sl["itemID"].to_list(), sl["user_id"].to_list(), sl["timestamp"].to_list(),
                                sl["won"].to_list()):
        p2 = pick(clicks.get(u, []), evts.get(u, []), t, vf, vt, "M2")
        if p2 is None:
            continue
        ps = {k: pick(clicks[u], evts[u], t, vf, vt, k, rng) for k in pols}
        rows.append((int((t - CUT) // DAY), u, p2 == won, {k: ps[k] == won for k in pols},
                     {k: (ps[k] != p2, p2 in items, ps[k] in items) for k in pols}))
    print(f"rows with a valid past click: {len(rows):,}; M2 hit 12 Jan "
          f"{np.mean([r[2] for r in rows if r[0] == 0]):.4f}, 13 Jan {np.mean([r[2] for r in rows if r[0] == 1]):.4f} "
          f"(anchor 0.5113 / 0.5223 from the tod-pick probe)")
    for k in pols:
        print(f"\n{k}:")
        for name, sel in (("12 Jan", lambda r: r[0] == 0), ("13 Jan", lambda r: r[0] == 1), ("pooled", lambda r: True)):
            R = [r for r in rows if sel(r)]
            dl = np.array([float(r[3][k]) - float(r[2]) for r in R])
            us = np.array([r[1] for r in R])
            uu, inv = np.unique(us, return_inverse=True)
            se = np.std([(w * dl).sum() / w.sum() for w in
                         (np.bincount(np.random.default_rng(50 + b).integers(0, len(uu), len(uu)),
                                      minlength=len(uu))[inv] for b in range(1000))])
            ch = np.mean([r[4][k][0] for r in R])
            print(f"  {name:<7} d vs M2 {dl.mean():+.4f} +- {se:.4f} (z {dl.mean() / se:+.1f}); picks differ {ch:.3f}")
        D = [r for r in rows if r[4][k][0]]
        both = [r for r in D if r[4][k][1] and r[4][k][2]]
        if both:
            print(f"  head-to-head, both on slate (n={len(both):,}): M2 wins {np.mean([r[2] for r in both]):.3f}, "
                  f"{k} wins {np.mean([r[3][k] for r in both]):.3f}; on slate where they differ: "
                  f"M2 {np.mean([r[4][k][1] for r in D]):.3f}, {k} {np.mean([r[4][k][2] for r in D]):.3f}")


if __name__ == "__main__":
    main()
