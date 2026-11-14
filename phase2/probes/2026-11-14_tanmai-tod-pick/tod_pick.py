#!/usr/bin/env python3
"""Time-of-day tie-break for the re-offer pick (#123). PREREG.md in this folder.

  python -I tod_pick.py ROUND2_INPUT_DIR ROUND1_CATALOG_PARQUET
"""
import sys
from collections import defaultdict
from math import cos, pi

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
DAY = 86400
T0 = 1736121600                     # 6 Jan 00:00 UTC
CUT = T0 + 6 * DAY                  # history strictly before 12 Jan


def circ(a, b):
    d = abs(a - b) % 24
    return min(d, 24 - d)


def pick(hist, t, vf, vt, policy):
    """hist: [(ts, item, hour)] for one user, all before CUT. Returns the chosen valid past click or None."""
    hr = (t % DAY) / 3600
    by = defaultdict(list)
    for ts, it, h in hist:
        if it in vf and vf[it] <= t < vt[it]:
            by[it].append((ts, h))
    if not by:
        return None
    def key(it):
        cl = by[it]
        last = max(ts for ts, _ in cl)
        if policy == "M2":
            return (len(cl), last)
        if policy == "T1":
            return (len(cl), -np.mean([circ(h, hr) for _, h in cl]), last)
        if policy == "T2":
            return (sum(0.5 + 0.5 * cos(2 * pi * circ(h, hr) / 24) for _, h in cl), last)
        raise ValueError(policy)
    return max(by, key=key)


def main():
    d, cat_p = sys.argv[1], sys.argv[2]
    fb = pl.read_parquet(f"{d}/feedback_long.parquet").with_columns(pl.col("timestamp").cast(pl.Int64),
                                                                       pl.col("clicked").cast(pl.Int8))
    cat = pl.read_parquet(cat_p)
    vf = dict(zip(cat["itemID"].to_list(), cat["valid_from"].cast(pl.Int64).to_list()))
    vt = dict(zip(cat["itemID"].to_list(), cat["valid_to"].cast(pl.Int64).to_list()))
    c = fb.filter((pl.col("clicked") == 1) & (pl.col("timestamp") < CUT))
    hist = defaultdict(list)
    for u, it, ts in zip(c["user_id"].to_list(), c["itemID"].to_list(), c["timestamp"].to_list()):
        hist[u].append((ts, it, (ts % DAY) / 3600))
    rng = np.random.default_rng(0)
    shuf = {}
    for u, h in hist.items():
        hrs = [x[2] for x in h]
        rng.shuffle(hrs)
        shuf[u] = [(ts, it, hh) for (ts, it, _), hh in zip(h, hrs)]

    tg = fb.filter((pl.col("clicked") == 1) & (pl.col("timestamp") >= CUT) & (pl.col("timestamp") < CUT + 2 * DAY))
    for split, lo in (("12 Jan", CUT), ("13 Jan", CUT + DAY)):
        s = tg.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < lo + DAY))
        users, res = [], {k: [] for k in ("M2", "T1", "T2", "T1 shuffled", "T2 shuffled")}
        n_all, m2_all = 0, 0
        for u, it, t in zip(s["user_id"].to_list(), s["itemID"].to_list(), s["timestamp"].to_list()):
            n_all += 1
            p2 = pick(hist.get(u, []), t, vf, vt, "M2")
            m2_all += p2 == it
            if p2 is None:
                continue
            users.append(u)
            res["M2"].append(p2 == it)
            res["T1"].append(pick(hist[u], t, vf, vt, "T1") == it)
            res["T2"].append(pick(hist[u], t, vf, vt, "T2") == it)
            res["T1 shuffled"].append(pick(shuf[u], t, vf, vt, "T1") == it)
            res["T2 shuffled"].append(pick(shuf[u], t, vf, vt, "T2") == it)
        users = np.array(users)
        uu, inv = np.unique(users, return_inverse=True)
        W = [np.bincount(np.random.default_rng(100 + k).integers(0, len(uu), len(uu)), minlength=len(uu))[inv]
             for k in range(1000)]
        base = np.array(res["M2"], float)
        print(f"\n{split}: clicked rows {n_all:,}; M2 over all clicked rows {m2_all / n_all:.4f} "
              f"(run 8 sim ~0.51-0.52); rows with a valid past click {len(base):,}, M2 hit {base.mean():.4f}")
        for k in ("T1", "T2", "T1 shuffled", "T2 shuffled"):
            dlt = np.array(res[k], float) - base
            se = np.std([(w * dlt).sum() / w.sum() for w in W])
            ch = (np.array(res[k]) != np.array(res["M2"])).mean()
            print(f"  {k:<12} hit {np.mean(res[k]):.4f}  d vs M2 {dlt.mean():+.4f} +- {se:.4f} (z {dlt.mean() / se:+.1f})"
                  f"  picks differ on {ch:.3f} of rows")


if __name__ == "__main__":
    main()
