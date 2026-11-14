#!/usr/bin/env python3
"""tie_decay / mode 3 vs mode 2 on a round's real labels (PREREG.md in this folder).

  python -I mode3_r2labels.py ROUND_INPUT_DIR LABELS_CSV_or_GZ

History = the round input's feedback (all before the round window). Targets = labels rows inside the round window
(round_config.json "window"). Policies and scoring as phase2/probes/2026-11-14_tanmai-mode3/mode3_check.py.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2026-11-14_tanmai-mode3"))
from mode3_check import pick  # noqa: E402  (same M2 / TD / M3 / random-tie rules, decay 0.95)

sys.stdout.reconfigure(encoding="utf-8")
DAY = 86400


def main():
    d, lab_p = sys.argv[1], sys.argv[2]
    w0, w1 = json.load(open(os.path.join(d, "round_config.json")))["window"]
    fb = pl.read_parquet(f"{d}/feedback_long.parquet").with_columns(pl.col("timestamp").cast(pl.Int64),
                                                                       pl.col("clicked").cast(pl.Int8))
    assert int(fb["timestamp"].max()) < w0, "input feedback overlaps the round window"
    cat = pl.read_parquet(f"{d}/catalog.parquet")
    vf = dict(zip(cat["itemID"].to_list(), cat["valid_from"].cast(pl.Int64).to_list()))
    vt = dict(zip(cat["itemID"].to_list(), cat["valid_to"].cast(pl.Int64).to_list()))
    ev = fb.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first())
    evts = defaultdict(list)
    for u, t in zip(ev["user_id"].to_list(), ev["timestamp"].to_list()):
        evts[u].append(t)
    for u in evts:
        evts[u].sort()
    c = fb.filter(pl.col("clicked") == 1).sort("timestamp")
    clicks = defaultdict(list)
    for u, it, ts in zip(c["user_id"].to_list(), c["itemID"].to_list(), c["timestamp"].to_list()):
        clicks[u].append((ts, it))

    lab = pl.read_csv(lab_p, schema_overrides={"event_id": pl.Utf8, "user_id": pl.Utf8, "itemID": pl.Utf8})
    lab = lab.with_columns(pl.col("timestamp").cast(pl.Int64), pl.col("clicked").cast(pl.Int8))
    lab = lab.filter((pl.col("timestamp") >= w0) & (pl.col("timestamp") < w1))
    sl = lab.group_by("event_id").agg(pl.col("itemID"), pl.col("user_id").first(), pl.col("timestamp").first(),
                                      pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("won"))
    n_ev = sl.height
    sl = sl.filter(pl.col("won").is_not_null()).sort("timestamp")
    print(f"round window {w0}..{w1}: {n_ev:,} pooled slates, {sl.height:,} clicked, "
          f"mean slate size {lab.height / max(n_ev, 1):.2f}")
    rng = np.random.default_rng(0)
    pols = ["TD", "M3", "M2 random tie"]
    rows = []
    for items, u, t, won in zip(sl["itemID"].to_list(), sl["user_id"].to_list(), sl["timestamp"].to_list(),
                                sl["won"].to_list()):
        p2 = pick(clicks.get(u, []), evts.get(u, []), t, vf, vt, "M2")
        if p2 is None:
            continue
        ps = {k: pick(clicks[u], evts[u], t, vf, vt, k, rng) for k in pols}
        rows.append((int((t - w0) // DAY), u, p2 == won, {k: ps[k] == won for k in pols},
                     {k: (ps[k] != p2, p2 in items, ps[k] in items) for k in pols}))
    days = sorted({r[0] for r in rows})
    print(f"clicked slates with a valid past click: {len(rows):,}; M2 hit by day: "
          + ", ".join(f"d{dd} {np.mean([r[2] for r in rows if r[0] == dd]):.4f}" for dd in days))

    def boot(R, k):
        dl = np.array([float(r[3][k]) - float(r[2]) for r in R])
        uu, inv = np.unique(np.array([r[1] for r in R]), return_inverse=True)
        se = np.std([(w * dl).sum() / w.sum() for w in
                     (np.bincount(np.random.default_rng(50 + b).integers(0, len(uu), len(uu)), minlength=len(uu))[inv]
                      for b in range(1000))])
        return dl.mean(), se

    for k in pols:
        m, s = boot(rows, k)
        per_day = [float(np.mean([float(r[3][k]) - float(r[2]) for r in rows if r[0] == dd])) for dd in days]
        ch = np.mean([r[4][k][0] for r in rows])
        z = m / s if s > 0 else 0.0
        print(f"\n{k}: pooled d vs M2 {m:+.4f} +- {s:.4f} (z {z:+.1f}); picks differ {ch:.3f}; "
              f"positive on {sum(x > 0 for x in per_day)}/{len(days)} days: " + ", ".join(f"{x:+.4f}" for x in per_day))
        D = [r for r in rows if r[4][k][0]]
        both = [r for r in D if r[4][k][1] and r[4][k][2]]
        if both:
            print(f"  head-to-head, both on slate (n={len(both):,}): M2 wins {np.mean([r[2] for r in both]):.3f}, "
                  f"{k} wins {np.mean([r[3][k] for r in both]):.3f}")


if __name__ == "__main__":
    main()
