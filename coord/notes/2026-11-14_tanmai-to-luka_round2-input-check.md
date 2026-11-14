# Round-2 input check: re-offer coverage, cold rows, item churn

From: Tanmai (with Claude), 14 Nov 2026, 16:20. For: Luka (round-2 build), Adarsh (run 8, which past click), Nihal.
Data: `venue_data/round-2/phase-2-round-2-input/` on `luka/round1-labels`, read-only (parquet files; sha256 of
x_pred / catalog / feedback_long parquet all match `round_config.json`). Laptop only.
Rule mirrored: `reoffer_recent` in `luka/r1-final` solution.py (the user's clicked items in the feedback before the
row's time, newest first, the first one valid at the row's time: `valid_from <= t < valid_to` in this round's catalogue).

**Anchor:** the same script on round 1 reproduces the team's numbers: coverage 80.11 % (#90: 80.1 %), 4.90 valid
past clicks per covered row (#90: 4.9), cold 19.8 %, click rate by day 0.39 / 0.21 / 0.15.

## Round 2 in one table

| x_pred rows (75,000; 5,000 users; 14–18 Jan) | round 1 | **round 2** |
|---|---|---|
| warm, has a valid past click → **re-offer** | 80.1 % | **82.1 %** (61,610) |
| warm, past clicks but none valid now → lane A | 0.1 % | **1.7 %** (1,300) |
| cold: shown before, never clicked → cold path | 1.0 % | **2.8 %** (2,070) |
| cold: no impressions at all (new users) → cold path | 18.7 % | **13.4 %** (10,020) |

- **Re-offer covers 82.1 % of rows**, falling slightly through the window: 83.7 % (14 Jan) → 81.1 % (18 Jan).
- **Most recent past click no longer always valid:** among covered rows it's valid for 87.3 % (round 1: 97.7 %). For
  the other 12.7 % (~7,800 rows) the rule falls back to an older valid click. `reoffer_recent` already scans back,
  so nothing breaks, but those rows re-offer an older click. Relevant to Adarsh's run 8 ("which past click").
- **Rows that don't get a re-offer: 17.9 %** (13,390): 16.1 % cold (league / cold path if switched on) and 1.7 %
  warm-with-no-valid-click (lane A).
- Covered rows have 4.80 valid past clicks on average (median 5) to choose from.

## Feedback and catalogue
- Feedback = round 1's 99,998 organiser slates (6–8 Jan, 3 items, click rate 0.39 → 0.15) **plus 75,000 pooled
  round-1 slates (9–13 Jan)**: slate size grows 4.1 → 5.2 distinct items by day, click rate 0.41–0.45. 5,936 users.
- **Every item on the pooled slates had been clicked before** (3,133 distinct items, 0 of 75,000 slates with a
  never-clicked item), and all 31,587 pooled clicks went to those items. So round 1 tells us nothing about new or
  never-clicked items: no team offered one.
- Catalogue: 8,006 items, 558 launch inside the round-2 window. 298 of the 5,607 items ever clicked (5.3 %) are no
  longer in the catalogue at all.

<details><summary>r2_input_check.py (run: <code>python -I r2_input_check.py INPUT_DIR</code>; same script for round 1)</summary>

```python
#!/usr/bin/env python3
"""Round input check for the re-offer rule: how many x_pred rows have a valid past click to re-offer?

  python r2_input_check.py INPUT_DIR [--config round_config.json]

Mirrors reoffer_recent (luka/r1-final solution.py): the user's clicked items in the feedback, strictly before the row's
time, re-offered if valid at the row's time (valid_from <= t < valid_to in this round's catalogue).
"""
import argparse
import hashlib
import json
import os

import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
pl.Config.set_tbl_hide_dataframe_shape(True)
DAY = 86400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    a = ap.parse_args()
    d = a.input_dir
    cfg_p = os.path.join(d, "round_config.json")
    if os.path.exists(cfg_p):
        cfg = json.load(open(cfg_p))
        for kind, lst in cfg.get("files", {}).items():
            for f in lst:
                p = os.path.join(d, f["file"])
                if f["file"].endswith(".parquet") and os.path.exists(p):
                    ok = hashlib.sha256(open(p, "rb").read()).hexdigest() == f["sha256"]
                    print(f"sha256 {f['file']}: {'OK' if ok else 'MISMATCH'}")
        print("window", cfg.get("window"))

    fb = pl.read_parquet(os.path.join(d, "feedback_long.parquet"))
    xp = pl.read_parquet(os.path.join(d, "x_pred.parquet"))
    cat = pl.read_parquet(os.path.join(d, "catalog.parquet"))
    print("feedback cols", fb.columns, "| x_pred cols", xp.columns, "| catalog cols", cat.columns)
    item = "itemID" if "itemID" in fb.columns else "item_id"
    fb = fb.rename({item: "item"})
    cat = cat.rename({"itemID" if "itemID" in cat.columns else "item_id": "item"})
    fb = fb.with_columns(pl.col("timestamp").cast(pl.Int64), pl.col("clicked").cast(pl.Int8))
    xp = xp.with_columns(pl.col("timestamp").cast(pl.Int64))

    ev = fb.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first(),
                                     pl.col("clicked").sum().alias("nclk"), pl.len().alias("size"))
    t0 = int(ev["timestamp"].min())
    day0 = t0 - t0 % DAY
    ev = ev.with_columns(((pl.col("timestamp") - day0) // DAY).alias("day"))
    print(f"\nfeedback: {ev.height:,} events, {fb.height:,} rows, users {ev['user_id'].n_unique():,}")
    print(ev.group_by("day").agg(pl.len().alias("events"), (pl.col("nclk") > 0).mean().alias("click_rate"),
                                 pl.col("size").mean().alias("slate_size")).sort("day"))

    print(f"\nx_pred: {xp.height:,} rows, {xp['user_id'].n_unique():,} users, "
          f"t {xp['timestamp'].min()} .. {xp['timestamp'].max()} (days {((xp['timestamp'].min() - day0) // DAY)}"
          f"..{((xp['timestamp'].max() - day0) // DAY)} from first feedback day)")

    # per-user state from the feedback (all feedback is before the x_pred window)
    assert int(fb["timestamp"].max()) < int(xp["timestamp"].min()), "feedback overlaps x_pred"
    imp_users = set(fb["user_id"].unique().to_list())
    clk = fb.filter(pl.col("clicked") == 1).select("user_id", "item", "timestamp")
    clk_users = set(clk["user_id"].unique().to_list())

    vf = dict(zip(cat["item"].to_list(), cat["valid_from"].cast(pl.Int64).to_list()))
    vt = dict(zip(cat["item"].to_list(), cat["valid_to"].cast(pl.Int64).to_list()))
    by_user = {}
    for u, it, t in zip(clk["user_id"].to_list(), clk["item"].to_list(), clk["timestamp"].to_list()):
        by_user.setdefault(u, []).append((t, it))
    for u in by_user:
        by_user[u].sort()

    cls, nvalid, recent_ok, xday = [], [], [], []
    for u, t in zip(xp["user_id"].to_list(), xp["timestamp"].to_list()):
        xday.append((t - day0) // DAY)
        if u not in imp_users:
            cls.append("cold: no impressions"); nvalid.append(0); recent_ok.append(False); continue
        h = by_user.get(u)
        if not h:
            cls.append("cold: shown, never clicked"); nvalid.append(0); recent_ok.append(False); continue
        items = [it for (_, it) in h]
        ok = [it in vf and vf[it] <= t < vt[it] for it in items]
        n = len({it for it, o in zip(items, ok) if o})
        nvalid.append(n)
        recent_ok.append(bool(ok[-1]))
        cls.append("warm: valid past click" if n else "warm: no valid past click")
    r = pl.DataFrame({"cls": cls, "nvalid": nvalid, "recent_ok": recent_ok, "day": xday})
    n = r.height
    print("\nrow classes:")
    print(r.group_by("cls").agg(pl.len().alias("rows"), (pl.len() / n).alias("share")).sort("cls"))
    cov = (r["nvalid"] > 0).mean()
    print(f"\nre-offer coverage (rows with >=1 valid past click): {cov:.4f}  ({int((r['nvalid'] > 0).sum()):,} / {n:,})")
    w = r.filter(pl.col("nvalid") > 0)
    print(f"  among covered rows: mean valid past clicks {w['nvalid'].mean():.2f}, median {w['nvalid'].median():.0f}; "
          f"most recent click itself valid {w['recent_ok'].mean():.4f} (else an older one is used)")
    print("coverage by x_pred day:")
    print(r.group_by("day").agg(pl.len().alias("rows"), (pl.col("nvalid") > 0).mean().alias("coverage"),
                                pl.col("cls").str.starts_with("cold").mean().alias("cold_share")).sort("day"))

    # catalogue: items valid in the window; how many clicked items are valid at window start / end
    tmin, tmax = int(xp["timestamp"].min()), int(xp["timestamp"].max())
    cv = cat.with_columns(pl.col("valid_from").cast(pl.Int64), pl.col("valid_to").cast(pl.Int64))
    print(f"\ncatalogue: {cat.height:,} items; valid at first x_pred time {cv.filter((pl.col('valid_from') <= tmin) & (pl.col('valid_to') > tmin)).height:,}, "
          f"at last {cv.filter((pl.col('valid_from') <= tmax) & (pl.col('valid_to') > tmax)).height:,}; "
          f"launch inside window {cv.filter(pl.col('valid_from') > tmin).height:,}")
    ci = set(clk["item"].unique().to_list())
    print(f"distinct clicked items {len(ci):,}; in this catalogue {len(ci & set(vf)):,} "
          f"({len(ci & set(vf)) / max(len(ci), 1):.3f})")
    return {it for it in vf}


if __name__ == "__main__":
    main()
```

</details>
