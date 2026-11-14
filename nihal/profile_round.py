#!/usr/bin/env python3
"""Profile a Phase 2 round data directory the moment it is released (run by a person on the VM or a laptop copy).

  python nihal/profile_round.py ~/data/round-N/phase-2-round-N-input [--prev ~/data/round-M/phase-2-round-M-input]
                                [--verify] [--json OUT.json]

Answers the questions that decide the round plan in the first 10 minutes:
  - how many x_pred rows / users, and what share of users are COLD (never in feedback)
  - how many catalogue items are valid at each row's timestamp (rows with 0 valid items score 0 whatever we do)
  - feedback size, click rate, and how much of the catalogue the feedback has ever displayed (new-item share)
  - whether the most-clicked items are still valid during the x_pred window
  - with --prev: catalogue churn (items added / delisted) and how many feedback events are new
  - with --verify: SHA-256 of every file in round_config.json

Reads only CSV/Parquet with pandas (both venvs have it). Never writes inside the data directory.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load(data_dir):
    d = Path(data_dir)
    x = pd.read_csv(d / "x_pred.csv", dtype={"rowid": str, "user_id": str})
    cat = pd.read_csv(d / "catalog.csv", dtype={"itemID": str})
    pq = d / "feedback_long.parquet"
    fb = pd.read_parquet(pq) if pq.exists() else pd.read_csv(d / "feedback_long.csv", dtype={"itemID": str, "user_id": str})
    fb["itemID"] = fb["itemID"].astype(str)
    fb["user_id"] = fb["user_id"].astype(str)
    return x, cat, fb


def valid_counts(cat, ts):
    """Number of catalogue items valid at each timestamp, [valid_from, valid_to); empty valid_to = open. Vectorised."""
    vf = np.sort(cat["valid_from"].fillna(-np.inf).to_numpy(dtype=float))
    vt = np.sort(cat["valid_to"].fillna(np.inf).to_numpy(dtype=float))
    ts = np.asarray(ts, dtype=float)
    started = np.searchsorted(vf, ts, side="right")   # valid_from <= t
    ended = np.searchsorted(vt, ts, side="right")     # valid_to <= t
    return started - ended


def verify(data_dir):
    d = Path(data_dir)
    manifest = json.load(open(d / "round_config.json"))["files"]
    bad = []
    for _, entries in manifest.items():
        for e in entries:
            h = hashlib.sha256(open(d / e["file"], "rb").read()).hexdigest()
            if h != e["sha256"]:
                bad.append(e["file"])
    return bad


def profile(data_dir, prev=None, do_verify=False):
    x, cat, fb = load(data_dir)
    out = {"data_dir": str(data_dir)}

    out["x_pred_rows"] = len(x)
    out["x_pred_users"] = int(x["user_id"].nunique())
    seen = set(fb["user_id"].unique())
    cold_mask = ~x["user_id"].isin(seen)
    out["cold_row_share"] = round(float(cold_mask.mean()), 4)
    out["cold_user_share"] = round(float((~pd.Series(x["user_id"].unique()).isin(seen)).mean()), 4)
    out["x_pred_ts_min"], out["x_pred_ts_max"] = int(x["timestamp"].min()), int(x["timestamp"].max())

    vc = valid_counts(cat, x["timestamp"])
    out["catalog_items"] = len(cat)
    out["valid_items_per_row"] = {"min": int(vc.min()), "median": float(np.median(vc)), "max": int(vc.max())}
    out["rows_with_zero_valid"] = int((vc == 0).sum())

    ev = fb.groupby("event_id")["clicked"].max()
    out["feedback_events"] = int(len(ev))
    out["feedback_impressions"] = len(fb)
    out["feedback_click_rate"] = round(float(ev.mean()), 4)
    out["slate_size_median"] = float(fb.groupby("event_id").size().median())
    # #95 L4: slate shape (round 2+ feedback holds the pooled slates of every team)
    per = fb.groupby("event_id")
    ent, dis = per.size(), per["itemID"].nunique()
    out["slates"] = {"entries_per_slate": {"min": int(ent.min()), "median": float(ent.median()), "max": int(ent.max())},
                     "distinct_items_per_slate": {"min": int(dis.min()), "median": float(dis.median()),
                                                  "max": int(dis.max())},
                     "slates_with_duplicates_share": round(float((ent > dis).mean()), 4),
                     "no_click_share": round(float((ev == 0).mean()), 4)}
    if prev:
        # #95 "Needs": does this round's feedback contain the previous round's pooled events (its x_pred window)?
        cfg = Path(prev) / "round_config.json"
        w = json.load(open(cfg)).get("window") if cfg.exists() else None
        if w and len(w) == 2:
            ts_ev = per["timestamp"].first()
            inw = (ts_ev >= w[0]) & (ts_ev < w[1])
            out["prev_window_events"] = int(inw.sum())
            if inw.any():
                ent_w, dis_w = ent[inw], dis[inw]
                out["prev_window_slates"] = {"entries_median": float(ent_w.median()), "entries_max": int(ent_w.max()),
                                             "slates_with_duplicates_share": round(float((ent_w > dis_w).mean()), 4),
                                             "no_click_share": round(float((ev[inw.index[inw]] == 0).mean()), 4)}
    shown = set(fb["itemID"].unique())
    out["catalog_never_displayed_share"] = round(float((~cat["itemID"].isin(shown)).mean()), 4)

    clicks = fb[fb["clicked"] == 1]["itemID"].value_counts()
    top = clicks.head(10).rename("clicks").to_frame().join(cat.set_index("itemID"), how="left")
    lo, hi = out["x_pred_ts_min"], out["x_pred_ts_max"]
    vf = top["valid_from"].fillna(-np.inf)
    vt = top["valid_to"].fillna(np.inf)
    top["valid_whole_window"] = (vf <= lo) & (vt > hi)
    top["in_catalog"] = top.index.isin(cat["itemID"])
    out["top_clicked"] = [{"itemID": i, "clicks": int(r.clicks), "in_catalog": bool(r.in_catalog),
                           "valid_whole_window": bool(r.valid_whole_window)} for i, r in top.iterrows()]

    if prev:
        px, pcat, pfb = load(prev)
        a, b = set(pcat["itemID"]), set(cat["itemID"])
        out["churn"] = {"added": len(b - a), "delisted": len(a - b), "kept": len(a & b)}
        out["new_feedback_events"] = int(len(set(fb["event_id"]) - set(pfb["event_id"])))

    if do_verify:
        out["sha256_mismatches"] = verify(data_dir)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--prev")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    out = profile(a.data_dir, a.prev, a.verify)
    print(json.dumps(out, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))
    if out["rows_with_zero_valid"]:
        print(f"NOTE: {out['rows_with_zero_valid']} rows have no valid item at their timestamp (score 0 regardless).",
              file=sys.stderr)


if __name__ == "__main__":
    main()
