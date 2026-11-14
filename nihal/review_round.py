#!/usr/bin/env python3
"""Review a finished round from the released labels (the pooled slates of all teams and the simulated users' picks).

  python nihal/review_round.py ~/data/round-N/phase-2-round-N-input ~/data/round-N/phase-2-round-N-labels.csv \
         [--ours preds.csv] [--top 20] [--json OUT.json]

labels.csv is long format: event_id,user_id,timestamp,itemID,clicked (one row per displayed item).
--ours is a CSV rowid,itemID of what our model.zip yielded on that round's x_pred (make it with nihal/dump_preds.py).

Reports:
  - events, click rate, slate size (distinct items pooled across teams)
  - item league table: times displayed, clicks, share given click = clicks / clicked events where it was on the slate
  - with --ours: rows matched to label events (by user_id + timestamp), how often our item is on the slate, and our
    REALISED share given click (fraction of clicked events where the user picked our item). The official score is
    the simulator's EXPECTED probability, so this is a noisy estimate of it, not the score itself.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def review(data_dir, labels_path, ours_path=None, top=20):
    lab = pd.read_csv(labels_path, dtype={"event_id": str, "user_id": str, "itemID": str})
    out = {}
    ev_click = lab.groupby("event_id")["clicked"].max()
    out["events"] = int(len(ev_click))
    out["click_rate"] = round(float(ev_click.mean()), 4)
    sizes = lab.groupby("event_id")["itemID"].nunique()
    out["slate_size"] = {"min": int(sizes.min()), "median": float(sizes.median()), "max": int(sizes.max())}

    clicked_events = set(ev_click[ev_click == 1].index)
    in_clicked = lab[lab["event_id"].isin(clicked_events)]
    league = pd.DataFrame({
        "displayed": lab.groupby("itemID").size(),
        "clicks": lab.groupby("itemID")["clicked"].sum(),
        "on_clicked_slates": in_clicked.groupby("itemID").size(),
    }).fillna(0)
    league["share_given_click"] = (league["clicks"] / league["on_clicked_slates"].where(league["on_clicked_slates"] > 0)).fillna(0)
    league = league.sort_values(["clicks", "displayed"], ascending=False)
    out["items_displayed"] = int(len(league))
    out["league_top"] = [{"itemID": i, **{k: (round(float(v), 4) if k == "share_given_click" else int(v))
                                         for k, v in r.items()}} for i, r in league.head(top).iterrows()]

    if ours_path:
        x = pd.read_csv(Path(data_dir) / "x_pred.csv", dtype={"rowid": str, "user_id": str})
        ours = pd.read_csv(ours_path, dtype={"rowid": str, "itemID": str}).rename(columns={"itemID": "our_item"})
        ours = ours.merge(x, on="rowid", how="left")
        events = lab.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]]
        m = ours.merge(events, on=["user_id", "timestamp"], how="inner").drop_duplicates("rowid")
        out["ours_rows"] = int(len(ours))
        out["ours_matched_to_events"] = int(len(m))
        slate = lab[["event_id", "itemID", "clicked"]]
        j = m.merge(slate, left_on=["event_id", "our_item"], right_on=["event_id", "itemID"], how="left")
        out["ours_on_slate_share"] = round(float(j["itemID"].notna().mean()), 4) if len(j) else None
        jc = j[j["event_id"].isin(clicked_events)]
        out["ours_clicked_events"] = int(len(jc))
        out["ours_realised_share_given_click"] = round(float((jc["clicked"] == 1).mean()), 4) if len(jc) else None
        out["ours_distinct_items"] = int(ours["our_item"].nunique())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("labels")
    ap.add_argument("--ours")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    out = review(a.data_dir, a.labels, a.ours, a.top)
    print(json.dumps(out, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
