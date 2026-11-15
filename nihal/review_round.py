#!/usr/bin/env python3
"""Review a finished round from the released labels (the pooled slates of all teams and the simulated users' picks).

  python nihal/review_round.py ROUND_INPUT_DIR LABELS [--ours preds.csv] [--top 20] [--json OUT.json]

ROUND_INPUT_DIR is the round's own input (x_pred.csv + the feedback we trained on); it defines user history.
LABELS is any of (the organisers' labels format was not published in advance, so all are accepted):
  - long CSV: event_id,user_id,timestamp,itemID,clicked (one row per displayed item), optionally with rowid
  - JSONL: event_id,user_id,timestamp,displayed_items,clicked_item (null = no click), optionally with rowid
  - the NEXT round's input directory: its cumulative feedback, cut to this round's window from round_config.json
A labels FILE is cut to that window too (the round-1 file also held the input history); --no-window-cut keeps all.
The JSON reports the cut as labels_window_cut.
--ours is a CSV rowid,itemID of what our model.zip yielded on that round's x_pred (make it with nihal/dump_preds.py).

Reports:
  - events, click rate, slate size (distinct items pooled across teams)
  - item league table: times displayed, clicks, share given click = clicks / clicked events where it was on the slate
  - with --ours:
      - rows matched to label events (by rowid if LABELS has one, else user_id + timestamp), how often our item is on
        the slate, and our REALISED share given click (fraction of clicked events where the user picked our item)
      - the same split by the user's history in ROUND_INPUT_DIR: cold (never seen), seen_no_click, 1-5, 6-20, 21+ clicks
      - where we lose: the items users picked instead of ours, and for the league's top items how often we offered them
      - rivals (#95 L2): how often a rival offered our item too (only visible if the slates keep cross-team
        duplicates), win rate with vs without overlap, and the items rivals offer most and how often we offer them
  - slates (#95 L4, always): entries and distinct items per slate, cross-team duplicate share, no-click share
    The official score is the simulator's EXPECTED probability, so the realised share is a noisy estimate of it,
    not the score itself. Advisory only: nothing ships without the paired check + check_local + review.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

HISTORY_BINS = [("cold", None), ("seen_no_click", 0), ("1-5", 5), ("6-20", 20), ("21+", float("inf"))]


def _long_from_events(ev):
    """JSONL-style events (displayed_items list, clicked_item) -> long format."""
    keep = [c for c in ("event_id", "user_id", "timestamp", "rowid") if c in ev.columns]
    lg = ev[keep + ["displayed_items", "clicked_item"]].explode("displayed_items").rename(columns={"displayed_items": "itemID"})
    lg = lg.dropna(subset=["itemID"])
    lg["clicked"] = (lg["itemID"] == lg["clicked_item"]).astype(int)
    return lg.drop(columns="clicked_item")


def _read_feedback_dir(d):
    d = Path(d)
    if (d / "feedback_long.parquet").exists():
        return pd.read_parquet(d / "feedback_long.parquet")
    if (d / "feedback_long.csv").exists():
        return pd.read_csv(d / "feedback_long.csv", dtype={"event_id": str, "user_id": str, "itemID": str})
    ev = pd.read_json(d / "feedback.jsonl", lines=True, convert_dates=False, dtype={"event_id": str, "user_id": str})
    return _long_from_events(ev)


def round_window(data_dir):
    cfg = Path(data_dir) / "round_config.json"
    if cfg.exists():
        w = json.load(open(cfg)).get("window")
        if w and len(w) == 2:
            return int(w[0]), int(w[1])
    return None


def load_labels(labels, data_dir, window_cut=True):
    """Labels in long form. A labels FILE is cut to this round's round_config window too (window_cut, default on):
    the round-1 organiser file also carried the 99,998 input-history events, which skew the slate and league stats."""
    p = Path(labels)
    cut = None
    if p.is_dir():
        lab = _read_feedback_dir(p)
        w = round_window(data_dir)
        if w is None:
            raise SystemExit(f"LABELS is a directory but {data_dir}/round_config.json has no window to cut it with")
        lab = lab[(lab["timestamp"] >= w[0]) & (lab["timestamp"] < w[1])]
        if lab.empty:
            raise SystemExit(f"no events in {p} fall inside this round's window {w}")
    elif p.suffix in (".jsonl", ".json"):
        lab = _long_from_events(pd.read_json(p, lines=True, convert_dates=False,
                                             dtype={"event_id": str, "user_id": str, "rowid": str}))
    else:
        lab = pd.read_csv(p, dtype={"event_id": str, "user_id": str, "itemID": str, "rowid": str})
    w = round_window(data_dir)
    if not p.is_dir() and window_cut and w is not None and "timestamp" in lab.columns:
        ts = pd.to_numeric(lab["timestamp"], errors="coerce")
        inside = (ts >= w[0]) & (ts < w[1])
        n_before = int(lab["event_id"].nunique())
        lab = lab[inside]
        if lab.empty:
            raise SystemExit(f"no events in {p} fall inside this round's window {w} (wrong round? --no-window-cut "
                             "keeps every event)")
        cut = {"window": list(w), "events_before": n_before, "events_kept": int(lab["event_id"].nunique())}
        if cut["events_kept"] < n_before:
            import sys
            print(f"[review_round] labels cut to round window {w}: kept {cut['events_kept']:,} of {n_before:,} "
                  "events (the rest are earlier history)", file=sys.stderr)
    for c in ("event_id", "user_id", "itemID"):
        lab[c] = lab[c].astype(str)
    if "rowid" in lab.columns:
        lab["rowid"] = lab["rowid"].astype(str)
    lab["clicked"] = lab["clicked"].fillna(0).astype(int)
    lab.attrs["window_cut"] = cut
    return lab


def history_group(x, fb):
    """Label each x_pred row by the user's click history in the round's input feedback."""
    clicks = fb.groupby("user_id")["clicked"].sum()
    n = x["user_id"].map(clicks)                                  # NaN = never seen
    g = pd.Series("21+", index=x.index)
    g[n <= 20] = "6-20"
    g[n <= 5] = "1-5"
    g[n == 0] = "seen_no_click"
    g[n.isna()] = "cold"
    return g


def _mmm(s):
    return {"min": int(s.min()), "median": float(s.median()), "max": int(s.max())} if len(s) else None


def slate_diagnostics(lab):
    """#95 L4: slate shape from the raw label rows (before any dedupe). Cross-team duplicates show up as the same
    item more than once in one event's slate, if the organisers keep them."""
    per = lab.groupby("event_id")
    entries = per.size()
    distinct = per["itemID"].nunique()
    clicked = per["clicked"].max()
    return {
        "events": int(len(entries)),
        "entries_per_slate": _mmm(entries),
        "distinct_items_per_slate": _mmm(distinct),
        "slates_with_duplicates_share": round(float((entries > distinct).mean()), 4),
        "duplicate_entries_share": round(float(1 - distinct.sum() / entries.sum()), 4),
        "no_click_share": round(float((clicked == 0).mean()), 4),
        "slate_size_hist": {str(k): int(v) for k, v in distinct.value_counts().sort_index().items()},
    }


def _share_stats(j, clicked_events):
    """j: one row per matched x_pred row with event_id, on_slate (bool), picked_ours (bool)."""
    jc = j[j["event_id"].isin(clicked_events)]
    return {
        "rows": int(len(j)),
        "on_slate_share": round(float(j["on_slate"].mean()), 4) if len(j) else None,
        "clicked_events": int(len(jc)),
        "realised_share_given_click": round(float(jc["picked_ours"].mean()), 4) if len(jc) else None,
    }


def review(data_dir, labels_path, ours_path=None, top=20, window_cut=True):
    lab = load_labels(labels_path, data_dir, window_cut)
    out = {}
    if lab.attrs.get("window_cut"):
        out["labels_window_cut"] = lab.attrs["window_cut"]
    ev_click = lab.groupby("event_id")["clicked"].max()
    out["events"] = int(len(ev_click))
    out["click_rate"] = round(float(ev_click.mean()), 4)
    sizes = lab.groupby("event_id")["itemID"].nunique()
    out["slate_size"] = {"min": int(sizes.min()), "median": float(sizes.median()), "max": int(sizes.max())}
    out["slates"] = slate_diagnostics(lab)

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
        x["history"] = history_group(x, _read_feedback_dir(data_dir).astype({"user_id": str}))
        ours = pd.read_csv(ours_path, dtype={"rowid": str, "itemID": str}).rename(columns={"itemID": "our_item"})
        ours = ours.merge(x, on="rowid", how="left")
        if "rowid" in lab.columns:
            events = lab.drop_duplicates("event_id")[["event_id", "rowid"]]
            m = ours.merge(events, on="rowid", how="inner")
            out["ours_match_key"] = "rowid"
        else:
            events = lab.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]]
            m = ours.merge(events, on=["user_id", "timestamp"], how="inner")
            out["ours_match_key"] = "user_id+timestamp"
        m = m.drop_duplicates("rowid")
        out["ours_rows"] = int(len(ours))
        out["ours_matched_to_events"] = int(len(m))

        slate = lab[["event_id", "itemID", "clicked"]].drop_duplicates(["event_id", "itemID"])
        j = m.merge(slate, left_on=["event_id", "our_item"], right_on=["event_id", "itemID"], how="left")
        j["on_slate"] = j["itemID"].notna()
        j["picked_ours"] = j["clicked"].fillna(0).astype(int) == 1
        s = _share_stats(j, clicked_events)
        out["ours_on_slate_share"] = s["on_slate_share"]
        out["ours_clicked_events"] = s["clicked_events"]
        out["ours_realised_share_given_click"] = s["realised_share_given_click"]
        out["ours_distinct_items"] = int(ours["our_item"].nunique())

        out["by_history"] = {}
        for name, _ in HISTORY_BINS:
            g = j[j["history"] == name]
            out["by_history"][name] = {"x_pred_rows": int((x["history"] == name).sum()), **_share_stats(g, clicked_events)}

        # where we lose: clicked events where we were on the slate but the user picked something else
        lost = j[j["event_id"].isin(clicked_events) & j["on_slate"] & ~j["picked_ours"]]
        picks = lab[lab["clicked"] == 1][["event_id", "itemID"]].rename(columns={"itemID": "picked"})
        lost = lost[["event_id", "our_item", "history"]].merge(picks, on="event_id", how="inner")
        out["lost_events"] = int(len(lost))
        offered = ours["our_item"].value_counts()
        won_instead = lost["picked"].value_counts().head(top)
        out["lost_to_top"] = [{"itemID": i, "times_picked_over_ours": int(n), "rows_we_offered_it": int(offered.get(i, 0))}
                              for i, n in won_instead.items()]
        out["lost_by_history"] = {k: int(v) for k, v in lost["history"].value_counts().items()}
        out["league_top_we_offered"] = [{"itemID": r["itemID"], "clicks": r["clicks"],
                                         "rows_we_offered_it": int(offered.get(r["itemID"], 0))}
                                        for r in out["league_top"]]
        out["rivals"] = rival_overlap(lab, j, clicked_events, offered, top)
    return out


def rival_overlap(lab, j, clicked_events, offered, top=20):
    """#95 L2 measurement: rivals' slate = pooled slate minus our one entry. Overlap = a rival offered our item too,
    visible only as a second copy of it in the slate (if the organisers collapse duplicates, it can't be seen)."""
    copies = lab.groupby(["event_id", "itemID"]).size().rename("copies").reset_index()
    any_dups = bool((copies["copies"] > 1).any())
    jj = j.merge(copies, left_on=["event_id", "our_item"], right_on=["event_id", "itemID"], how="left",
                 suffixes=("", "_c"))
    jj["copies"] = jj["copies"].fillna(0).astype(int)
    on = jj[jj["on_slate"]]
    res = {"duplicates_visible": any_dups}
    if any_dups:
        on = on.assign(overlap=on["copies"] >= 2)
        res["overlap_share"] = round(float(on["overlap"].mean()), 4) if len(on) else None
        res["win_with_overlap"] = _share_stats(on[on["overlap"]], clicked_events)
        res["win_without_overlap"] = _share_stats(on[~on["overlap"]], clicked_events)
    else:
        res["overlap_share"] = None
        res["note"] = ("no item appears twice in any slate: the pooled slates collapse duplicates, so whether a rival "
                       "also offered our item can't be seen from the labels")
    # what rivals offer on the events we were matched to: all entries minus our own one copy
    ev = set(j["event_id"])
    allc = lab[lab["event_id"].isin(ev)]["itemID"].value_counts()
    ours_on = on["our_item"].value_counts()
    riv = allc.subtract(ours_on, fill_value=0)
    riv = riv[riv > 0].sort_values(ascending=False)
    res["rival_entries"] = int(riv.sum())
    res["rival_distinct_items"] = int(len(riv))
    res["rival_top"] = [{"itemID": i, "rival_entries": int(n), "rows_we_offered_it": int(offered.get(i, 0))}
                        for i, n in riv.head(top).items()]
    topset = set(riv.head(top).index)
    res["our_rows_on_rival_top_share"] = round(float(j["our_item"].isin(topset).mean()), 4) if len(j) else None
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("labels")
    ap.add_argument("--ours")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--json")
    ap.add_argument("--no-window-cut", action="store_true",
                    help="keep label-file events outside ROUND_INPUT_DIR/round_config.json's window")
    a = ap.parse_args(argv)
    out = review(a.data_dir, a.labels, a.ours, a.top, window_cut=not a.no_window_cut)
    print(json.dumps(out, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
