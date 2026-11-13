#!/usr/bin/env python3
"""Build-time step of build_zip.sh: venue round data -> the market format venue/build.py trains on, plus the files
solution.py reads next to itself. Reads everything through solution.py's COLS / FILES (one column map).

  python venue/solution/prepare.py DATA_DIR MARKET_OUT EXTRAS_OUT [--released PATH] [--team LABEL] [--own-only]

MARKET_OUT  history.parquet (event_id, user_id, item_id, timestamp, clicked; dense int ids, epoch seconds),
            catalogue.parquet (item_id: every dense id)
EXTRAS_OUT  item_ids.json   dense model id -> item key (text), catalogue items first, then feedback-only items
            popular.json    item keys by clicks in the last 7 days of the feedback, then all clicks (top 1000)
            masked.json     {"own_rejected": {user: [items]}, "rival_offered": {user: [items]}} from --released
                            (default: DATA_DIR's feedback): our rows (team LABEL) with clicked = 0, and the items any
                            other team offered those users (only pairs we rejected: what maskx needs)
            prep.json       counts and the columns used
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import solution as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("market_out")
    ap.add_argument("extras_out")
    ap.add_argument("--released", default=None, help="released feedback (file or folder); default: DATA's feedback")
    ap.add_argument("--team", default=None, help="our label in the feedback team column (policy mask)")
    ap.add_argument("--own-only", action="store_true", help="--released holds only our rows (no team column)")
    a = ap.parse_args()
    os.makedirs(a.market_out, exist_ok=True)
    os.makedirs(a.extras_out, exist_ok=True)
    cat, cf = S.read_catalog(a.data)
    excl = {os.path.basename(cf)} | {os.path.basename(f) for f in S._find(a.data, S.FILES["x_pred"])}
    fb, files, cols = S.read_feedback(a.data, excl)
    if fb is None or not fb.height:
        raise SystemExit(f"!! no feedback table with user + item columns in {a.data} (looked for {S.FILES['feedback']}"
                         f"; user {S.COLS['feedback']['user']}, item {S.COLS['feedback']['item']}): edit COLS/FILES")
    if cols["clicked"] is None:
        print("!! WARN: feedback has no clicked/response column: every row counts as a click (the model then has no "
              "negatives; check COLS['feedback']['clicked'])", flush=True)
    if cols["ts"] is None or not np.isfinite(fb["ts"].to_numpy()).any():
        raise SystemExit(f"!! feedback has no usable timestamp column (looked for {S.COLS['feedback']['ts']})")
    fb = fb.filter(pl.col("ts").is_not_nan())
    # dense items: catalogue order, then items only seen in the feedback
    keys = list(cat.keys)
    idx = dict(cat.index)
    for k in fb["item"].unique(maintain_order=True).to_list():
        if k not in idx:
            idx[k] = len(keys)
            keys.append(k)
    users = {u: i for i, u in enumerate(fb["user"].unique(maintain_order=True).to_list())}
    if cols["event"] is not None:
        ev_key = fb["event"].fill_null("")
    else:                                           # no event id: rows sharing (user, timestamp) form one event
        ev_key = fb["user"] + "|" + fb["ts"].cast(pl.Utf8)
    evs = {e: i for i, e in enumerate(ev_key.unique(maintain_order=True).to_list())}
    h = pl.DataFrame({
        "event_id": np.array([evs[e] for e in ev_key.to_list()], np.int64),
        "user_id": np.array([users[u] for u in fb["user"].to_list()], np.int64),
        "item_id": np.array([idx[i] for i in fb["item"].to_list()], np.int64),
        "timestamp": np.floor(fb["ts"].to_numpy()).astype(np.int64),
        "clicked": fb["clicked"].cast(pl.Int8),
    })
    # several teams offering one item in one event: one impression, clicked if any row says so
    h = h.group_by(["event_id", "item_id"], maintain_order=True).agg(
        pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("clicked").max())
    h = h.select("event_id", "user_id", "item_id", "timestamp", "clicked").sort(["timestamp", "event_id", "item_id"])
    h.write_parquet(os.path.join(a.market_out, "history.parquet"))
    pl.DataFrame({"item_id": np.arange(len(keys), dtype=np.int64)}).write_parquet(
        os.path.join(a.market_out, "catalogue.parquet"))
    json.dump(keys, open(os.path.join(a.extras_out, "item_ids.json"), "w"))
    cl = fb.filter(pl.col("clicked"))
    tmax = float(cl["ts"].max()) if cl.height else 0.0
    rec = cl.filter(pl.col("ts") >= tmax - 7 * 86400)["item"].value_counts(sort=True)
    allc = cl["item"].value_counts(sort=True)
    pop = list(dict.fromkeys(rec["item"].to_list() + allc["item"].to_list()))[:1000]
    json.dump(pop, open(os.path.join(a.extras_out, "popular.json"), "w"))
    # policy mask: our rejected / skipped offers
    masked, minfo = {}, {"team": a.team}
    if a.team is not None or a.own_only:
        src = a.released or a.data
        rf, rfiles, rcols = S.read_feedback(src, excl if src == a.data else ())
        if rf is None:
            raise SystemExit(f"!! --released {src}: no feedback table with user + item columns")
        if a.own_only:
            if rcols["team"] is not None and rf["team"].n_unique() > 1:
                raise SystemExit(f"!! --own-only but the team column {rcols['team']} holds "
                                 f"{rf['team'].value_counts().to_dicts()}: pass --team LABEL")
            own = rf.with_columns(pl.lit("__us__").alias("team"))
            a.team = "__us__"
        else:
            if rcols["team"] is None:
                raise SystemExit(f"!! --released has no team column (looked for {S.COLS['feedback']['team']}; "
                                 f"columns found {rcols}): edit COLS or pass --own-only if it holds only our rows")
            labels = rf["team"].cast(pl.Utf8).value_counts(sort=True)
            own = rf.filter(pl.col("team") == str(a.team))
            if not own.height:
                raise SystemExit(f"!! no row with team == {a.team!r}; labels: "
                                 f"{dict(zip(labels['team'].to_list(), labels['count'].to_list()))}")
        if rcols["clicked"] is None:
            raise SystemExit("!! --released has no clicked/response column: cannot tell rejections")
        own_rej, riv = S.own_and_rival(own if a.own_only else rf, a.team)
        riv = {u: sorted(riv.get(u, set()) & s) for u, s in own_rej.items() if riv.get(u, set()) & s}
        masked = {"own_rejected": {u: sorted(s) for u, s in own_rej.items()}, "rival_offered": riv}
        n_x = sum(len(S.policy_rejections("maskx", own_rej, {u: set(v) for u, v in riv.items()}).get(u, ()))
                  for u in own_rej)
        minfo.update(files=rfiles, own_rows=own.height, users=len(own_rej), pairs=sum(map(len, own_rej.values())),
                     maskx_pairs=n_x, rival_teams=rf.filter(pl.col("team") != str(a.team))["team"].n_unique())
        print(f"mask: baked {minfo['pairs']} rejected pairs for {minfo['users']} users from {own.height} of our rows "
              f"(team {a.team!r}) in {len(rfiles)} file(s); maskx keeps {n_x} (rival teams seen: "
              f"{minfo['rival_teams']})", flush=True)
    else:
        print("!! WARN: no --team: nothing baked for mask / maskx (laneA needs none; round 1 is fine)", flush=True)
    json.dump(masked, open(os.path.join(a.extras_out, "masked.json"), "w"))
    info = {"catalog_file": cf, "catalog_cols": cat.cols_used, "catalog_items": cat.n, "feedback_files": files,
            "feedback_cols": cols, "feedback_rows": fb.height, "history_rows": h.height,
            "events": len(evs), "users": len(users), "items_dense": len(keys), "clicks": int(h["clicked"].sum()),
            "mask": minfo,
            "history_md5": hashlib.md5(open(os.path.join(a.market_out, "history.parquet"), "rb").read()).hexdigest()}
    json.dump(info, open(os.path.join(a.extras_out, "prep.json"), "w"), indent=1, default=str)
    print("prepare: " + json.dumps({k: v for k, v in info.items() if k != "feedback_files"}, default=str), flush=True)


if __name__ == "__main__":
    main()
