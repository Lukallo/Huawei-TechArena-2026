#!/usr/bin/env python3
"""Self-test for nihal/ round tools on a tiny synthetic round in the organisers' format.  python nihal/test_round_tools.py"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_round  # noqa: E402
import review_round  # noqa: E402

PASSED = 0


def check(name, cond):
    global PASSED
    if not cond:
        raise SystemExit(f"FAIL {name}")
    PASSED += 1
    print(f"ok   {name}")


def make_round(d, seed=0, n_items=30, n_events=400, n_rows=200, delist=()):
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    items = [f"itm_{i:03d}" for i in range(n_items)]
    vf = np.full(n_items, 1000)
    vt = np.full(n_items, 5000).astype(float)
    vt[5] = 2500                                         # item 5 delisted mid-window
    cat = pd.DataFrame({"itemID": items, "valid_from": vf, "valid_to": vt})
    cat = cat[~cat.itemID.isin(delist)]
    cat.to_csv(d / "catalog.csv", index=False)
    rows = []
    for e in range(n_events):
        u = f"usr_{rng.integers(50)}"
        ts = int(rng.integers(1000, 2000))
        shown = rng.choice(items[:20], 5, replace=False)
        click = rng.random() < 0.6
        pick = shown[0] if click else None
        for it in shown:
            rows.append((f"tevt_{seed}_{e}", u, ts, it, int(it == pick)))
    fb = pd.DataFrame(rows, columns=["event_id", "user_id", "timestamp", "itemID", "clicked"])
    fb.to_csv(d / "feedback_long.csv", index=False)
    try:
        fb.to_parquet(d / "feedback_long.parquet")     # the VM has pyarrow; without it the tools fall back to CSV
    except ImportError:
        pass
    x = pd.DataFrame({"rowid": [str(i) for i in range(n_rows)],
                      "user_id": [f"usr_{rng.integers(80)}" for _ in range(n_rows)],
                      "timestamp": rng.integers(2000, 3000, n_rows)})
    x.loc[0, "timestamp"] = 6000                         # no item valid -> zero-valid row
    x.to_csv(d / "x_pred.csv", index=False)
    return cat, fb, x


def main():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        cat, fb, x = make_round(t / "r1", seed=1)
        make_round(t / "r2", seed=2, delist=("itm_029",))

        p = profile_round.profile(t / "r1")
        check("rows", p["x_pred_rows"] == 200)
        check("zero-valid row counted", p["rows_with_zero_valid"] == 1)
        check("cold share in (0,1)", 0 < p["cold_row_share"] < 1)
        check("never-displayed share = 10/30", abs(p["catalog_never_displayed_share"] - 10 / 30) < 1e-3)
        check("valid count matches brute force",
              all(profile_round.valid_counts(cat, [ts])[0] ==
                  int(((cat.valid_from <= ts) & (cat.valid_to > ts)).sum()) for ts in (999, 1000, 2499, 2500, 4999, 5000)))
        p2 = profile_round.profile(t / "r2", prev=t / "r1")
        check("churn delisted 1", p2["churn"] == {"added": 0, "delisted": 1, "kept": 29})

        # labels for round 1 x_pred: one event per row, our item always shown, user picks our item on half the rows
        lab, ours = [], []
        for r in x.itertuples():
            our = "itm_001"
            shown = [our, "itm_002", "itm_003"]
            pick = our if int(r.rowid) % 2 == 0 else "itm_002"
            for it in shown:
                lab.append((f"lev_{r.rowid}", r.user_id, r.timestamp, it, int(it == pick)))
            ours.append((r.rowid, our))
        pd.DataFrame(lab, columns=["event_id", "user_id", "timestamp", "itemID", "clicked"]).to_csv(t / "labels.csv", index=False)
        pd.DataFrame(ours, columns=["rowid", "itemID"]).to_csv(t / "ours.csv", index=False)
        rv = review_round.review(t / "r1", t / "labels.csv", t / "ours.csv")
        check("events", rv["events"] == 200)
        check("click rate 1", rv["click_rate"] == 1.0)
        check("our item always on slate", rv["ours_on_slate_share"] == 1.0)
        check("realised share 0.5", rv["ours_realised_share_given_click"] == 0.5)
        check("league top = itm_001 or itm_002", rv["league_top"][0]["itemID"] in ("itm_001", "itm_002"))

        # history split: x users usr_0..79, feedback users usr_0..49 -> rows of usr_50+ are cold
        seen = set(fb["user_id"])
        n_cold = int((~x["user_id"].isin(seen)).sum())
        bh = rv["by_history"]
        check("history groups cover every matched row", sum(g["rows"] for g in bh.values()) == rv["ours_matched_to_events"])
        check("cold rows = users never in feedback", bh["cold"]["x_pred_rows"] == n_cold and n_cold > 0)
        clicks = fb.groupby("user_id")["clicked"].sum()
        exp = {"seen_no_click": int((x["user_id"].map(clicks) == 0).sum()),
               "1-5": int(x["user_id"].map(clicks).between(1, 5).sum())}
        check("seen_no_click and 1-5 counts match brute force",
              bh["seen_no_click"]["x_pred_rows"] == exp["seen_no_click"] and bh["1-5"]["x_pred_rows"] == exp["1-5"])
        check("match key user_id+timestamp", rv["ours_match_key"] == "user_id+timestamp")

        # where we lose: odd rows picked itm_002, which we never offered
        check("lost events = odd rows", rv["lost_events"] == 100)
        check("lost to itm_002, never offered",
              rv["lost_to_top"][0] == {"itemID": "itm_002", "times_picked_over_ours": 100, "rows_we_offered_it": 0})
        check("lost_by_history sums", sum(rv["lost_by_history"].values()) == 100)

        # same labels as JSONL with rowid -> rowid matching, same numbers
        labdf = pd.read_csv(t / "labels.csv", dtype=str)
        evs = []
        for eid, g in labdf.groupby("event_id", sort=False):
            pick = g.loc[g.clicked == "1", "itemID"]
            evs.append({"event_id": eid, "rowid": eid[4:], "user_id": g.user_id.iloc[0], "timestamp": int(g.timestamp.iloc[0]),
                        "displayed_items": list(g.itemID), "clicked_item": pick.iloc[0] if len(pick) else None})
        pd.DataFrame(evs).to_json(t / "labels.jsonl", orient="records", lines=True)
        rj = review_round.review(t / "r1", t / "labels.jsonl", t / "ours.csv")
        check("jsonl labels: rowid match, same share",
              rj["ours_match_key"] == "rowid" and rj["ours_realised_share_given_click"] == 0.5 and rj["lost_events"] == 100)

        # labels taken from the NEXT round's cumulative feedback, cut to this round's window
        (t / "r1" / "round_config.json").write_text('{"window": [2000, 7000]}')
        nxt = t / "next"
        nxt.mkdir()
        pd.concat([fb.astype(str), labdf]).to_csv(nxt / "feedback_long.csv", index=False)
        rd = review_round.review(t / "r1", nxt, t / "ours.csv")
        check("next-round dir labels: old events cut, same numbers",
              rd["events"] == 200 and rd["ours_realised_share_given_click"] == 0.5 and rd["by_history"] == bh)

        # a labels FILE with the input history mixed in (the round-1 organiser file's shape): cut to the window
        pd.concat([fb.astype(str), labdf]).to_csv(t / "mixed.csv", index=False)
        rm = review_round.review(t / "r1", t / "mixed.csv", t / "ours.csv")
        check("mixed labels file: history cut, same numbers as clean labels",
              rm["events"] == 200 and rm["slates"] == rv["slates"] and rm["league_top"] == rv["league_top"]
              and rm["ours_realised_share_given_click"] == 0.5 and rm["by_history"] == bh)
        check("mixed labels file: cut reported",
              rm["labels_window_cut"] == {"window": [2000, 7000], "events_before": 600, "events_kept": 200})
        rn = review_round.review(t / "r1", t / "mixed.csv", t / "ours.csv", window_cut=False)
        check("--no-window-cut keeps every event", rn["events"] == 600 and "labels_window_cut" not in rn)
        (t / "r1" / "round_config.json").write_text('{"window": [9000, 9999]}')
        try:
            review_round.review(t / "r1", t / "mixed.csv", t / "ours.csv")
            check("labels outside the window stop with a message", False)
        except SystemExit as e:
            check("labels outside the window stop with a message", "wrong round" in str(e))
        (t / "r1" / "round_config.json").write_text('{"window": [2000, 7000]}')

        # #95 L4/L2: the first labels have no duplicates -> overlap can't be seen, and the tool says so
        check("no duplicates: overlap None + note", rv["rivals"]["overlap_share"] is None and "note" in rv["rivals"]
              and rv["rivals"]["duplicates_visible"] is False)
        check("slate diag on 3-item slates", rv["slates"]["entries_per_slate"]["median"] == 3.0
              and rv["slates"]["slates_with_duplicates_share"] == 0.0 and rv["slates"]["no_click_share"] == 0.0)

        # pooled slates with cross-team duplicates: on even rows a rival also offers our item
        plab = []
        for r in x.itertuples():
            i = int(r.rowid)
            shown = ["itm_001", "itm_001", "itm_002", "itm_003"] if i % 2 == 0 else ["itm_001", "itm_002", "itm_003"]
            pick = "itm_001" if i % 3 == 0 else ("itm_002" if i % 7 else None)
            for it in shown:
                plab.append((f"pev_{i}", r.user_id, r.timestamp, it, int(it == pick)))
        pd.DataFrame(plab, columns=["event_id", "user_id", "timestamp", "itemID", "clicked"]).to_csv(t / "pooled.csv", index=False)
        rp = review_round.review(t / "r1", t / "pooled.csv", t / "ours.csv")
        sd, rr = rp["slates"], rp["rivals"]
        n_noclick = sum(1 for i in range(200) if i % 3 and i % 7 == 0)
        check("pooled slate diag", sd["entries_per_slate"] == {"min": 3, "median": 3.5, "max": 4}
              and sd["distinct_items_per_slate"]["max"] == 3 and sd["slates_with_duplicates_share"] == 0.5
              and abs(sd["no_click_share"] - n_noclick / 200) < 1e-4)
        check("overlap share 0.5", rr["duplicates_visible"] and rr["overlap_share"] == 0.5)
        ev_rows = [i for i in range(200) if i % 2 == 0 and (i % 3 == 0 or i % 7)]
        exp_w = sum(1 for i in ev_rows if i % 3 == 0) / len(ev_rows)
        check("win with overlap matches brute force",
              rr["win_with_overlap"]["clicked_events"] == len(ev_rows)
              and abs(rr["win_with_overlap"]["realised_share_given_click"] - round(exp_w, 4)) < 1e-4)
        riv = {d["itemID"]: d["rival_entries"] for d in rr["rival_top"]}
        check("rival entries = slate minus our one copy", rr["rival_entries"] == 500
              and riv == {"itm_002": 200, "itm_003": 200, "itm_001": 100})

        # profile --prev: does this round's feedback hold the previous round's window events?
        r1b = t / "r1b"
        shutil.copytree(t / "r1", r1b)
        for f in ("feedback_long.parquet", "round_config.json"):
            (r1b / f).unlink(missing_ok=True)
        pd.concat([fb.astype(str), pd.read_csv(t / "pooled.csv", dtype=str)]).to_csv(r1b / "feedback_long.csv", index=False)
        pb = profile_round.profile(r1b, prev=t / "r1")
        check("prev-window pooled events found", pb["prev_window_events"] == 200
              and pb["prev_window_slates"]["entries_max"] == 4 and pb["prev_window_slates"]["slates_with_duplicates_share"] == 0.5)

        # dump_preds on a trivial solution
        sol = t / "sol"
        sol.mkdir()
        (sol / "solution.py").write_text(
            "import csv\n"
            "def predict(data_dir, batch_size=256):\n"
            "    rows = list(csv.DictReader(open(data_dir + '/x_pred.csv')))\n"
            "    for i in range(0, len(rows), batch_size):\n"
            "        yield [(r['rowid'], 'itm_001') for r in rows[i:i + batch_size]]\n")
        res = subprocess.run([sys.executable, str(HERE / "dump_preds.py"), str(sol), str(t / "r1"), str(t / "p.csv"),
                              "--batch-size", "64"], capture_output=True, text=True)
        check("dump_preds runs", res.returncode == 0)
        check("dump_preds rows", len(pd.read_csv(t / "p.csv")) == 200)
        res = subprocess.run([sys.executable, str(HERE / "profile_round.py"), str(t / "r1")], capture_output=True, text=True)
        check("profile CLI runs", res.returncode == 0 and '"x_pred_rows": 200' in res.stdout)
    print(f"{PASSED}/{PASSED} passed")


if __name__ == "__main__":
    main()
