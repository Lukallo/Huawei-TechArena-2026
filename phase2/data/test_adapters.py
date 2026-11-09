#!/usr/bin/env python3
"""Tests for phase2/data/adapters.py on the committed raw-format fixtures (phase2/data/fixtures/), plus an end-to-end
smoke on a scaled fixture: adapter -> lane A fit/score (offer.py) -> market world (sim.World.from_synth) ->
SASRec build_sequences + 1 epoch.

    python phase2/data/test_adapters.py [--no-e2e]

Checks per dataset: Phase 1 columns; 10 distinct items per event; at most one click and it is the positive record;
histories <= 20, oldest first, strictly before the event, items consistent with the user's earlier positives;
train in [T0, CUT), one eval event per user at/after CUT and it is the user's first; JSON fields parse;
eval_labels / row_meta / truth.npz consistent; histories.jsonl typed; plus hand-placed records mapped exactly.
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import adapters as A  # noqa: E402

FX = os.path.join(HERE, "fixtures")
CUT = A.T0 + 7 * A.DAY
OK, FAIL = [], []
COLS = ["rowid", "event_id", "user_id", "item_id", "timestamp", "time_bucket", "day_type", "history_item_ids",
        "history_timestamps"]


def check(name, cond, info=""):
    (OK if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {info}")


RAW = {
    "lastfm": ["lastfm-1k_sample.tsv"],
    "movielens": ["ml-1m_ratings_sample.dat"],
    "kuairand": ["kuairand_log_standard_sample.csv", "kuairand_log_random_sample.csv"],
    "yambda": ["yambda_multi_event_sample.parquet"],
    "retailrocket": ["retailrocket_events_sample.csv"],
    "amazon": ["amazon_ratings_Beauty_sample.csv"],
    "amazon_json": ["amazon_reviews_Beauty_5_sample.json.gz"],
}


def convert(ds, out, raw_dir=FX, **kw):
    reader, d = A.DATASETS[ds.split("_")[0]]
    log = reader([os.path.join(raw_dir, f) for f in RAW[ds]])
    opts = dict(event_types=d["event_types"], time_mode=d["time_mode"], neg_window=d["neg_window"], dataset=ds)
    opts.update(kw)
    return log, A.build(log, out, **opts)


def hand_checks():
    """Exact typed-event mapping on the hand-placed records of each fixture."""
    f = lambda ds: A.DATASETS[ds][0]([os.path.join(FX, x) for x in RAW[ds]])  # noqa: E731
    lf = f("lastfm").filter(pl.col("user") == "user_000900").sort("ts")
    check("lastfm: gap<60s -> skip, then play, then replay", lf["etype"].to_list() == ["skip", "play", "replay"],
          str(lf["etype"].to_list()))
    check("lastfm: response map", lf["response"].to_list() == [0, 1, 1])
    ya = f("yambda").filter(pl.col("user") == "900").sort("ts")
    check("yambda: 30% skip, 80% play, 90% replay, like; unlike dropped",
          ya["etype"].to_list() == ["skip", "play", "replay", "like"], str(ya["etype"].to_list()))
    check("yambda: rand = 1 - is_organic; ts in seconds (x5)",
          ya["rand"].to_list() == [1, 0, 0, 0] and ya["ts"][1] - ya["ts"][0] == 250)
    kr = f("kuairand").filter(pl.col("user") == "900").sort("ts")
    check("kuairand: click+like -> like, hate -> dislike, random impression",
          kr["etype"].to_list() == ["like", "dislike", "impression"] and kr["rand"].to_list() == [0, 0, 1]
          and kr["response"].to_list() == [1, 0, 0], str(kr.select("etype", "rand").rows()))
    ml = f("movielens").filter(pl.col("user") == "901").sort("ts")
    check("movielens: 4 -> rate_hi, 3 -> rate_lo, 5 -> rate_hi", ml["etype"].to_list() == ["rate_hi", "rate_lo", "rate_hi"])
    rr = f("retailrocket").filter(pl.col("user") == "900").sort("ts")
    check("retailrocket: view / cart / buy", rr["etype"].to_list() == ["view", "cart", "buy"])
    am = f("amazon").filter(pl.col("user") == "AHANDUSER00001").sort("item")
    check("amazon csv: 5 -> rate_hi, 2 -> rate_lo", sorted(am["etype"].to_list()) == ["rate_hi", "rate_lo"])
    aj = A.read_amazon([os.path.join(FX, RAW["amazon_json"][0])])
    check("amazon json.gz parses", aj.height > 10 and set(aj["etype"].unique()) <= {"rate_hi", "rate_lo"})
    for ds in RAW:
        p = [os.path.join(FX, x) for x in RAW[ds]]
        check(f"fixture {ds} < 50 KB", all(os.path.getsize(x) < 50_000 for x in p))


def format_checks(ds, out, log, meta):
    tr = pl.read_csv(f"{out}/train.csv", infer_schema=False)
    ev = pl.read_csv(f"{out}/evaluation.csv", infer_schema=False)
    lab = pl.read_csv(f"{out}/eval_labels.csv", infer_schema=False)
    rm = pl.read_csv(f"{out}/row_meta.csv", infer_schema=False)
    ok = tr.columns == COLS + ["clicked"] and ev.columns == COLS
    check(f"{ds}: Phase 1 columns", ok, f"{meta['train_events']} train / {meta['eval_events']} eval events")
    allr = pl.concat([tr, ev.join(lab.select("rowid", "clicked"), on="rowid")])
    g = allr.group_by("event_id").agg(pl.len().alias("n"), pl.col("item_id").n_unique().alias("nu"),
                                      pl.col("clicked").cast(pl.Int32).sum().alias("c"),
                                      pl.col("user_id").n_unique().alias("uu"), pl.col("timestamp").n_unique().alias("tt"))
    check(f"{ds}: 10 distinct items, <=1 click, one user/time per event",
          (g["n"] == 10).all() and (g["nu"] == 10).all() and (g["c"] <= 1).all() and (g["uu"] == 1).all()
          and (g["tt"] == 1).all())
    ts_tr = tr["timestamp"].cast(pl.Int64)
    ts_ev = ev["timestamp"].cast(pl.Int64)
    check(f"{ds}: train in [T0, CUT), eval >= CUT, whole minutes",
          ts_tr.min() >= A.T0 and ts_tr.max() < CUT and ts_ev.min() >= CUT and (pl.concat([ts_tr, ts_ev]) % 60 == 0).all())
    eu = ev.group_by("user_id").agg(pl.col("event_id").n_unique())
    check(f"{ds}: one eval event per user", (eu["event_id"] == 1).all())
    # eval event is the user's first event at/after CUT: no train event of that user is later
    ok = True
    hist_ok, order_ok, len_ok = True, True, True
    evt = allr.group_by("event_id", maintain_order=True).first()
    for u, t, hi, ht in evt.select("user_id", "timestamp", "history_item_ids", "history_timestamps").iter_rows():
        hi, ht = json.loads(hi), json.loads(ht)
        len_ok &= len(hi) == len(ht) <= 20
        order_ok &= ht == sorted(ht)
        hist_ok &= all(x < int(t) for x in ht)
    check(f"{ds}: history <= 20, aligned, oldest first, strictly before the event", len_ok and order_ok and hist_ok)
    # the clicked item is a 'pos' row with an event etype, and positives later appear in histories
    j = allr.join(rm, on="rowid")
    clk = j.filter(pl.col("clicked") == "1")
    check(f"{ds}: clicked rows are the positive records", (clk["source"] == "pos").all() and
          clk["etype"].is_in(list(A.DATASETS[ds.split('_')[0]][1]["event_types"])).all())
    check(f"{ds}: non-clicked rows are real negatives or popularity samples",
          j.filter(pl.col("clicked") == "0")["source"].is_in(["real_neg", "pop"]).all())
    # exact: a train event's history = the user's last 20 event-type positives strictly before it (histories.jsonl)
    H = A.read_histories(f"{out}/histories.jsonl")
    evtypes = set(A.DATASETS[ds.split('_')[0]][1]["event_types"])
    exact = True
    for u, t, hi, ht in evt.filter(pl.col("timestamp").cast(pl.Int64) < CUT).select(
            "user_id", "timestamp", "history_item_ids", "history_timestamps").iter_rows():
        want = [(i, s) for i, s, r, et in H[u] if et in evtypes and r == 1 and s < int(t)][-20:]
        exact &= [i for i, _ in want] == json.loads(hi) and [s for _, s in want] == json.loads(ht)
    check(f"{ds}: train histories = last 20 positives strictly before (recomputed from histories.jsonl)", exact)
    check(f"{ds}: eval_labels rows match evaluation rows", lab.height == ev.height and
          set(lab["rowid"]) == set(ev["rowid"]))
    z = np.load(f"{out}/truth.npz")
    items = set(pl.concat([tr["item_id"], ev["item_id"]]).to_list())
    hist_items = {x for h in evt["history_item_ids"].to_list() for x in json.loads(h)}
    check(f"{ds}: truth.npz covers every user and item, unit vectors",
          items | hist_items <= set(z["item_id"].tolist()) and set(tr["user_id"]) | set(ev["user_id"]) <=
          set(z["user_id"].tolist()) and np.allclose(np.linalg.norm(z["U"], axis=1), 1)
          and np.allclose(np.linalg.norm(z["V"], axis=1), 1) and len(z["params"]) == 4)
    p = lab["p_true"].cast(pl.Float64).to_numpy().reshape(-1, 10)
    check(f"{ds}: p_true is a sub-probability per event", np.isfinite(p).all() and (p.sum(1) < 1).all())
    allev = [e for h in H.values() for e in h]
    check(f"{ds}: histories.jsonl typed and before CUT",
          len(H) > 0 and all(t < CUT and A.TYPES[et] == r for _, t, r, et in allev))
    idx = {s: k for k, s in enumerate(z["item_id"])}
    u0 = next(iter(H))
    ih = A.to_interface(H[u0], idx)
    check(f"{ds}: to_interface -> (int, ts, response)", all(isinstance(i, int) and r in (0, 1) for i, _, r in ih))


def e2e(tmp):
    """Scaled Last.fm-format fixture -> adapter -> lane A, market world, SASRec."""
    import subprocess
    raw = os.path.join(tmp, "raw")
    subprocess.run([sys.executable, os.path.join(HERE, "make_fixtures.py"), "--out", raw, "--scale", "40"],
                   check=True, capture_output=True)
    out = os.path.join(tmp, "lfm")
    t = time.time()
    log, meta = convert("lastfm", out, raw_dir=raw, max_real_neg=3)
    check("e2e: scaled lastfm converts", meta["train_events"] > 1000, f"{meta['train_events']} train events, "
          f"{meta['users']} users, {meta['items']} items, click share {meta['train_click_share']:.2f} "
          f"({time.time() - t:.1f}s)")
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "phase2", "offer"))
    import offer
    from toolkit.valid import AUC
    L = offer.load_phase1([f"{out}/train.csv", f"{out}/evaluation.csv"],
                          labels={f"{out}/evaluation.csv": f"{out}/eval_labels.csv"})
    tr, te = L.rows
    m = offer.OfferModel().fit(tr, t_end=int(te.ev_ts.min()))
    offer.set_model(m)
    hs = offer.histories_from_rows(te, np.arange(len(te.ev_ts)))
    o = np.lexsort((np.arange(len(te.event)), te.event))
    slate, y = te.item[o].reshape(-1, 10), te.clicked[o].reshape(-1, 10)
    p = offer.score(hs, slate)
    a = AUC(y.ravel(), p.ravel())()
    check("e2e: lane A fits and scores the converted data", np.isfinite(a), f"held-out AUC {a:.3f} "
          f"({len(te.ev_ts)} eval events; tiny data, no threshold)")
    sys.path.insert(0, os.path.join(REPO, "phase2", "market"))
    import sim
    w, hist = sim.World.from_synth(out)
    ch, pi, _ = w.choose(np.arange(min(50, w.n_users)), np.zeros((min(50, w.n_users), 2), np.int64) +
                         np.array([[0, 1]]), seed=0, rnd=1)
    check("e2e: World.from_synth loads it and the listener chooses", hist.height == 10 * meta["train_events"]
          and np.all(pi.sum(1) < 1), f"{w.n_users} users, {w.n_items} items")
    try:
        sys.path.insert(0, os.path.join(REPO, "phase2", "sasrec"))
        import sasrec as S
        seq = S.build_sequences(pl.read_csv(f"{out}/train.csv", infer_schema_length=50_000))
        sm = S.fit(seq, epochs=1, time_budget_s=60)
        check("e2e: SASRec builds sequences and trains 1 epoch", sm is not None, f"{seq['n_items']} items")
    except ImportError as e:
        print(f"SKIP  e2e SASRec ({e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-e2e", action="store_true")
    a = ap.parse_args()
    t = time.time()
    hand_checks()
    with tempfile.TemporaryDirectory() as tmp:
        for ds in RAW:
            log, meta = convert(ds, os.path.join(tmp, ds))
            format_checks(ds, os.path.join(tmp, ds), log, meta)
        # no-click events appear when real negatives are left for them
        log, meta = convert("kuairand", os.path.join(tmp, "kr0"), max_real_neg=0)
        check("kuairand max_real_neg=0: no-click events from real exposures", meta["train_click_share"] < 0.8,
              f"click share {meta['train_click_share']:.2f}")
        # same seed -> byte-identical output
        convert("yambda", os.path.join(tmp, "ya2"))
        same = all(open(os.path.join(tmp, "yambda", f), "rb").read() == open(os.path.join(tmp, "ya2", f), "rb").read()
                   for f in ("train.csv", "evaluation.csv", "eval_labels.csv", "histories.jsonl"))
        check("deterministic: same seed, same bytes", same)
        if not a.no_e2e:
            e2e(tmp)
    print(f"\n{len(OK)} passed, {len(FAIL)} failed ({time.time() - t:.0f}s)" + (f": {FAIL}" if FAIL else ""))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
