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
    check("yambda: rec_exposure = 1 - is_organic, uniform_exposure 0; ts in seconds (x5)",
          ya["rec_exposure"].to_list() == [1, 0, 0, 0] and ya["uniform_exposure"].to_list() == [0, 0, 0, 0]
          and ya["ts"][1] - ya["ts"][0] == 250)
    kr = f("kuairand").filter(pl.col("user") == "900").sort("ts")
    check("kuairand: click+like -> like, hate -> dislike, random impression",
          kr["etype"].to_list() == ["like", "dislike", "impression"] and kr["uniform_exposure"].to_list() == [0, 0, 1]
          and kr["rec_exposure"].to_list() == [1, 1, 0] and kr["response"].to_list() == [1, 0, 0],
          str(kr.select("etype", "uniform_exposure").rows()))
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


# ------------------------------------------------------------------ regression tests (independent review of PR #40)

def _log(rows):
    """Common log straight from (user, item, ts, etype[, uniform, rec]) rows, in the GIVEN order (no _canon sort)."""
    rows = [tuple(r) + (0, 0)[:6 - len(r)] for r in rows]
    df = pl.DataFrame(rows, schema=["user", "item", "ts", "etype", "uniform_exposure", "rec_exposure"], orient="row")
    return df.with_columns(pl.col("user").cast(pl.Utf8), pl.col("item").cast(pl.Utf8), pl.col("ts").cast(pl.Int64),
                           pl.col("uniform_exposure").cast(pl.Int8), pl.col("rec_exposure").cast(pl.Int8),
                           pl.col("etype").replace_strict(A.TYPES, return_dtype=pl.Int8).alias("response"))


def _quiet(fn, *a, **k):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a, **k)
    return r, buf.getvalue()


def regression_checks(tmp):
    rng = np.random.default_rng(1)
    # 1. fit_world sees only positives before the cutoff: adding post-cutoff positives changes nothing
    NU_, NI_ = 12, 15
    users = np.array([f"u{k:02d}" for k in range(NU_)])
    m = rng.random((NU_, NI_))
    pre = [(users[u], i, A.T0 + 600 * (u * NI_ + i), "play") for u in range(NU_) for i in range(NI_) if m[u, i] < .4]
    post = [(users[u], i, CUT + 600 * (u * NI_ + i), "play") for u in range(NU_) for i in range(NI_) if m[u, i] > .7]

    def fw(rows):
        lg = _log(rows).with_columns(pl.col("item").cast(pl.Int64).alias("i"))
        U, V = A.fit_world(lg, ("play",), NU_, NI_, users, [], np.zeros((0, 10), np.int64), np.zeros(0, np.int64),
                           np.zeros(0, np.int64), np.random.default_rng(0), cut=CUT)[:2]
        return U @ V.T                         # invariant to SVD sign / rotation within the fitted subspace
    a, b = fw(pre), fw(pre + post)
    check("regress 1: fit_world ignores positives at/after the cutoff (no eval-label leak)", np.allclose(a, b, atol=1e-6),
          f"max |diff| {np.abs(a - b).max():.2e}")
    # ... and end to end: p_true is unchanged when the eval positives are moved to other items
    bg = [(f"b{u}", 100 + (u * 7 + k) % 30, A.T0 + 1000 * (u * 40 + k) % (7 * A.DAY), "play")
          for u in range(30) for k in range(30)]
    ev1 = [(f"b{u}", 100 + u % 5, CUT + 600 * u, "play") for u in range(30)]
    ev2 = [(f"b{u}", 100 + (u + 3) % 5, CUT + 600 * u, "play") for u in range(30)]
    pt = []
    for k, ev in enumerate((ev1, ev2)):
        A.build(_log(bg + ev), os.path.join(tmp, f"leak{k}"), event_types=("play",), dataset="leak", max_users=10**6,
                cut_q=0.99)          # real cutoff = the Monday CUT itself (offset 0)
        z = np.load(os.path.join(tmp, f"leak{k}", "truth.npz"))
        pt.append(z["U"] @ z["V"].T)
    check("regress 1: truth.npz world identical when only the eval labels change", np.allclose(pt[0], pt[1]))

    # 2. real-negative window search uses REAL time even when the log is not in real-time order
    #    (compress mode squeezes the 200 s gap into one minute; file order = by movie id, as in ratings.dat:
    #    item 2 at +3700 s (outside the 3600 s window) comes before item 3 at +3500 s (inside))
    base = 956700000
    rr = np.random.default_rng(0)
    rows = [(u, 100 + int(rr.integers(0, 300)), base + int(rr.integers(0, 3000 * A.DAY)), "rate_hi")
            for u in range(2, 80) for _ in range(15)]
    X = base + 1950 * A.DAY
    rows += [(80, 2, base + 10, "rate_hi"), (80, 3, base + 20, "rate_hi")]           # items 2, 3 in the catalogue
    rows += [(1, 1, X, "rate_hi"), (1, 2, X + 3700, "rate_lo"), (1, 3, X + 3500, "rate_lo")]
    log = _log(rows)
    m1 = A.map_time(log, ("rate_hi",), "compress", 0.8, 0.5, 7)[0].filter(pl.col("user") == "1").sort("ts_real")
    check("regress 2 precondition: both negatives fall in the same calendar minute (only real time orders them)",
          m1["ts"][1] == m1["ts"][2], str(m1["ts"].to_list()))
    found = []
    for k, lg in enumerate((log, A._canon(log.drop("response")))):
        out = os.path.join(tmp, f"ml_order{k}")
        A.build(lg, out, event_types=("rate_hi",), time_mode="compress", neg_window=3600, truth=False,
                max_users=10**6, dataset="ml")
        it = pl.read_csv(f"{out}/items.tsv", separator="\t", infer_schema=False)
        rm = pl.read_csv(f"{out}/row_meta.csv", infer_schema=False)
        allr = pl.concat([pl.read_csv(f"{out}/{f}", infer_schema=False).select("rowid", "event_id", "user_id",
                                                                              "item_id")
                          for f in ("train.csv", "evaluation.csv")]).join(rm, on="rowid").join(it, on="item_id")
        e = allr.filter((pl.col("raw_item") == "1") & (pl.col("source") == "pos"))
        e = allr.filter(pl.col("event_id").is_in(e["event_id"].implode()) & (pl.col("source") == "real_neg"))
        found.append(sorted(e["raw_item"].to_list()))
    check("regress 2: real negative in window found, out-of-window one not (unsorted log and reader order)",
          found == [["3"], ["3"]], str(found))
    check("regress 2: every reader returns logs sorted by real time per user",
          all(A.DATASETS[ds.split("_")[0]][0]([os.path.join(FX, x) for x in RAW[ds]]).select(
              (pl.col("ts").diff().over("user").fill_null(0) >= 0).all()).item() for ds in RAW))

    # 3. Yambda: a listen with a null played_ratio_pct is dropped (not a skip), and the drop is logged
    # written with polars (no pyarrow needed: muthur's venv312 has none)
    pl.DataFrame({"uid": [1, 1, 1], "item_id": [5, 5, 6], "timestamp": [100, 200, 300], "is_organic": [1, 0, 0],
                  "event_type": ["listen", "listen", "listen"], "played_ratio_pct": [None, 80, 10],
                  "track_length_seconds": [200, 200, 200]},
                 schema={"uid": pl.UInt32, "item_id": pl.UInt32, "timestamp": pl.UInt32, "is_organic": pl.UInt8,
                         "event_type": pl.Utf8, "played_ratio_pct": pl.UInt16, "track_length_seconds": pl.UInt32}
                 ).write_parquet(os.path.join(tmp, "y.parquet"))
    ya, msg = _quiet(A.read_yambda, [os.path.join(tmp, "y.parquet")])
    check("regress 3: yambda null played_ratio_pct dropped, not a skip; drop count logged",
          ya.sort("ts")["etype"].to_list() == ["play", "skip"] and "dropped 1 listens" in msg, msg.strip())

    # 4. KuaiRand: click + hate -> dislike (negative); like without click -> dropped
    hdr = ("user_id,video_id,date,hourmin,time_ms,is_click,is_like,is_follow,is_comment,is_forward,is_hate,"
           "long_view,play_time_ms,duration_ms,profile_stay_time,comment_stay_time,is_profile_enter,is_rand,tab")
    krows = ["0,10,20220422,1000,1650592800000,1,0,0,0,0,1,0,5000,10000,0,0,0,0,1",    # click + hate
             "0,11,20220422,1000,1650592801000,0,1,0,0,0,0,0,0,10000,0,0,0,0,1",       # like without click
             "0,12,20220422,1000,1650592802000,0,0,0,0,0,0,1,9000,10000,0,0,0,0,1",    # long view, no click
             "0,13,20220422,1000,1650592803000,1,0,0,0,0,0,0,9000,10000,0,0,0,1,1",    # random click
             "0,14,20220422,1000,1650592804000,1,1,0,0,0,1,0,9000,10000,0,0,0,0,1"]    # click + like + hate
    with open(os.path.join(tmp, "kr.csv"), "w") as f:
        f.write(hdr + "\n" + "\n".join(krows) + "\n")
    kr, msg = _quiet(A.read_kuairand, [os.path.join(tmp, "kr.csv")])
    kr = kr.sort("ts")
    check("regress 4: kuairand hate -> dislike even if clicked; like-without-click dropped",
          kr.select("item", "etype", "response").rows() == [("10", "dislike", 0), ("12", "impression", 0),
                                                           ("13", "click", 1), ("14", "dislike", 0)]
          and "dropped 1 like-without-click" in msg, str(kr.select("item", "etype").rows()))

    # 5. 'uniform_exposure' is only ever 1 for uniform random exposure (KuaiRand is_rand); Yambda's is_organic == 0
    #    goes to rec_exposure
    check("regress 5: uniform_exposure = is_rand, rec_exposure = 1 - is_rand (kuairand)",
          kr["uniform_exposure"].to_list() == [0, 0, 1, 0] and kr["rec_exposure"].to_list() == [1, 1, 0, 1])
    check("regress 5: yambda non-organic is rec_exposure, never uniform_exposure",
          ya.sort("ts")["rec_exposure"].to_list() == [1, 1] and ya["uniform_exposure"].sum() == 0)
    out = os.path.join(tmp, "yambda")
    rm = pl.read_csv(f"{out}/row_meta.csv")
    check("regress 5: row_meta has uniform_exposure + rec_exposure, no 'rand'; yambda uniform all 0",
          "rand" not in rm.columns and rm["uniform_exposure"].sum() == 0 and rm["rec_exposure"].sum() > 0)
    rm = pl.read_csv(os.path.join(tmp, "kuairand", "row_meta.csv"))
    check("regress 5: kuairand row_meta uniform_exposure rows exist and are never rec_exposure",
          rm["uniform_exposure"].sum() > 0 and rm.filter(pl.col("uniform_exposure") == 1)["rec_exposure"].sum() == 0)

    # 6. catalogue cut uses pre-cutoff positives only: an item hot only after the cutoff does not displace one
    #    that was popular before it
    rows = [(f"u{u}", f"pre{k}", A.T0 + 3600 * (u + 10 * k), "play") for u in range(6) for k in range(10)]
    rows += [(f"u{u}", f"pre{u}", CUT + 7200 + 60 * u, "play") for u in range(6)]       # every user has an eval event
    rows += [(f"u{u}", "hotlater", CUT + 3600 * (u + k), "play") for u in range(6) for k in range(20)]
    out = os.path.join(tmp, "cat")
    A.build(_log(rows), out, event_types=("play",), max_items=10, truth=False, dataset="cat")
    cat = set(pl.read_csv(f"{out}/items.tsv", separator="\t")["raw_item"].to_list())
    check("regress 6: top-items cut ignores post-cutoff positives", cat == {f"pre{k}" for k in range(10)}, str(cat))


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
        regression_checks(tmp)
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
