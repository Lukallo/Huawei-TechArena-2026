#!/usr/bin/env python3
"""Public interaction logs -> (a) Phase 1 slate rows and (b) INTERFACE histories, plus a fitted semi-synthetic world.

OFFLINE DESIGN USE ONLY (coord/notes/2026-11-09_marsellus-to-team_outside-data-rules.md): nothing fitted on these
datasets is copied to the venue or into a submission.

    python phase2/data/adapters.py lastfm      --raw userid-timestamp-artid-artname-traid-traname.tsv --out DIR
    python phase2/data/adapters.py movielens   --raw ml-1m/ratings.dat --out DIR
    python phase2/data/adapters.py kuairand    --raw log_standard_4_08_to_4_21_pure.csv log_standard_4_22_to_5_08_pure.csv \
                                                     log_random_4_22_to_5_08_pure.csv --out DIR
    python phase2/data/adapters.py yambda      --raw flat/50m/multi_event.parquet --out DIR
    python phase2/data/adapters.py retailrocket --raw events.csv --out DIR
    python phase2/data/adapters.py amazon      --raw ratings_Beauty.csv | reviews_Beauty_5.json.gz --out DIR
      common options: --max-users 5000 --max-items 20000 --seed 0 --train-days 7 --warm-days 14 --after-days 7
                      --cut-q 0.8 --noclick-ratio 1.0 --max-real-neg 9 --no-truth

Output folder = the make_synth.py layout, so every existing harness runs on it unchanged:
  train.csv, evaluation.csv   Phase 1 columns (rowid,event_id,user_id,item_id,timestamp,time_bucket,day_type,
                              history_item_ids,history_timestamps[,clicked]); 10 distinct items per event; at most
                              one click; history = the user's last 20 positives strictly before the event, oldest first.
                              Train events lie in [T0, CUT) = [2025-01-20, 2025-01-27); evaluation = each user's first
                              event at/after CUT (one per user), exactly as in Phase 1.
  eval_labels.csv             rowid, clicked (REAL label), p_true (probability under the FITTED world, not a truth;
                              the world is fitted on pre-cutoff positives only, so it has not seen the eval labels)
  example_submission.csv
  truth.npz                   the fitted semi-synthetic world (U, V, cu, params, user_id, item_id): rank-8 SVD of the
                              real PRE-CUTOFF positive matrix projected on the unit sphere, beta 4.7, gamma 0.3, c0 calibrated
                              to the real click share. Read by World.from_synth (market) and by the listener
                              simulations of test_offer.py / test_sasrec.py --oracle. It is a stand-in listener whose
                              tastes come from real data; its choice rule is still our Phase 1 MNL.
  histories.jsonl             (b) one line per user: {"user_id", "events": [[item_id, ts, response, etype], ...]}, every
                              kept record before CUT, typed (response 1 = positive, 0 = shown/consumed-not-chosen).
                              `to_interface()` turns it into INTERFACE `(item, ts, response)` lists with dense ints.
  row_meta.csv                rowid, source (pos | real_neg | pop), etype, and two exposure flags:
                                uniform_exposure 1 = the item was shown by UNIFORM RANDOM exposure (KuaiRand
                                                 is_rand only); the only flag that is a valid IPS / unbiased slice.
                                rec_exposure     1 = the record is known to be RECOMMENDER-driven (Yambda
                                                 is_organic == 0; KuaiRand is_rand == 0). Not random: do NOT use it
                                                 as an IPS slice. 0 = organic or not recorded (other datasets).
                              Popularity-filled rows have both flags 0.
  items.tsv                   opaque item id -> raw dataset id;  meta.json  settings + counts.

How slates are made ("shown" items). Phase 1 events are 10-item slates with at most one click. Public logs have no
slates (except KuaiRand, where every row is an exposure), so for each POSITIVE record (a Phase 1 click) we build:
  1. the positive item;
  2. up to max_real_neg (default 9) REAL negatives of the same user near in time (|dt| <= neg_window real seconds, closest first, each
     used once): skips (Last.fm, Yambda), low ratings (MovieLens, Amazon), un-clicked exposures (KuaiRand),
     dislikes (Yambda, KuaiRand is_hate);
     Negatives are searched in REAL-time order (ts_real), not the minute-floored calendar time.
  3. the rest by POPULARITY SAMPLING without replacement, p(item) proportional to (positives before CUT + 1)
     (user-independent, like the Phase 1 exposure sampler; Phase 1 fact: "exposure sampler is close to
     user-independent").
Real negatives left over become NO-CLICK events (chunks of <= 10 consecutive negatives within neg_window, filled by
popularity), capped at noclick_ratio x the user's click events. Datasets without negatives (RetailRocket views)
get no no-click events. Slate positions are shuffled.

Typed events (TYPES below): play / replay / skip (Last.fm, Yambda), like / dislike (Yambda, KuaiRand), click /
impression (KuaiRand), view / cart / buy (RetailRocket), rate_hi / rate_lo (MovieLens, Amazon). Only the dataset's
`event_types` become Phase 1 clicks; the other typed records appear in histories.jsonl only.

Time. Every dataset is moved onto the Phase 1 calendar. The real cutoff is the cut_q quantile of positive times.
  shift    (dense logs: Last.fm, KuaiRand, Yambda, RetailRocket): the cutoff is floored to a Monday 00:00 UTC and the
           whole log is shifted by a whole number of weeks onto CUT, so hour-of-day and weekday are preserved
           (Yambda's clock is anonymised: its weekday is meaningless). Train = the last train_days before CUT.
  compress (sparse logs: MovieLens, Amazon): an affine map sending the train_q quantile to T0 and the cutoff to CUT
           (order preserved; hour/weekday meaningless; real gaps compressed).
Timestamps are floored to whole minutes (Phase 1). Records before the warm-up start only keep each user's last 20
positives (they can only reach histories). The catalogue is the top max_items items ranked by positives BEFORE
the cutoff (then pre-cutoff records, then id); items outside it are dropped everywhere. Nothing at/after the cutoff
decides which items are kept.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time

import numpy as np
import polars as pl

DAY = 86400
T0 = 1737331200          # 2025-01-20 00:00 UTC (Monday), start of training, as make_synth.py
HL = 20
SLATE = 10

# typed event -> response (1 = positive / chosen, 0 = shown or consumed but not chosen)
TYPES = {"play": 1, "replay": 1, "skip": 0, "like": 1, "dislike": 0, "click": 1, "impression": 0,
         "view": 1, "cart": 1, "buy": 1, "rate_hi": 1, "rate_lo": 0}

# uniform_exposure: 1 only for UNIFORM RANDOM exposure (KuaiRand is_rand). rec_exposure: 1 = recommender-driven
# (Yambda is_organic == 0, KuaiRand is_rand == 0); 0 = organic or not recorded.
EXPO = ("uniform_exposure", "rec_exposure")
LOG_SCHEMA = {"user": pl.Utf8, "item": pl.Utf8, "ts": pl.Int64, "etype": pl.Utf8, "uniform_exposure": pl.Int8,
              "rec_exposure": pl.Int8}


def _canon(df: pl.DataFrame) -> pl.DataFrame:
    """Common log: user, item (str), ts (int real seconds), etype, response (from TYPES), uniform_exposure,
    rec_exposure (0/1). Rows come out sorted by (user, real ts), stable (ties keep the reader's order)."""
    for c in EXPO:
        if c not in df.columns:
            df = df.with_columns(pl.lit(0, pl.Int8).alias(c))
    df = df.select(pl.col("user").cast(pl.Utf8), pl.col("item").cast(pl.Utf8), pl.col("ts").cast(pl.Int64),
                   pl.col("etype").cast(pl.Utf8), *[pl.col(c).cast(pl.Int8) for c in EXPO])
    bad = set(df["etype"].unique().to_list()) - set(TYPES)
    assert not bad, f"unknown event types {bad}"
    return (df.with_columns(pl.col("etype").replace_strict(TYPES, return_dtype=pl.Int8).alias("response"))
            .drop_nulls(["user", "item", "ts"]).sort(["user", "ts"], maintain_order=True))


def _mark_replays(df: pl.DataFrame, play="play") -> pl.DataFrame:
    """A play of an item the user already played earlier (strictly earlier record) becomes 'replay'."""
    df = df.with_row_index("_o").sort(["user", "ts", "_o"])
    n_before = pl.when(pl.col("etype") == play).then(1).otherwise(0).cum_sum().over(["user", "item"])
    return (df.with_columns(n_before.alias("_k"))
            .with_columns(pl.when((pl.col("etype") == play) & (pl.col("_k") > 1)).then(pl.lit("replay"))
                          .otherwise(pl.col("etype")).alias("etype")).drop("_k", "_o"))


# ============================================================================== readers (raw files -> common log)

def read_lastfm(paths, skip_gap=60):
    """Last.fm-1K: userid \\t ISO timestamp \\t artist-mbid \\t artist \\t track-mbid \\t track (no header, newest first).
    Item = track MBID, else 'artist\\x1ftrack'. Last.fm scrobbles a track only after >= 30 s (or half) was played, so
    true skips are absent. Heuristic: a scrobble followed by the same user's next scrobble < skip_gap seconds later
    is a 'skip' (abandoned early); otherwise 'play'; a repeated play is 'replay'."""
    cols = ["user", "iso", "aid", "artist", "tid", "track"]
    dfs = [pl.read_csv(p, separator="\t", has_header=False, new_columns=cols, quote_char=None,
                       schema_overrides={c: pl.Utf8 for c in cols}, truncate_ragged_lines=True, encoding="utf8-lossy")
           for p in paths]
    df = pl.concat(dfs).unique(maintain_order=True)
    df = df.with_columns(
        pl.col("iso").str.strptime(pl.Datetime("us", "UTC"), "%Y-%m-%dT%H:%M:%SZ", strict=False)
        .dt.epoch("s").alias("ts"),
        pl.when(pl.col("tid").fill_null("") != "").then(pl.col("tid"))
        .otherwise(pl.col("artist").fill_null("") + "\x1f" + pl.col("track").fill_null("")).alias("item"))
    df = df.drop_nulls("ts").sort(["user", "ts"])
    gap = pl.col("ts").shift(-1).over("user") - pl.col("ts")
    df = df.with_columns(pl.when(gap.is_not_null() & (gap < skip_gap)).then(pl.lit("skip"))
                         .otherwise(pl.lit("play")).alias("etype"))
    return _canon(_mark_replays(df))


def read_movielens(paths, pos_min=4):
    """MovieLens-1M ratings.dat: UserID::MovieID::Rating::Timestamp. rating >= pos_min -> rate_hi (positive), else
    rate_lo (a shown-not-chosen analogue)."""
    rows = []
    for p in paths:
        with open(p, encoding="latin-1") as f:
            rows += [ln.rstrip("\n").split("::") for ln in f if ln.strip()]
    a = np.array(rows, dtype=object)
    df = pl.DataFrame({"user": a[:, 0].astype(str), "item": a[:, 1].astype(str),
                       "ts": a[:, 3].astype(np.int64), "r": a[:, 2].astype(float)})
    df = df.with_columns(pl.when(pl.col("r") >= pos_min).then(pl.lit("rate_hi")).otherwise(pl.lit("rate_lo"))
                         .alias("etype"))
    return _canon(df)


def read_kuairand(paths):
    """KuaiRand log_*.csv (every row is an EXPOSURE): user_id,video_id,date,hourmin,time_ms,is_click,is_like,...,
    is_hate,...,is_rand,tab. Mapping, in this order (explicit choices):
      is_hate = 1                  -> dislike (NEGATIVE, even if the user also clicked: a hate overrides the click)
      is_click = 1, is_like = 1    -> like (positive)
      is_click = 1                 -> click (positive)
      is_click = 0, is_like = 1    -> DROPPED (liked without a click on the feed: not shown as a click, and not a
                                      negative either; counted in the printed log)
      otherwise                    -> impression (negative)
    uniform_exposure = is_rand (the video replaced a recommended one at random: uniform exposure, the IPS slice);
    rec_exposure = 1 - is_rand (the recommender chose it)."""
    df = pl.concat([pl.read_csv(p, columns=["user_id", "video_id", "time_ms", "is_click", "is_like", "is_hate",
                                            "is_rand"], schema_overrides={"user_id": pl.Utf8, "video_id": pl.Utf8})
                    for p in paths])
    df = df.select(pl.col("user_id").alias("user"), pl.col("video_id").alias("item"),
                   (pl.col("time_ms") // 1000).alias("ts"),
                   pl.col("is_rand").cast(pl.Int8).alias("uniform_exposure"),
                   (1 - pl.col("is_rand").cast(pl.Int8)).alias("rec_exposure"),
                   pl.when(pl.col("is_hate") == 1).then(pl.lit("dislike"))
                   .when(pl.col("is_click") == 1)
                   .then(pl.when(pl.col("is_like") == 1).then(pl.lit("like")).otherwise(pl.lit("click")))
                   .when(pl.col("is_like") == 1).then(pl.lit(None, pl.Utf8))
                   .otherwise(pl.lit("impression")).alias("etype"))
    n_drop = df["etype"].null_count()
    print(f"kuairand: dropped {n_drop:,} like-without-click rows; is_hate -> dislike (negative) even when clicked")
    return _canon(df.drop_nulls("etype"))


def read_yambda(paths, listen_min_pct=50, ts_unit=5):
    """Yambda flat multi_event.parquet: uid, item_id, timestamp (5-second bins, anonymised origin), is_organic,
    event_type (listen/like/dislike/unlike/undislike), played_ratio_pct, track_length_seconds.
    listen >= listen_min_pct % -> play (replay if played before; Yambda counts > 50 % as 'listened'); shorter ->
    skip; a listen with a NULL played_ratio_pct is DROPPED (unknown, not a skip; the count is printed); like /
    dislike kept typed; unlike / undislike dropped. rec_exposure = 1 - is_organic (recommendation-driven, NOT
    uniform random: uniform_exposure stays 0 for Yambda).
    Also accepts separate listens.parquet / likes.parquet / dislikes.parquet (event type from the file name)."""
    dfs = []
    for p in paths:
        d = pl.read_parquet(p)
        if "event_type" not in d.columns:
            name = os.path.basename(p).split(".")[0]
            d = d.with_columns(pl.lit({"listens": "listen", "likes": "like", "dislikes": "dislike",
                                       "unlikes": "unlike", "undislikes": "undislike"}[name]).alias("event_type"))
        for c in ("played_ratio_pct",):
            if c not in d.columns:
                d = d.with_columns(pl.lit(None, pl.UInt16).alias(c))
        dfs.append(d.select(pl.col("uid").cast(pl.Utf8).alias("user"), pl.col("item_id").cast(pl.Utf8).alias("item"),
                            (pl.col("timestamp").cast(pl.Int64) * ts_unit).alias("ts"),
                            (1 - pl.col("is_organic").cast(pl.Int8)).alias("rec_exposure"),
                            pl.col("event_type").cast(pl.Utf8), pl.col("played_ratio_pct").cast(pl.Int32)))
    df = pl.concat(dfs).filter(pl.col("event_type").is_in(["listen", "like", "dislike"]))
    null_listen = (pl.col("event_type") == "listen") & pl.col("played_ratio_pct").is_null()
    n_drop = df.filter(null_listen).height
    print(f"yambda: dropped {n_drop:,} listens with a null played_ratio_pct")
    df = df.filter(~null_listen)
    df = df.with_columns(pl.when(pl.col("event_type") == "listen")
                         .then(pl.when(pl.col("played_ratio_pct") >= listen_min_pct).then(pl.lit("play"))
                               .otherwise(pl.lit("skip")))
                         .otherwise(pl.col("event_type")).alias("etype"))
    return _canon(_mark_replays(df))


def read_retailrocket(paths):
    """RetailRocket events.csv: timestamp (ms),visitorid,event (view/addtocart/transaction),itemid,transactionid.
    view -> view (the Phase 1 click analogue), addtocart -> cart, transaction -> buy. No negatives exist."""
    df = pl.concat([pl.read_csv(p, schema_overrides={"visitorid": pl.Utf8, "itemid": pl.Utf8}) for p in paths])
    df = df.select(pl.col("visitorid").alias("user"), pl.col("itemid").alias("item"),
                   (pl.col("timestamp") // 1000).alias("ts"),
                   pl.col("event").replace_strict({"view": "view", "addtocart": "cart", "transaction": "buy"})
                   .alias("etype"))
    return _canon(df)


def read_amazon(paths, pos_min=4):
    """Amazon (McAuley 2014) Beauty: ratings_Beauty.csv (user,item,rating,unix_ts; no header) or
    reviews_Beauty_5.json(.gz) (one JSON object per line: reviewerID, asin, overall, unixReviewTime).
    rating >= pos_min -> rate_hi, else rate_lo."""
    dfs = []
    for p in paths:
        if ".json" in p:
            op = gzip.open if p.endswith(".gz") else open
            recs = []
            with op(p, "rt", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        try:
                            o = json.loads(ln)
                        except json.JSONDecodeError:      # the 2014 'loose json' files are Python literals
                            import ast
                            o = ast.literal_eval(ln)
                        recs.append((o["reviewerID"], o["asin"], float(o["overall"]), int(o["unixReviewTime"])))
            dfs.append(pl.DataFrame(recs, schema=["user", "item", "r", "ts"], orient="row"))
        else:
            dfs.append(pl.read_csv(p, has_header=False, new_columns=["user", "item", "r", "ts"],
                                   schema_overrides={"user": pl.Utf8, "item": pl.Utf8, "r": pl.Float64,
                                                     "ts": pl.Int64}))
    df = pl.concat(dfs).with_columns(
        pl.when(pl.col("r") >= pos_min).then(pl.lit("rate_hi")).otherwise(pl.lit("rate_lo")).alias("etype"))
    return _canon(df)


# dataset -> (reader, defaults)
DATASETS = {
    "lastfm": (read_lastfm, dict(time_mode="shift", event_types=("play", "replay"), neg_window=1800)),
    "movielens": (read_movielens, dict(time_mode="compress", event_types=("rate_hi",), neg_window=3600)),
    "kuairand": (read_kuairand, dict(time_mode="shift", event_types=("click", "like"), neg_window=600)),
    "yambda": (read_yambda, dict(time_mode="shift", event_types=("play", "replay"), neg_window=1800)),
    "retailrocket": (read_retailrocket, dict(time_mode="shift", event_types=("view",), neg_window=1800)),
    "amazon": (read_amazon, dict(time_mode="compress", event_types=("rate_hi",), neg_window=86400)),
}


# ============================================================================== common log -> Phase 1 folder

def monday_floor(t):
    t = int(t)
    return t - t % DAY - ((t // DAY + 3) % 7) * DAY          # 1970-01-01 was a Thursday; Monday = 0


def map_time(log: pl.DataFrame, event_types, time_mode, cut_q, train_q, train_days):
    """Adds ts_real (original) and ts (Phase 1 calendar, whole minutes). Returns (log, info)."""
    CUT = T0 + train_days * DAY
    pos = log.filter(pl.col("etype").is_in(list(event_types)))["ts"]
    t_cut = float(pos.quantile(cut_q, "nearest"))
    if time_mode == "shift":
        c = monday_floor(t_cut)
        off = CUT - c
        log = log.with_columns(pl.col("ts").alias("ts_real"), ((pl.col("ts") + off) // 60 * 60).alias("ts"))
        info = dict(time_mode="shift", real_cutoff=c, offset_s=off)
    elif time_mode == "compress":
        t_tr = float(pos.quantile(train_q, "nearest"))
        if t_tr >= t_cut:
            t_tr = float(pos.min())
        s = (CUT - T0) / max(t_cut - t_tr, 1.0)
        log = log.with_columns(pl.col("ts").alias("ts_real"),
                               ((CUT + (pl.col("ts") - t_cut) * s).floor().cast(pl.Int64) // 60 * 60).alias("ts"))
        info = dict(time_mode="compress", real_cutoff=t_cut, real_train_start=t_tr, scale=s)
    else:
        raise ValueError(time_mode)
    return log, info


def build(log: pl.DataFrame, out: str, *, event_types, time_mode="shift", neg_window=1800, max_users=5000,
          max_items=20000, min_user_pos=1, train_days=7, warm_days=14, after_days=7, cut_q=0.8, train_q=0.5,
          noclick_ratio=1.0, max_real_neg=SLATE - 1, seed=0, truth=True, dataset=""):
    """Write the Phase 1 folder for a common log (see module docstring). Returns meta dict."""
    t_start = time.time()
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    CUT = T0 + train_days * DAY
    W0 = T0 - warm_days * DAY
    END = CUT + after_days * DAY
    event_types = tuple(event_types)
    n_raw = log.height
    log, tinfo = map_time(log, event_types, time_mode, cut_q, train_q, train_days)
    is_ev = pl.col("etype").is_in(list(event_types))

    # before the warm-up: only each user's last 20 event-type positives survive (they can only reach histories)
    log = log.with_row_index("_o")
    old = (log.filter((pl.col("ts") < W0) & is_ev).sort(["user", "ts_real", "_o"])
           .group_by("user", maintain_order=True).tail(HL))
    log = pl.concat([old, log.filter((pl.col("ts") >= W0) & (pl.col("ts") < END)).select(old.columns)])

    # items: top max_items ranked by PRE-CUTOFF positives (then pre-cutoff records, then id): nothing at/after CUT
    # decides the catalogue. users: >= min_user_pos positives in [T0, END)
    pre = pl.col("ts") < CUT
    top = (log.group_by("item").agg((is_ev & pre).sum().alias("npos"), pre.sum().alias("nrec"))
           .sort(["npos", "nrec", "item"], descending=[True, True, False]).head(max_items)["item"])
    log = log.filter(pl.col("item").is_in(top.implode()))
    act = (log.filter(is_ev & (pl.col("ts") >= T0)).group_by("user").len()
           .filter(pl.col("len") >= min_user_pos)["user"].sort())
    if len(act) > max_users:
        act = pl.Series("user", np.sort(rng.choice(act.to_numpy(), max_users, replace=False)))
    log = log.filter(pl.col("user").is_in(act.implode()))
    # sort by REAL time (stable): the real-negative window search below needs ts_real sorted per user, and the
    # calendar ts is a non-decreasing map of ts_real, so ts stays sorted too
    log = log.sort(["user", "ts_real", "_o"]).drop("_o")
    assert log.height > 0, "nothing left after filtering: check cut_q / train_days / max_items"

    # dense ids; opaque string ids are random permutations (they must not encode popularity)
    items = log["item"].unique().sort().to_numpy()
    users = log["user"].unique().sort().to_numpy()
    ii = {s: k for k, s in enumerate(items)}
    NU, NI = len(users), len(items)
    iid = np.array([f"itm_{v:012x}" for v in rng.permutation(NI) + rng.integers(1 << 40, 1 << 44)])
    uid = np.array([f"usr_{v:012x}" for v in rng.permutation(NU) + rng.integers(1 << 40, 1 << 44)])
    log = log.join(pl.DataFrame({"item": items.astype(str), "i": np.arange(NI, dtype=np.int64)}), on="item",
                   how="left", maintain_order="left")
    pop = np.bincount(log.filter(is_ev & (pl.col("ts") < CUT))["i"].to_numpy(), minlength=NI) + 1.0
    pop_p = pop / pop.sum()

    # ---------------- pass 1: per user, events with their positive + real negatives + history
    U_ = log["user"].to_numpy()
    I_ = log["i"].to_numpy()
    T_ = log["ts"].to_numpy()
    TR = log["ts_real"].to_numpy()
    E_ = log["etype"].to_numpy()
    R_ = log["response"].to_numpy()
    UX = log["uniform_exposure"].to_numpy()
    RX = log["rec_exposure"].to_numpy()
    EV = np.isin(E_, list(event_types)) & (R_ == 1)
    NEG = R_ == 0
    bounds = np.flatnonzero(np.r_[True, U_[1:] != U_[:-1], True])
    evs = []          # dict per event
    hist_lines = []
    for b in range(len(bounds) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        u = int(np.searchsorted(users, U_[lo]))
        idx = np.arange(lo, hi)
        pos_idx = idx[EV[idx]]
        hts = T_[pos_idx]                 # history timeline (sorted by ts)
        hit = I_[pos_idx]
        neg_idx = idx[NEG[idx] & (T_[idx] >= T0) & (T_[idx] < END)]
        neg_idx = neg_idx[np.argsort(TR[neg_idx], kind="stable")]     # searchsorted below needs real-time order
        neg_tr = TR[neg_idx]
        used = np.zeros(len(neg_idx), bool)
        user_evs = []

        def hist_before(ts):
            k = int(np.searchsorted(hts, ts, "left"))   # strictly before the event
            a = max(0, k - HL)
            return hit[a:k].tolist(), hts[a:k].tolist()

        for r in pos_idx[(T_[pos_idx] >= T0) & (T_[pos_idx] < END)]:
            negs, rands = [], []
            if len(neg_idx):
                a = np.searchsorted(neg_tr, TR[r] - neg_window, "left")
                z = np.searchsorted(neg_tr, TR[r] + neg_window, "right")
                cand = np.arange(a, z)
                cand = cand[~used[cand]] if max_real_neg > 0 else cand[:0]
                cand = cand[np.argsort(np.abs(neg_tr[cand] - TR[r]), kind="stable")]
                for c in cand:
                    it = I_[neg_idx[c]]
                    if it != I_[r] and it not in negs:
                        negs.append(int(it)); rands.append((int(UX[neg_idx[c]]), int(RX[neg_idx[c]]))); used[c] = True
                        if len(negs) >= max_real_neg:
                            break
            hi_, ht_ = hist_before(T_[r])
            user_evs.append(dict(u=u, ts=int(T_[r]), pos=int(I_[r]), etype=E_[r], prand=(int(UX[r]), int(RX[r])),
                                 negs=negs,
                                 nrand=rands, hi=hi_, ht=ht_))
        # leftover real negatives -> no-click events (chunks of consecutive negatives within neg_window)
        n_pos = len(user_evs)
        cap = int(np.floor(noclick_ratio * max(n_pos, 1)))
        left = np.flatnonzero(~used)
        chunks, cur = [], []
        for c in left:
            if cur and (neg_tr[c] - neg_tr[cur[0]] > neg_window or len(cur) == SLATE):
                chunks.append(cur); cur = []
            cur.append(c)
        if cur:
            chunks.append(cur)
        if len(chunks) > cap:
            keep = np.sort(rng.choice(len(chunks), cap, replace=False)) if cap > 0 else []
            chunks = [chunks[k] for k in keep]
        for ch in chunks:
            negs, rands = [], []
            for c in ch:
                it = int(I_[neg_idx[c]])
                if it not in negs:
                    negs.append(it); rands.append((int(UX[neg_idx[c]]), int(RX[neg_idx[c]])))
            ts = int(T_[neg_idx[ch[0]]])
            hi_, ht_ = hist_before(ts)
            user_evs.append(dict(u=u, ts=ts, pos=-1, etype="", prand=(0, 0), negs=negs, nrand=rands, hi=hi_, ht=ht_))
        user_evs.sort(key=lambda e: e["ts"])
        tr_e = [e for e in user_evs if e["ts"] < CUT]
        post = [e for e in user_evs if e["ts"] >= CUT]
        for e in tr_e:
            e["split"] = "train"
        if post:
            post[0]["split"] = "eval"
            tr_e.append(post[0])
        evs += tr_e
        # (b) typed history before CUT
        pre = idx[T_[idx] < CUT]
        hist_lines.append(json.dumps({"user_id": uid[u], "events": [[iid[I_[k]], int(T_[k]), int(R_[k]), E_[k]]
                                                                      for k in pre]}))

    # ---------------- pass 2: fill slates by popularity sampling, shuffle positions
    n = len(evs)
    assert n > 0, "no events built"
    draws = rng.choice(NI, size=(n, 3 * SLATE), p=pop_p)
    C = np.full((n, SLATE), -1, np.int64)
    src = np.empty((n, SLATE), object)
    et = np.empty((n, SLATE), object)
    rnd = np.zeros((n, SLATE, 2), np.int8)          # (uniform_exposure, rec_exposure)
    click = np.full(n, -1, np.int64)
    for e, ev in enumerate(evs):
        its, ss, ts_, rr = [], [], [], []
        if ev["pos"] >= 0:
            its.append(ev["pos"]); ss.append("pos"); ts_.append(ev["etype"]); rr.append(ev["prand"])
        for it, r in zip(ev["negs"], ev["nrand"]):
            if it not in its and len(its) < SLATE:
                its.append(it); ss.append("real_neg"); ts_.append("neg"); rr.append(r)
        k = 0
        while len(its) < SLATE:
            it = int(draws[e, k]) if k < draws.shape[1] else int(rng.choice(NI, p=pop_p))
            k += 1
            if it not in its:
                its.append(it); ss.append("pop"); ts_.append(""); rr.append((0, 0))
            if k > 50 * SLATE and NI < SLATE:
                raise ValueError("fewer than 10 items in the catalogue")
        perm = rng.permutation(SLATE)
        C[e] = np.array(its)[perm]
        src[e] = np.array(ss, object)[perm]
        et[e] = np.array(ts_, object)[perm]
        rnd[e] = np.array(rr)[perm]
        if ev["pos"] >= 0:
            click[e] = int(np.flatnonzero(perm == 0)[0])

    e_ts = np.array([ev["ts"] for ev in evs], np.int64)
    e_u = np.array([ev["u"] for ev in evs], np.int64)
    is_eval = np.array([ev["split"] == "eval" for ev in evs])
    evid = np.array([f"evt_{v:012x}" for v in rng.permutation(n) + rng.integers(1 << 40, 1 << 44)])
    rowid = np.array([f"row_{v:012x}" for v in rng.permutation(n * SLATE) + rng.integers(1 << 40, 1 << 44)])
    rowid = rowid.reshape(n, SLATE)
    tb = (e_ts % DAY) // (6 * 3600)
    dt = ((((e_ts // DAY) + 3) % 7) >= 5).astype(int)
    hi_s = np.array([json.dumps([str(iid[x]) for x in ev["hi"]]) for ev in evs], object)
    ht_s = np.array([json.dumps([int(t) for t in ev["ht"]]) for ev in evs], object)
    y = (click[:, None] == np.arange(SLATE)).astype(np.int8)

    def frame(sel, label):
        r = np.repeat(sel, SLATE)
        d = {"rowid": rowid[sel].ravel(), "event_id": evid[r], "user_id": uid[e_u[r]], "item_id": iid[C[sel].ravel()],
             "timestamp": e_ts[r], "time_bucket": tb[r], "day_type": dt[r], "history_item_ids": hi_s[r],
             "history_timestamps": ht_s[r]}
        if label:
            d["clicked"] = y[sel].ravel()
        return pl.DataFrame(d)

    tr_sel = np.flatnonzero(~is_eval)
    ev_sel = np.flatnonzero(is_eval)
    tr_sel = tr_sel[np.argsort(e_ts[tr_sel], kind="stable")]
    ev_sel = ev_sel[np.argsort(e_ts[ev_sel], kind="stable")]
    frame(tr_sel, True).write_csv(os.path.join(out, "train.csv"))
    frame(ev_sel, False).write_csv(os.path.join(out, "evaluation.csv"))
    pl.DataFrame({"rowid": rowid[ev_sel].ravel(), "predicted_probability": 0.1}).write_csv(
        os.path.join(out, "example_submission.csv"))
    allr = np.r_[tr_sel, ev_sel]
    pl.DataFrame({"rowid": rowid[allr].ravel(), "source": src[allr].ravel().astype(str),
                  "etype": et[allr].ravel().astype(str), "uniform_exposure": rnd[allr][..., 0].ravel(),
                  "rec_exposure": rnd[allr][..., 1].ravel()}).write_csv(
        os.path.join(out, "row_meta.csv"))
    with open(os.path.join(out, "histories.jsonl"), "w") as f:
        f.write("\n".join(hist_lines) + "\n")
    pl.DataFrame({"item_id": iid, "raw_item": items.astype(str)}).write_csv(os.path.join(out, "items.tsv"),
                                                                            separator="\t")

    # ---------------- semi-synthetic world + p_true for eval rows
    p_ev = np.full((len(ev_sel), SLATE), np.nan)
    tinfo2 = {}
    if truth:
        U, V, cu, prm, tinfo2 = fit_world(log, event_types, NU, NI, users, evs, C, click, tr_sel, rng, cut=CUT)
        np.savez(os.path.join(out, "truth.npz"), U=U, V=V, cu=cu, user_id=uid, item_id=iid, params=prm)
        p_ev = mnl_probs(U, V, cu, prm, e_u[ev_sel], C[ev_sel], [evs[e]["hi"] for e in ev_sel])
    pl.DataFrame({"rowid": rowid[ev_sel].ravel(), "clicked": y[ev_sel].ravel(),
                  "p_true": np.round(p_ev.ravel(), 6)}).write_csv(os.path.join(out, "eval_labels.csv"))

    s_tr = src[tr_sel]
    meta = dict(dataset=dataset, raw_records=n_raw, kept_records=log.height, users=NU, items=NI,
                train_events=int(len(tr_sel)), eval_events=int(len(ev_sel)),
                train_click_share=float((click[tr_sel] >= 0).mean()) if len(tr_sel) else None,
                eval_click_share=float((click[ev_sel] >= 0).mean()) if len(ev_sel) else None,
                share_real_neg=float((s_tr == "real_neg").mean()) if len(tr_sel) else None,
                share_uniform_exposure_rows=float(rnd[tr_sel][..., 0].mean()) if len(tr_sel) else None,
                share_rec_exposure_rows=float(rnd[tr_sel][..., 1].mean()) if len(tr_sel) else None,
                eval_empty_hist=float(np.mean([len(evs[e]["hi"]) == 0 for e in ev_sel])) if len(ev_sel) else None,
                event_types=list(event_types), neg_window=neg_window, max_users=max_users, max_items=max_items,
                train_days=train_days, warm_days=warm_days, after_days=after_days, cut_q=cut_q, train_q=train_q,
                noclick_ratio=noclick_ratio, max_real_neg=max_real_neg, seed=seed,
                seconds=round(time.time() - t_start, 1), **tinfo, **tinfo2)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1, default=float)
    return meta


# ============================================================================== fitted world (semi-synthetic truth)

def mnl_probs(U, V, cu, prm, users, C, hists, rep=None):
    """Fitted-world MNL probability of each slate item (no-choice option = cu). rep: precomputed re-click flags."""
    beta, gamma = prm[0], prm[1]
    z = beta * np.einsum("nd,nkd->nk", U[users], V[C])
    if rep is None:
        rep = recent_flags(C, hists)
    z = z + gamma * rep
    m = np.maximum(z.max(1), cu[users])
    ez = np.exp(z - m[:, None])
    return ez / (ez.sum(1) + np.exp(cu[users] - m))[:, None]


def recent_flags(C, hists):
    """(n, k) bool: slate item is among the last 20 history clicks."""
    return np.array([[c in s for c in row] for row, s in zip(C.tolist(), (set(h[-HL:]) for h in hists))],
                    bool).reshape(C.shape)


def fit_world(log, event_types, NU, NI, users, evs, C, click, tr_sel, rng, cut, d=8, beta=4.7, gamma=0.3,
              sigma=0.6):
    """Rank-d SVD of the (degree-normalised) binary user x item positive matrix -> unit vectors; c0 by bisection so
    the fitted MNL reproduces the real train click share.
    Fitted ONLY on positives strictly before the train/eval cutoff `cut` (calendar ts < cut): the world, and the
    p_true it gives eval rows, never see an eval label. Users / items with no pre-cutoff positive get random unit
    vectors."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import svds
    pos = log.filter(pl.col("etype").is_in(list(event_types)) & (pl.col("ts") < cut)).select(
        pl.col("user"), pl.col("i")).unique()
    ur = np.searchsorted(users, pos["user"].to_numpy())
    ic = pos["i"].to_numpy()
    M = csr_matrix((np.ones(len(ur)), (ur, ic)), shape=(NU, NI))
    du = np.asarray(M.sum(1)).ravel()
    di = np.asarray(M.sum(0)).ravel()
    Mn = csr_matrix(M.multiply(1 / np.sqrt(np.maximum(du, 1))[:, None]).multiply(1 / np.sqrt(np.maximum(di, 1))[None, :]))
    k = min(d, min(NU, NI) - 1)
    a, s, bt = svds(Mn, k=k, random_state=0)
    U = np.zeros((NU, d)); V = np.zeros((NI, d))
    U[:, :k] = a * np.sqrt(s); V[:, :k] = bt.T * np.sqrt(s)

    def unit(X, empty):
        nrm = np.linalg.norm(X, axis=1)
        bad = (nrm < 1e-12) | empty
        R = rng.standard_normal(X.shape)
        X = np.where(bad[:, None], R, X)
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    U, V = unit(U, du == 0), unit(V, di == 0)
    eps = rng.standard_normal(NU)
    target = float((click[tr_sel] >= 0).mean()) if len(tr_sel) else 1.0
    if target > 0.95:            # (almost) no real no-click events: keep the Phase 1 no-choice level instead
        prm = np.array([beta, gamma, 2.8, sigma])
        return U, V, 2.8 + sigma * eps, prm, dict(world_c0=2.8, world_target_click_share=target,
                                                  world_c0_note="uncalibrated: Phase 1 default (no no-click events)")
    tu = np.array([evs[e]["u"] for e in tr_sel], np.int64)
    hists = [evs[e]["hi"] for e in tr_sel]
    lo, hi = -10.0, 25.0
    prm = np.array([beta, gamma, 0.0, sigma])
    Ct = C[tr_sel]
    z = beta * np.einsum("nd,nkd->nk", U[tu], V[Ct]) + gamma * recent_flags(Ct, hists)
    zm = z.max(1)
    for _ in range(40):
        c0 = (lo + hi) / 2
        c = c0 + sigma * eps[tu]
        m = np.maximum(zm, c)
        ez = np.exp(z - m[:, None]).sum(1)
        p = (ez / (ez + np.exp(c - m))).mean()
        lo, hi = (c0, hi) if p > target else (lo, c0)
    prm[2] = (lo + hi) / 2
    return U, V, prm[2] + sigma * eps, prm, dict(world_c0=float(prm[2]), world_target_click_share=target)


# ============================================================================== (b) INTERFACE histories

def read_histories(path):
    """histories.jsonl -> {user_id: [(item_id, ts, response, etype), ...]} (string ids, oldest first)."""
    out = {}
    with open(path) as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                out[o["user_id"]] = [tuple(x) for x in o["events"]]
    return out


def to_interface(hist, item_index, typed=False, before=None):
    """One user's typed records -> INTERFACE History [(item:int, ts, response)] (+ etype if typed). item_index maps
    the opaque item id to the dense int used by the model (e.g. {s: k for k, s in enumerate(L.item_ids)});
    unknown items are skipped. before=T keeps ts < T."""
    out = []
    for it, ts, r, et in hist:
        if (before is None or ts < before) and it in item_index:
            out.append((item_index[it], int(ts), int(r), et) if typed else (item_index[it], int(ts), int(r)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-users", type=int, default=5000)
    ap.add_argument("--max-items", type=int, default=20000)
    ap.add_argument("--min-user-pos", type=int, default=1)
    ap.add_argument("--train-days", type=int, default=7)
    ap.add_argument("--warm-days", type=int, default=14)
    ap.add_argument("--after-days", type=int, default=7)
    ap.add_argument("--cut-q", type=float, default=0.8)
    ap.add_argument("--train-q", type=float, default=0.5, help="compress mode: quantile mapped to T0")
    ap.add_argument("--noclick-ratio", type=float, default=1.0)
    ap.add_argument("--max-real-neg", type=int, default=SLATE - 1,
                    help="real negatives per click slate; lower it to leave more real negatives for no-click events")
    ap.add_argument("--neg-window", type=int, default=None, help="real seconds; default per dataset")
    ap.add_argument("--time-mode", choices=["shift", "compress"], default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-truth", action="store_true")
    a = ap.parse_args()
    reader, dflt = DATASETS[a.dataset]
    t = time.time()
    log = reader(a.raw)
    print(f"read {log.height:,} records ({time.time() - t:.0f}s); types "
          f"{dict(log.group_by('etype').len().sort('etype').iter_rows())}")
    meta = build(log, a.out, event_types=dflt["event_types"], time_mode=a.time_mode or dflt["time_mode"],
                 neg_window=a.neg_window or dflt["neg_window"], max_users=a.max_users, max_items=a.max_items,
                 min_user_pos=a.min_user_pos, train_days=a.train_days, warm_days=a.warm_days,
                 after_days=a.after_days, cut_q=a.cut_q, train_q=a.train_q, noclick_ratio=a.noclick_ratio,
                 max_real_neg=a.max_real_neg,
                 seed=a.seed, truth=not a.no_truth, dataset=a.dataset)
    print(json.dumps(meta, default=float))


if __name__ == "__main__":
    main()
