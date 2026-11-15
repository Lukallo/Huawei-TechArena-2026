"""Input normalisation for every venue bundle (build time AND run time): makes odd data look like the market format
(event_id, user_id, item_id, timestamp, clicked; int ids; epoch-second timestamps), or refuses in ONE line.

Handled (C6 data quirks, winston's venue_breaktests):
  - null user_id / item_id rows in history (or feedback) are dropped and counted
  - float ids that are whole numbers -> int
  - string ids -> dense ints; the item map is FIXED at build time (item_ids.json in the bundle, so the model's item
    index is stable) and extended at run time for items it has never seen; users are mapped per run and the original
    ids are written back into the submission
  - no `clicked`: a numeric `response` column, else event words (`event` / `event_type` / string `response`) via the
    accept/reject word lists and --map event:WORD=accept|reject; else a one-line refusal (r0 may count every row)
  - no `event_id`: rows sharing (user_id, timestamp) form one event
  - Datetime timestamps -> epoch seconds
Pure polars + stdlib; imports venue_policy only for the event word lists.
"""
from __future__ import annotations

import json
import os

import polars as pl

from venue_policy import ACCEPT_EVENTS, REJECT_EVENTS, MAP_USAGE


class DataError(ValueError):
    pass


EVENT_COLS = ("event", "event_type", "response")


def _is_int(s):
    return s.dtype.is_integer()


def _whole_floats(s):
    return s.dtype.is_float() and bool(((s.drop_nulls() % 1) == 0).all())


def id_kind(s):
    """'int' | 'float' (whole numbers) | 'str'."""
    if _is_int(s):
        return "int"
    if _whole_floats(s):
        return "float"
    return "str"


def clicked_source(cols, dtypes):
    """Where the positive label comes from: 'clicked' | 'response' | an event column | None."""
    if "clicked" in cols:
        return "clicked"
    if "response" in cols and (dtypes["response"] == pl.Boolean or dtypes["response"].is_numeric()):
        return "response"
    for c in EVENT_COLS:
        if c in cols:
            return c
    return None


def inspect(hist_path, req_path=None, colmap=None, depth=False):
    """Findings for profile.sh (depth=True adds events per user and span) and for deciding whether a run needs
    normalising (reads only user_id / item_id / timestamp). Never raises on data content."""
    names = list(pl.read_parquet_schema(hist_path))
    ren = {k: v for k, v in (colmap or {}).items() if k in names}
    need = {ren.get(c, c) for c in names} if depth else {"user_id", "item_id", "timestamp"}
    cols = [c for c in names if ren.get(c, c) in need] or None
    h = pl.read_parquet(hist_path, columns=cols)
    h = h.rename({k: v for k, v in ren.items() if k in h.columns})
    sch = {ren.get(k, k): v for k, v in pl.read_parquet_schema(hist_path).items()}
    f = {"columns": list(sch), "rows": h.height}
    if "timestamp" in sch and h.height:
        ts = h["timestamp"]
        tsec = ts.dt.epoch("s") if ts.dtype.is_temporal() else ts.cast(pl.Float64)
        if not ts.dtype.is_temporal() and tsec.max() is not None and tsec.max() > 1e11:
            f["ts_ms"] = True
            tsec = tsec / 1000.0
    # history depth: events per user (an event = event_id, else a (user, timestamp) pair) and the span in days
    if depth and "user_id" in sch and "timestamp" in sch and h.height:
        f["span_days"] = round(float(tsec.max() - tsec.min()) / 86400.0, 2) if tsec.max() is not None else 0.0
        ev = "event_id" if "event_id" in sch else "timestamp"
        per = h.filter(pl.col("user_id").is_not_null()).group_by("user_id").agg(pl.col(ev).n_unique().alias("n"))["n"]
        f["events_per_user_median"] = float(per.median())
        f["events_per_user_p10"] = float(per.quantile(0.10, "nearest"))
        f["users"] = per.len()
    for c in ("user_id", "item_id"):
        if c not in sch:
            f[f"missing_{c}"] = True
            continue
        f[f"null_{c}"] = int(h[c].null_count())
        f[f"{c}_kind"] = id_kind(h[c])
    src = clicked_source(list(sch), sch)
    f["clicked_source"] = src
    f["no_event_id"] = "event_id" not in sch
    f["ts_datetime"] = "timestamp" in sch and sch["timestamp"].is_temporal()
    if req_path and os.path.exists(req_path):
        with open(req_path) as fh:
            line = fh.readline()
        if line.strip():
            q = json.loads(line)
            f["req_user_kind"] = "str" if isinstance(q.get("user_id"), str) else (
                "float" if isinstance(q.get("user_id"), float) else "int")
    return f


def needs_norm(f):
    return bool(f.get("null_user_id") or f.get("null_item_id") or f.get("user_id_kind") != "int"
                or f.get("item_id_kind") != "int" or f.get("clicked_source") != "clicked" or f.get("no_event_id")
                or f.get("ts_datetime") or f.get("ts_ms") or f.get("req_user_kind") in ("str", "float"))


def warn_lines(f):
    out = []
    for c in ("user_id", "item_id"):
        if f.get(f"missing_{c}"):
            out.append(f"WARN no {c} column (columns: {f['columns']}): --map THEIRNAME={c}")
        if f.get(f"null_{c}"):
            out.append(f"WARN {f[f'null_{c}']} history rows have a null {c}: they are dropped (counted at build)")
        if f.get(f"{c}_kind") == "str":
            out.append(f"WARN {c} values are strings: mapped to dense ints inside, original ids written back")
        if f.get(f"{c}_kind") == "float":
            out.append(f"WARN {c} values are floats (whole numbers): cast to int")
    src = f.get("clicked_source")
    if src is None:
        out.append(f"WARN no clicked / response / event column (columns: {f['columns']}): every rung but r0 refuses; "
                   f"rename the label column with --map NAME=clicked (or NAME=event plus event:WORD=accept|reject)")
    elif src != "clicked":
        out.append(f"WARN no clicked column: the label comes from {src!r}")
    if f.get("no_event_id"):
        out.append("WARN no event_id column: rows with the same (user_id, timestamp) form one event")
    if f.get("ts_datetime"):
        out.append("WARN timestamp is a Datetime: converted to epoch seconds")
    if f.get("ts_ms"):
        out.append("WARN timestamps look like milliseconds (> 1e11): spans below are in days after / 1000")
    if "events_per_user_median" in f:
        dep = f"[median {f['events_per_user_median']:g} events per user, span {f.get('span_days')} days]"
        if f.get("span_days", 99) <= 3:
            out.append(f"WARN short history: ship r1 (SCENARIOS S7)  {dep}")
        elif f["events_per_user_median"] < 10:
            # not a switch: our synthetic data (median 8) favours lane A; real KuaiRand (6.5) favoured r1 by ~0.04
            out.append(f"NOTE thin history: lane A may lose to r1; compare them on round-1 responses (SCENARIOS S7)  {dep}")
    return out


def depth_line(f):
    if "events_per_user_median" not in f:
        return "history depth: n/a (no user_id / timestamp)"
    return (f"history depth: {f['users']} users, events per user median {f['events_per_user_median']:g} / p10 "
            f"{f['events_per_user_p10']:g}, span {f['span_days']} days")


class IdMap:
    """original id (as str) <-> dense int. `fixed` = the build-time part (the model's item index)."""

    def __init__(self, ids=None):
        self.ids = list(ids or [])
        self.idx = {v: k for k, v in enumerate(self.ids)}

    def add(self, vals):
        for v in vals:
            if v not in self.idx:
                self.idx[v] = len(self.ids)
                self.ids.append(v)

    def to_int(self, vals):
        self.add(vals)
        return [self.idx[v] for v in vals]


def _key(v):
    """Original id -> map key: whole floats as ints, everything as str."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)


def _ids(series, kind, m):
    """Column of ids -> Int64 (identity for ints, cast for whole floats, map for strings)."""
    if kind == "int":
        return series.cast(pl.Int64)
    if kind == "float":
        return series.cast(pl.Int64)
    keys = [_key(v) for v in series.to_list()]
    return pl.Series(series.name, m.to_int(keys), pl.Int64)


def label_from(h, src, eventmap=None):
    """Int8 clicked from the chosen source column; unknown event words -> DataError (one line)."""
    if src == "clicked":
        return h["clicked"].cast(pl.Int8)
    if src == "response" and (h["response"].dtype == pl.Boolean or h["response"].dtype.is_numeric()):
        return (h["response"].cast(pl.Float64) > 0).cast(pl.Int8)
    w = h[src].cast(pl.Utf8).str.strip_chars().str.to_lowercase()
    known = {x: 1 for x in ACCEPT_EVENTS} | {x: 0 for x in REJECT_EVENTS} | \
        {k: (1 if v == "accept" else 0) for k, v in (eventmap or {}).items()}
    unknown = sorted(set(w.drop_nulls().unique().to_list()) - set(known))
    if unknown:
        raise DataError(f"unknown values in {src!r}: {unknown[:10]}; classify them with "
                        + ",".join(f"event:{u}=accept" for u in unknown[:2]) + f" ... {MAP_USAGE}")
    return w.replace_strict(known, default=0, return_dtype=pl.Int8)


def normalize(data, out_dir, item_ids=None, colmap=None, eventmap=None, all_positive_ok=False, files=None):
    """Write a normalised copy of the inputs into out_dir. `data` = dict(history=..., requests=..., feedback=...,
    catalogue=...) of paths (missing keys / files are skipped). item_ids = the build-time item map (list of original
    ids by int index) or None. Returns (paths dict, info dict, user IdMap, item IdMap or None)."""
    os.makedirs(out_dir, exist_ok=True)
    info = {}
    h = pl.read_parquet(data["history"])
    if colmap:
        h = h.rename({k: v for k, v in colmap.items() if k in h.columns})
    for c in ("user_id", "item_id", "timestamp"):
        if c not in h.columns:
            raise DataError(f"history has no {c!r} column (columns: {h.columns}); rename it with --map NAME={c}")
    n0 = h.height
    h = h.filter(pl.col("user_id").is_not_null() & pl.col("item_id").is_not_null())
    info["dropped_null_rows"] = n0 - h.height
    if not h.height:
        raise DataError("history has no rows with both user_id and item_id")
    ts_div = 1
    if h["timestamp"].dtype.is_temporal():
        h = h.with_columns(pl.col("timestamp").dt.epoch("s").alias("timestamp"))
    elif h["timestamp"].max() is not None and float(h["timestamp"].max()) > 1e11:     # milliseconds
        ts_div = 1000
        h = h.with_columns((pl.col("timestamp").cast(pl.Float64) / 1000).cast(pl.Int64).alias("timestamp"))
        info["timestamps"] = "milliseconds -> seconds"
    src = clicked_source(h.columns, dict(h.schema))
    if src is None:
        if not all_positive_ok:
            raise DataError(f"history has no clicked / response / event column (columns: {h.columns}); "
                            f"rename the label column: --map NAME=clicked, or --map NAME=event with "
                            f"event:WORD=accept|reject")
        info["label"] = "every row counted as a positive (r0 popularity only)"
        h = h.with_columns(pl.lit(1, pl.Int8).alias("clicked"))
    else:
        info["label"] = src
        h = h.with_columns(label_from(h, src, eventmap).alias("clicked"))
    ukind, ikind = id_kind(h["user_id"]), id_kind(h["item_id"])
    info.update(user_kind=ukind, item_kind=ikind)
    umap = IdMap()
    imap = IdMap(item_ids) if (ikind == "str" or item_ids) else None
    cat_path = data.get("catalogue")
    cat = pl.read_parquet(cat_path) if cat_path and os.path.exists(cat_path) else None
    if cat is not None and colmap:
        cat = cat.rename({k: v for k, v in colmap.items() if k in cat.columns})
    if imap is not None and item_ids is None:          # build: catalogue order first, then history
        if cat is not None and "item_id" in cat.columns:
            imap.add([_key(v) for v in cat["item_id"].drop_nulls().to_list()])
        imap.add([_key(v) for v in h["item_id"].unique(maintain_order=True).to_list()])
    h = h.with_columns(_ids(h["user_id"], ukind, umap).alias("user_id"),
                       _ids(h["item_id"], "str" if imap is not None else ikind, imap).alias("item_id"))
    if "event_id" not in h.columns or h["event_id"].null_count():
        h = h.with_columns(pl.struct("user_id", "timestamp").rank("dense").cast(pl.Int64).alias("event_id"))
        info["event_id"] = "built from (user_id, timestamp)"
    h = h.select("event_id", "user_id", "item_id", pl.col("timestamp").cast(pl.Int64), "clicked")
    out = {"history": os.path.join(out_dir, "history.parquet")}
    h.write_parquet(out["history"])
    if cat is not None and "item_id" in cat.columns:
        c = cat.filter(pl.col("item_id").is_not_null())
        c = c.with_columns(_ids(c["item_id"], "str" if imap is not None else id_kind(c["item_id"]),
                                imap).alias("item_id"))
        out["catalogue"] = os.path.join(out_dir, "catalogue.parquet")
        c.write_parquet(out["catalogue"])              # every column kept (e.g. a --value-col)

    def ukey(v):
        return umap.to_int([_key(v)])[0] if ukind == "str" else int(float(v))

    def ikey(v):
        return imap.to_int([_key(v)])[0] if imap is not None else int(float(v))

    rq = data.get("requests")
    if rq and os.path.exists(rq):
        out["requests"] = os.path.join(out_dir, "requests.jsonl")
        n_bad = 0
        with open(rq) as fi, open(out["requests"], "w") as fo:
            for line in fi:
                if not line.strip():
                    continue
                q = json.loads(line)
                if q.get("user_id") is None:
                    n_bad += 1
                    continue
                if ukind != "str" and isinstance(q["user_id"], str):
                    raise DataError(f"requests use string user ids ({q['user_id']!r}) but the history uses numbers")
                q["user_id"] = ukey(q["user_id"])
                hi = q.get("history_item_ids") or []
                ht = q.get("history_timestamps") or [0] * len(hi)
                keep = [(ikey(i), t) for i, t in zip(hi, ht) if i is not None]
                q["history_item_ids"] = [k for k, _ in keep]
                q["history_timestamps"] = [int(t) // ts_div if isinstance(t, (int, float)) else 0 for _, t in keep]
                if isinstance(q.get("timestamp"), (int, float)):
                    q["timestamp"] = int(q["timestamp"]) // ts_div
                fo.write(json.dumps(q) + "\n")
        info["requests_without_user"] = n_bad
    fb = data.get("feedback")
    if fb and os.path.exists(fb):
        f = pl.read_parquet(fb)
        if colmap:
            f = f.rename({k: v for k, v in colmap.items() if k in f.columns})
        if f.height and "user_id" in f.columns and "item_id" in f.columns:
            f = f.filter(pl.col("user_id").is_not_null() & pl.col("item_id").is_not_null())
            f = f.with_columns(pl.Series("user_id", [ukey(v) for v in f["user_id"].to_list()], pl.Int64),
                               pl.Series("item_id", [ikey(v) for v in f["item_id"].to_list()], pl.Int64))
        out["feedback"] = os.path.join(out_dir, "feedback.parquet")
        f.write_parquet(out["feedback"])
    return out, info, umap, imap
