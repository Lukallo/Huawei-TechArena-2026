"""venue-v2 submission entry point: predict(data_dir, batch_size=256) -> generator of [(rowid, itemID), ...].

Lane A native model (venue_offer.load_native, files next to this file) + a policy (laneA | mask | maskx), restricted to
items in the round's catalogue AND valid at each row's timestamp ([valid_from, valid_to)). Every yielded pair goes
through Guard (never a rowid twice; item always in the catalogue and, whenever any item is valid at that time,
valid at that time). A deadline (BUDGET_S after this module was imported, minus MARGIN_S) switches the remaining
rows to a precomputed valid fallback (most popular item valid at that time), so every row of x_pred gets one item.

EDIT ON THE DAY: COLS (column names; first match wins, case-insensitive) and FILES (file names / globs). Settings
can also be overridden by config.json next to this file (written by build_zip.sh) or SOLUTION_* env variables.
"""
import time

_T_IMPORT = time.time()

import glob  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

# ---------------------------------------------------------------------------------------------- EDIT ON THE DAY
COLS = {
    "catalog": {
        "item": ["itemID", "item_id", "itemId", "item", "id"],
        "valid_from": ["valid_from", "validFrom", "available_from", "start", "from"],
        "valid_to": ["valid_to", "validTo", "available_to", "end", "to", "valid_until"],
    },
    "x_pred": {
        "rowid": ["rowid", "row_id", "rowID", "id", "request_id"],   # none found -> the 0-based row number
        "user": ["userID", "user_id", "userId", "user", "uid"],
        "ts": ["timestamp", "ts", "time", "event_time", "datetime", "date"],
    },
    "feedback": {
        "event": ["event_id", "eventID", "eventId", "request_id", "rowid", "impression_id"],
        "user": ["userID", "user_id", "userId", "user", "uid"],
        "item": ["itemID", "item_id", "itemId", "item", "offered_item", "offer"],
        "ts": ["timestamp", "ts", "time", "event_time", "datetime", "date"],
        "clicked": ["clicked", "click", "chosen", "response", "label", "is_click", "event", "event_type"],
        "team": ["team", "team_id", "teamID", "agent", "team_name", "submitter"],
    },
}
FILES = {
    "catalog": ["catalog.csv", "catalogue.csv", "catalog.parquet", "catalogue.parquet"],
    "x_pred": ["x_pred.csv", "x_pred.parquet"],
    # the flat long table first; JSONL events only if no flat table has user + item columns
    "feedback": ["*feedback*.csv", "*feedback*.parquet", "*feedback*.tsv", "**/*feedback*.csv",
                 "**/*feedback*.parquet", "*.csv", "*.parquet"],
    "feedback_jsonl": ["*.jsonl", "**/*.jsonl"],
}
SETTINGS = {
    "policy": "laneA",       # "laneA" (DEFAULT, plain lane A best; "greedy" = the same) | "mask" (best after masking
                             # items this user rejected/skipped from us) | "maskx" (mask only items NO rival ever offered
                             # this user: needs release=all feedback with every team's rows; ROUNDS.md section C3)
    "budget_s": 200.0,       # deadline, seconds after import (the venue limit is 240 s wall, loading included)
    "margin_s": 20.0,        # stop starting model work this long before the deadline
    "team_label": None,      # our label in the feedback team column (runtime mask); build_zip.sh sets it
    "k_model": 50,           # lane A candidates per row (50 = the market sweep)
    "k_pop": 10,             # + this many popular items valid at the row's time
    "top_m": 256,            # popular items checked per row for the fallback (then a full scan)
    "model_chunk": 2048,     # rows per model call
    "recent_days": 7.0,      # popularity window for the fallback
    "hist_len": 50,          # clicks per user history fed to the model
    "id_output": "auto",     # "auto": ids that are all plain integers are yielded as int, else str | "str" | "int"
}
ACCEPT = {"1", "1.0", "true", "yes", "y", "click", "clicked", "chosen", "choose", "accept", "accepted", "play",
          "replay", "pick", "picked", "like", "liked"}
# ------------------------------------------------------------------------------------------------------------------


def log(msg):
    print(f"[solution {time.time() - _T_IMPORT:6.1f}s] {msg}", file=sys.stderr, flush=True)


def _settings():
    s = dict(SETTINGS)
    cp = os.path.join(HERE, "config.json")
    if os.path.exists(cp):
        try:
            s.update(json.load(open(cp)).get("settings", {}))
        except Exception as e:  # noqa: BLE001
            log(f"config.json unreadable ({e}); defaults")
    for k, v in list(s.items()):
        ev = os.environ.get("SOLUTION_" + k.upper())
        if ev is not None:
            s[k] = type(v)(ev) if isinstance(v, (int, float)) and not isinstance(v, bool) else ev
    return s


# ------------------------------------------------------------------------------------------------- reading
def _pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n in cols:
            return n
        if n.lower() in low:
            return low[n.lower()]
    return None


def _find(data_dir, patterns, exclude=()):
    out = []
    for p in patterns:
        for f in sorted(glob.glob(os.path.join(data_dir, p), recursive=True)):
            if os.path.isfile(f) and f not in out and os.path.basename(f) not in exclude:
                out.append(f)
    return out


def read_table(path):
    """Every column as text (ids keep their exact spelling; '007' stays '007'); parquet columns cast to text."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".parquet", ".pq"):
        df = pl.read_parquet(path)
        return df.with_columns([pl.col(c).cast(pl.Utf8) for c, t in df.schema.items()
                                if t not in (pl.Utf8,) and not t.is_temporal()])
    if ext == ".jsonl":
        df = pl.read_ndjson(path)
        return df.with_columns([pl.col(c).cast(pl.Utf8) for c, t in df.schema.items()
                                if t.is_numeric() or t == pl.Boolean])
    with open(path, errors="replace") as fh:
        head = fh.read(4096)
    sep = "\t" if ext == ".tsv" or head.count("\t") > head.count(",") else ","
    return pl.read_csv(path, separator=sep, infer_schema_length=0)


_INT_RE = re.compile(r"^-?(0|[1-9]\d*)$")
_WHOLE_FLOAT_RE = re.compile(r"^-?\d+\.0+$")


def id_keys(s):
    """Id column -> canonical text keys ('12.0' -> '12', whitespace stripped). Null -> None."""
    out = []
    for v in s.cast(pl.Utf8).to_list():
        if v is None:
            out.append(None)
            continue
        v = v.strip()
        if _WHOLE_FLOAT_RE.match(v):
            v = v.split(".")[0]
        out.append(v)
    return out


def id_values(keys, mode):
    """Keys -> the values we yield: ints if mode is int, or auto and every key is a plain integer; else the text."""
    if mode == "str":
        return list(keys)
    if mode == "int" or all(k is not None and _INT_RE.match(k) for k in keys):
        try:
            return [int(k) for k in keys]
        except (TypeError, ValueError):
            if mode == "int":
                raise
    return list(keys)


def _iso(v):
    try:
        v = v.strip()
        if v.endswith("Z") or v.endswith("z"):
            v = v[:-1] + "+00:00"
        d = datetime.fromisoformat(v)
    except (ValueError, AttributeError):
        try:
            d = datetime.strptime(v.strip()[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return float("nan")
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.timestamp()


def to_seconds(s):
    """Timestamps -> float epoch seconds: Datetime/Date, epoch s / ms / us / ns (numbers or numeric text), ISO text.
    Null or unparseable -> nan."""
    if s.dtype.is_temporal():
        if s.dtype == pl.Date:
            s = s.cast(pl.Datetime("ms"))
        return (s.dt.epoch("ms").cast(pl.Float64) / 1000.0).fill_null(float("nan")).to_numpy().astype(np.float64)
    if s.dtype.is_numeric():
        x = s.cast(pl.Float64).fill_null(float("nan")).to_numpy().astype(np.float64)
    else:
        st = s.cast(pl.Utf8).str.strip_chars()
        num = st.cast(pl.Float64, strict=False)
        n_text = int((st.is_not_null() & (st != "")).sum())
        if n_text and int(num.is_not_null().sum()) >= n_text:
            x = num.fill_null(float("nan")).to_numpy().astype(np.float64)
        else:
            cache = {}
            x = np.array([float("nan") if v is None or v == "" else cache.setdefault(v, _iso(v))
                          for v in st.to_list()], np.float64)
            return x
    fin = np.isfinite(x)
    if fin.any():
        med = float(np.median(np.abs(x[fin])))
        x = x / (1e9 if med > 1e17 else 1e6 if med > 1e14 else 1e3 if med > 1e11 else 1.0)
    return x


class Catalog:
    """Unique items (key -> index), the yielded value per item, and validity windows (an item may have several)."""

    def __init__(self, df, cols, id_mode="auto"):
        ci = _pick(df.columns, cols["item"])
        if ci is None:
            raise ValueError(f"catalog: no item column among {cols['item']} (columns {df.columns}); edit COLS")
        cf, ct = _pick(df.columns, cols["valid_from"]), _pick(df.columns, cols["valid_to"])
        keys = id_keys(df[ci])
        vf = to_seconds(df[cf]) if cf else np.full(len(keys), -np.inf)
        vt = to_seconds(df[ct]) if ct else np.full(len(keys), np.inf)
        vf = np.where(np.isfinite(vf), vf, -np.inf)
        vt = np.where(np.isfinite(vt), vt, np.inf)
        self.cols_used = {"item": ci, "valid_from": cf, "valid_to": ct}
        self.index, self.keys = {}, []
        first_f, first_t, extra = [], [], []
        for k, f, t in zip(keys, vf, vt):
            if k is None:
                continue
            j = self.index.get(k)
            if j is None:
                self.index[k] = len(self.keys)
                self.keys.append(k)
                first_f.append(f)
                first_t.append(t)
            else:
                extra.append((j, f, t))
        self.vf, self.vt = np.array(first_f, np.float64), np.array(first_t, np.float64)
        self.extra = extra                                  # (item index, from, to) for repeated item rows
        self.extra_by = {}
        for j, f, t in extra:
            self.extra_by.setdefault(j, []).append((f, t))
        self.out = id_values(self.keys, id_mode)
        self.out_set = set(self.out)
        self.n = len(self.keys)
        if not self.n:
            raise ValueError("catalog: no items")

    def valid(self, ci, t):
        """ci: item indices (any shape; -1 = not in the catalogue), t: broadcastable times -> bool."""
        ci = np.asarray(ci)
        cs = np.clip(ci, 0, self.n - 1)
        ok = (ci >= 0) & (self.vf[cs] <= t) & (t < self.vt[cs])
        for j, f, to in self.extra:
            ok |= (ci == j) & (f <= t) & (t < to)
        return ok

    def valid1(self, ci, t):
        if ci < 0 or ci >= self.n:
            return False
        if self.vf[ci] <= t < self.vt[ci]:
            return True
        return any(f <= t < to for f, to in self.extra_by.get(ci, ()))


def read_catalog(data_dir, id_mode="auto"):
    fs = _find(data_dir, FILES["catalog"])
    if not fs:
        raise FileNotFoundError(f"no catalogue file {FILES['catalog']} in {data_dir}; edit FILES")
    return Catalog(read_table(fs[0]), COLS["catalog"], id_mode), fs[0]


def read_x_pred(data_dir, id_mode="auto"):
    fs = _find(data_dir, FILES["x_pred"])
    if not fs:
        raise FileNotFoundError(f"no x_pred file {FILES['x_pred']} in {data_dir}; edit FILES")
    df = read_table(fs[0])
    c = COLS["x_pred"]
    cr, cu, ct = _pick(df.columns, c["rowid"]), _pick(df.columns, c["user"]), _pick(df.columns, c["ts"])
    if cr is not None:
        rkeys = id_keys(df[cr])
        rkeys = [k if k is not None else f"__null{i}" for i, k in enumerate(rkeys)]
    else:
        rkeys = [str(i) for i in range(df.height)]
    users = id_keys(df[cu]) if cu else [None] * df.height
    t = to_seconds(df[ct]) if ct else np.full(df.height, np.nan)
    if not np.isfinite(t).all():
        fill = float(np.nanmedian(t)) if np.isfinite(t).any() else time.time()
        t = np.where(np.isfinite(t), t, fill)
    return {"rowkey": rkeys, "rowout": id_values(rkeys, id_mode), "user": users, "t": t,
            "cols_used": {"rowid": cr, "user": cu, "ts": ct}, "file": fs[0]}


def _clicked(s):
    if s.dtype == pl.Boolean:
        return s.fill_null(False)
    st = s.cast(pl.Utf8).str.strip_chars().str.to_lowercase()
    num = st.cast(pl.Float64, strict=False)
    return (num.fill_null(0) > 0) | st.is_in(list(ACCEPT)).fill_null(False)


def normalize_feedback(df):
    """Any feedback table -> columns event, user, item (text keys), ts (float s), clicked (bool), team (text);
    deduplicated. None if it has no user + item columns."""
    c = COLS["feedback"]
    cu, ci = _pick(df.columns, c["user"]), _pick(df.columns, c["item"])
    if cu is None or ci is None:
        return None
    ce, ct, cc, cm = (_pick(df.columns, c[k]) for k in ("event", "ts", "clicked", "team"))
    n = df.height
    out = pl.DataFrame({
        "event": pl.Series(id_keys(df[ce]) if ce else [None] * n, dtype=pl.Utf8),
        "user": pl.Series(id_keys(df[cu]), dtype=pl.Utf8),
        "item": pl.Series(id_keys(df[ci]), dtype=pl.Utf8),
        "ts": pl.Series(to_seconds(df[ct]) if ct else np.full(n, np.nan)),
        "clicked": _clicked(df[cc]) if cc else pl.Series([True] * n),
        "team": pl.Series(df[cm].cast(pl.Utf8).to_list() if cm else [None] * n, dtype=pl.Utf8),
    })
    out = out.filter(pl.col("user").is_not_null() & pl.col("item").is_not_null())
    return out, {"event": ce, "user": cu, "item": ci, "ts": ct, "clicked": cc, "team": cm}


def read_feedback(path, exclude=()):
    """Feedback files under `path` (a folder or one file): flat tables, else JSONL. Deduplicated by
    (event, user, item, team) when there is an event column, else exact duplicate rows dropped."""
    if os.path.isfile(path):
        files, jfiles = [path], []
    else:
        files = [f for f in _find(path, FILES["feedback"], exclude) if not f.lower().endswith(".jsonl")]
        jfiles = _find(path, FILES["feedback_jsonl"], exclude)
    parts, used, cols = [], [], None
    for group in (files, jfiles):
        for f in group:
            try:
                r = normalize_feedback(read_table(f))
            except Exception as e:  # noqa: BLE001
                log(f"feedback {os.path.basename(f)} unreadable ({type(e).__name__}: {e}); skipped")
                continue
            if r is not None:
                parts.append(r[0])
                used.append(f)
                cols = r[1]
        if parts:
            break
    if not parts:
        return None, [], None
    fb = pl.concat(parts, how="vertical_relaxed")
    n0 = fb.height
    if fb["event"].null_count() < fb.height:
        fb = fb.unique(subset=["event", "user", "item", "team"], keep="first", maintain_order=True)
    else:
        fb = fb.unique(maintain_order=True)
    log(f"feedback: {fb.height} rows ({n0 - fb.height} duplicates dropped) from {[os.path.basename(f) for f in used]}"
        f", columns {cols}")
    return fb, used, cols


# ------------------------------------------------------------------------------------------------- policy
POLICIES = ("laneA", "greedy", "mask", "maskx")


def own_and_rival(fb, label):
    """From a normalised feedback table: ({user: set(item)} our rejected/skipped offers (team == label, not clicked),
    {user: set(item)} items any OTHER team offered that user, whatever the response). Keys are text keys."""
    own, riv = {}, {}
    if fb is None or label is None or not fb.height or fb["team"].null_count() == fb.height:
        return own, riv
    lab = str(label)
    f = fb.filter((pl.col("team") == lab) & ~pl.col("clicked")).select("user", "item")
    for u, i in f.iter_rows():
        own.setdefault(u, set()).add(i)
    f = fb.filter(pl.col("team").is_not_null() & (pl.col("team") != lab)).select("user", "item").unique()
    for u, i in f.iter_rows():
        riv.setdefault(u, set()).add(i)
    return own, riv


def policy_rejections(policy, own, riv):
    """mask: every rejected pair; maskx (sweep.py laneA_maskx): only pairs no rival ever offered that user;
    laneA / greedy: none."""
    if policy == "mask":
        return {u: set(s) for u, s in own.items() if s}
    if policy == "maskx":
        out = {u: s - riv.get(u, set()) for u, s in own.items()}
        return {u: s for u, s in out.items() if s}
    return {}


def policy_rank(cand, p, users, rej):
    """Mask rejected items (-inf) in a row only if another finite candidate stays, then sort each row by p
    descending (stable). p must already be -inf for invalid / padding candidates. Returns (cand, p) sorted."""
    p = p.copy()
    if rej:
        for r, u in enumerate(users):
            s = rej.get(u)
            if s:
                bad = np.isin(cand[r], list(s))
                if (~bad & np.isfinite(p[r])).any():
                    p[r] = np.where(bad, -np.inf, p[r])
    o = np.argsort(-p, axis=1, kind="stable")
    return np.take_along_axis(cand, o, 1), np.take_along_axis(p, o, 1)


# ------------------------------------------------------------------------------------------------- guard
class Guard:
    """The yield path: one item per rowid, never a rowid twice, every item in the catalogue and valid at the row's
    time. emit() tries the model's ranked keys, then the precomputed fallback, then a full scan in popularity order;
    only when NO catalogue item is valid at that time does it yield a catalogue item that is not valid (counted)."""

    def __init__(self, cat, pop_ci):
        self.cat, self.pop_ci = cat, pop_ci
        self.seen = set()
        self.n = {"model": 0, "next_best": 0, "fallback": 0, "rescan": 0, "none_valid": 0, "dup_skipped": 0}

    def ok(self, key, t):
        ci = self.cat.index.get(key, -1) if key is not None else -1
        return ci if self.cat.valid1(ci, t) else -1

    def emit(self, rowkey, t, ranked, fb_ci, from_model):
        if rowkey in self.seen:
            self.n["dup_skipped"] += 1
            return None
        ci = -1
        for j, key in enumerate(ranked or ()):
            ci = self.ok(key, t)
            if ci >= 0:
                self.n["model" if j == 0 else "next_best"] += 1
                break
        if ci < 0 and fb_ci >= 0 and self.ok(self.cat.keys[fb_ci], t) >= 0:
            ci = fb_ci
            self.n["fallback"] += 1
        if ci < 0:
            v = np.flatnonzero(self.cat.valid(self.pop_ci, t))
            if len(v):
                ci = int(self.pop_ci[v[0]])
                self.n["rescan"] += 1
            else:
                ci = int(self.pop_ci[0])              # nothing valid at all at this time: in-catalogue, scores 0
                self.n["none_valid"] += 1
        item = self.cat.out[ci]
        assert item in self.cat.out_set
        self.seen.add(rowkey)
        return item


# ------------------------------------------------------------------------------------------------- solver
def _hook():
    p = os.path.join(HERE, "_test_hook.py")         # tests only; never in a model.zip
    if not os.path.exists(p):
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("_solution_test_hook", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    log("TEST HOOK loaded")
    return m


class Solver:
    def __init__(self, data_dir, s):
        self.s, self.data_dir = s, data_dir
        self.deadline = _T_IMPORT + float(s["budget_s"]) - float(s["margin_s"])
        self.hook = _hook()
        t = time.time()
        self.cat, cf = read_catalog(data_dir, s["id_output"])
        self.x = read_x_pred(data_dir, s["id_output"])
        log(f"catalog {self.cat.n} items ({len(self.cat.extra)} extra windows) cols {self.cat.cols_used}; "
            f"x_pred {len(self.x['rowkey'])} rows cols {self.x['cols_used']} ({time.time() - t:.1f}s)")
        excl = {os.path.basename(cf), os.path.basename(self.x["file"])}
        try:
            self.fb = read_feedback(data_dir, excl)[0]
        except Exception as e:  # noqa: BLE001
            log(f"feedback unreadable ({type(e).__name__}: {e}); cold start for everyone")
            self.fb = None
        # model item space (dense ids) <-> catalogue
        ip = os.path.join(HERE, "item_ids.json")
        self.model_keys = json.load(open(ip)) if os.path.exists(ip) else []
        self.d2c = np.array([self.cat.index.get(k, -1) for k in self.model_keys], np.int64)
        self.k2d = {k: i for i, k in enumerate(self.model_keys)}
        self._popularity()
        self._histories()
        t = time.time()
        self.fb_ci = self._fallback_all()
        log(f"fallback for {len(self.fb_ci)} rows ({time.time() - t:.2f}s)")

    # popularity order over catalogue items: recent clicks, all clicks, build-time order, catalogue order
    def _popularity(self):
        n = self.cat.n
        recent = np.zeros(n)
        total = np.zeros(n)
        if self.fb is not None and self.fb.height:
            cl = self.fb.filter(pl.col("clicked"))
            if cl.height:
                ci = np.array([self.cat.index.get(k, -1) for k in cl["item"].to_list()], np.int64)
                ts = cl["ts"].to_numpy()
                ok = ci >= 0
                np.add.at(total, ci[ok], 1)
                tmax = np.nanmax(ts) if np.isfinite(ts).any() else np.nan
                rec = ok & (ts >= tmax - float(self.s["recent_days"]) * 86400) if np.isfinite(tmax) else ok
                np.add.at(recent, ci[rec], 1)
        build = np.full(n, 1e9)
        pp = os.path.join(HERE, "popular.json")
        if os.path.exists(pp):
            for r, k in enumerate(json.load(open(pp))):
                j = self.cat.index.get(k, -1)
                if j >= 0:
                    build[j] = min(build[j], r)
        self.pop_ci = np.lexsort((np.arange(n), build, -total, -recent)).astype(np.int64)

    def _histories(self):
        """Per-user click arrays (dense model ids, seconds), for as-of histories."""
        self.hu = {}
        if self.fb is None or not self.fb.height or not self.model_keys:
            return
        cl = self.fb.filter(pl.col("clicked")).select("user", "item", "ts")
        d = np.array([self.k2d.get(k, -1) for k in cl["item"].to_list()], np.int64)
        cl = cl.with_columns(pl.Series("d", d)).filter((pl.col("d") >= 0) & pl.col("ts").is_not_nan())
        cl = cl.sort(["user", "ts"])
        us = cl["user"].to_list()
        di, ts = cl["d"].to_numpy(), cl["ts"].to_numpy()
        if not len(us):
            return
        brk = [0] + [i for i in range(1, len(us)) if us[i] != us[i - 1]] + [len(us)]
        for a, b in zip(brk[:-1], brk[1:]):
            self.hu[us[a]] = (di[a:b], ts[a:b])

    def history(self, u, t):
        h = self.hu.get(u)
        if h is None:
            return []
        e = int(np.searchsorted(h[1], t, side="left"))         # clicks strictly before the row's time
        a = max(0, e - int(self.s["hist_len"]))
        return [(int(i), int(x), 1) for i, x in zip(h[0][a:e], h[1][a:e])]

    def _fallback_all(self):
        t = self.x["t"]
        out = np.full(len(t), -1, np.int64)
        top = self.pop_ci[: int(self.s["top_m"])]
        for s0 in range(0, len(t), 8192):
            tt = t[s0:s0 + 8192, None]
            V = self.cat.valid(top[None, :], tt)
            has = V.any(1)
            out[s0:s0 + 8192] = np.where(has, top[V.argmax(1)], -1)
        miss = np.flatnonzero(out < 0)
        for s0 in range(0, len(miss), 1024):               # rare: a full scan in popularity order
            r = miss[s0:s0 + 1024]
            V = self.cat.valid(self.pop_ci[None, :], t[r, None])
            out[r] = np.where(V.any(1), self.pop_ci[V.argmax(1)], -1)
        return out

    def load_model(self):
        t = time.time()
        if self.hook is not None and getattr(self.hook, "LOAD_DELAY_S", 0):
            time.sleep(self.hook.LOAD_DELAY_S)
        import venue_offer as vo
        m = vo.load_native(HERE)
        self.load_s = time.time() - t
        log(f"model loaded in {self.load_s:.1f}s ({m.n_items} items)")
        return m

    def _rejections(self, policy):
        """{user key: set(dense ids)} for mask / maskx: pairs baked at build (masked.json: own rejections + rival
        offers) united with the same pairs from this run's feedback (team_label), then the policy's rule."""
        own, riv = {}, {}
        mp = os.path.join(HERE, "masked.json")
        if os.path.exists(mp):
            b = json.load(open(mp))
            for src, dst in ((b.get("own_rejected", {}), own), (b.get("rival_offered", {}), riv)):
                for u, items in src.items():
                    dst.setdefault(u, set()).update(items)
        o2, r2 = own_and_rival(self.fb, self.s.get("team_label"))
        for src, dst in ((o2, own), (r2, riv)):
            for u, items in src.items():
                dst.setdefault(u, set()).update(items)
        rej = policy_rejections(policy, own, riv)
        return {u: {self.k2d[i] for i in s if i in self.k2d} for u, s in rej.items()}

    def score_rows(self, m, idx, rej):
        """Ranked candidate keys (best first, valid at the row's time only) for rows idx; [] = use the fallback."""
        t = self.x["t"][idx]
        users = [self.x["user"][i] for i in idx]
        hs = [self.history(u, tt) for u, tt in zip(users, t)]
        cand = m.candidates(hs, int(self.s["k_model"]))
        kp = int(self.s["k_pop"])
        if kp:                                             # popular items valid now, known to the model
            top = self.pop_ci[: int(self.s["top_m"])]
            c2d = np.full(self.cat.n, -1, np.int64)
            c2d[self.d2c[self.d2c >= 0]] = np.flatnonzero(self.d2c >= 0)
            td = c2d[top]
            V = self.cat.valid(top[None, :], t[:, None]) & (td >= 0)[None, :]
            o = np.argsort(~V, axis=1, kind="stable")[:, :kp]
            extra = np.where(np.take_along_axis(V, o, 1), td[o], -1)
            cand = np.hstack([cand, extra])
        p = np.asarray(m.score(hs, cand), np.float64)
        cs = np.where((cand >= 0) & (cand < len(self.d2c)), cand, 0)
        ci = np.where((cand >= 0) & (cand < len(self.d2c)), self.d2c[cs], -1)
        valid = self.cat.valid(ci, t[:, None])
        if self.hook is not None and hasattr(self.hook, "scores"):
            p = self.hook.scores(p, valid)
        p = np.where(valid & np.isfinite(p), p, -np.inf)       # the policy only ever sees valid candidates
        cand, p = policy_rank(cand, p, users, rej)
        out = []
        for r in range(len(idx)):
            out.append([self.model_keys[cand[r, j]] for j in range(min(3, cand.shape[1])) if np.isfinite(p[r, j])])
        if self.hook is not None and hasattr(self.hook, "ranked"):
            out = self.hook.ranked(out, self, idx)
        return out

    def run(self, batch_size):
        n = len(self.x["rowkey"])
        users, t = self.x["user"], self.x["t"]
        # warm users (a click before the row's time) first: that is where the model gains most over the fallback
        warm = np.array([u in self.hu and self.hu[u][1][0] < tt for u, tt in zip(users, t)], bool) if n else \
            np.zeros(0, bool)
        order = np.r_[np.flatnonzero(warm), np.flatnonzero(~warm)]
        guard = Guard(self.cat, self.pop_ci)
        model, rej, model_ok = None, {}, True
        try:
            model = self.load_model()
            pol = self.s["policy"]
            if pol not in POLICIES:
                log(f"unknown policy {pol!r}: using laneA")
                pol = "laneA"
            rej = self._rejections(pol) if pol in ("mask", "maskx") else {}
            log(f"policy {pol}: {sum(len(v) for v in rej.values())} masked pairs for {len(rej)} users")
        except Exception as e:  # noqa: BLE001
            log(f"MODEL LOAD FAILED ({type(e).__name__}: {e}); fallback for every row")
            model_ok = False
        log(f"warm rows {int(warm.sum())}, cold {int((~warm).sum())}; deadline in {self.deadline - time.time():.0f}s")
        per_row = None
        pos, n_model_rows = 0, 0
        pending = []
        chunk0 = min(256, int(self.s["model_chunk"]))
        while pos < n:
            left = self.deadline - time.time()
            size = chunk0 if per_row is None else int(self.s["model_chunk"])
            if per_row:                                    # shrink the chunk to what fits in the time left
                size = max(64, min(size, int((left - 5.0) / (1.5 * per_row))))
            idx = order[pos:pos + size]
            ranked = None
            need = (per_row or 0) * len(idx) * 1.5
            if model_ok and left > max(need, 5.0):
                ranked, err, dt = self._timed(model, idx, rej, left)
                if ranked is None:
                    log(f"model stopped at row {pos}: {err}; fallback for the remaining {n - pos} rows")
                    model_ok = False
                else:
                    per_row = dt / max(len(idx), 1) if per_row is None else max(per_row, dt / max(len(idx), 1))
                    n_model_rows += len(idx)
            elif model_ok:
                log(f"deadline: fallback for the remaining {n - pos} rows ({left:.1f}s left, chunk needs ~{need:.1f}s)")
                model_ok = False
            for j, r in enumerate(idx):
                item = guard.emit(self.x["rowkey"][r], t[r], ranked[j] if ranked else None, int(self.fb_ci[r]),
                                  ranked is not None)
                if item is not None:
                    pending.append((self.x["rowout"][r], item))
                if len(pending) >= batch_size:
                    yield pending
                    pending = []
            pos += len(idx)
        if pending:
            yield pending
        log(f"done: {len(guard.seen)} rows, model-scored {n_model_rows}, picks {guard.n}")
        self.stats = dict(guard.n, rows=len(guard.seen), model_rows=n_model_rows)

    def _timed(self, model, idx, rej, left):
        """Score in a worker thread; give up (keep the fallback) if it would run past the deadline."""
        box = {}

        def work():
            try:
                if self.hook is not None and getattr(self.hook, "BATCH_DELAY_S", 0):
                    time.sleep(self.hook.BATCH_DELAY_S)
                box["r"] = self.score_rows(model, idx, rej)
            except Exception as e:  # noqa: BLE001
                box["e"] = f"{type(e).__name__}: {e}"

        t = time.time()
        th = threading.Thread(target=work, daemon=True)
        th.start()
        th.join(timeout=max(left, 0.0))
        dt = time.time() - t
        if th.is_alive():
            return None, f"chunk of {len(idx)} rows still running at the deadline", dt
        if "e" in box:
            return None, box["e"], dt
        return box["r"], None, dt


def predict(data_dir, batch_size=256):
    """Generator: yields lists of (rowid, itemID), one item for every row of x_pred.csv, each rowid once."""
    s = _settings()
    log(f"predict({data_dir!r}, batch_size={batch_size}) settings {s}")
    solver = Solver(data_dir, s)
    yield from solver.run(int(batch_size))
