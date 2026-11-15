"""venue-v2 submission entry point: predict(data_dir, batch_size=256) -> generator of [(rowid, itemID), ...].

Policy: plain lane A (greedy best item VALID at the row's time; organisers' facts 13 Nov: no team column, pooled
slates, so no mask). The lane A native model (venue_offer.load_native) is found next to this file, in a single
sub-folder, or one level up (zip root or folder). Every yielded pair goes through Guard: a rowid (the exact value
yielded) never twice; the item always a catalogue item and valid at the row's time whenever any item is.

Time: everything is measured from import. The catalogue + x_pred are read first (stdlib csv), the fallback (most
popular item valid at each time; sweep line over window edges) is computed at once; events, histories and the model
load run in a worker thread. If the model is not ready by EARLY_S, fallback batches are yielded meanwhile; model work
is cut BUDGET_S - MARGIN_S after import and the remaining rows get the fallback. Missing polars / lightgbm / model
files: the fallback path needs only numpy + the standard library.

EDIT ON THE DAY: ID_OUTPUT / ROWID_OUTPUT, COLS (first match wins, case-insensitive), FILES. SOLUTION_* env variables
and config.json next to this file override SETTINGS (tests, build_zip.sh).
"""
import time

_T_IMPORT = time.time()

import sys  # noqa: E402

sys.dont_write_bytecode = True                  # read-only box: no __pycache__ for the modules imported below

import bisect  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import heapq  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------------------------- EDIT ON THE DAY
# Match what check-submission expects. Organisers' README (13 Nov): "a list of (rowid, itemID) pairs, both strings"
# -> "str" (DEFAULT): the exact cell text of catalog.csv / x_pred.csv, nothing stripped.
# "auto": the dtype pandas.read_csv gives the CSV column (int64 -> int, float64 -> int when integral, else the exact
# text); "int": int(cell). Env SOLUTION_ID_OUTPUT / SOLUTION_ROWID_OUTPUT override (tests).
ID_OUTPUT = "str"
ROWID_OUTPUT = "str"
COLS = {
    "catalog": {"item": ["itemID", "item_id", "item"],
                "valid_from": ["valid_from", "validFrom"],
                "valid_to": ["valid_to", "validTo"]},
    "x_pred": {"rowid": ["rowid", "row_id", "rowID"],
               "user": ["user_id", "userID", "user"],
               "ts": ["timestamp", "ts", "time"]},
    "events": {"event": ["event_id", "eventID"],
               "user": ["user_id", "userID"],
               "ts": ["timestamp", "ts", "time"],
               "displayed": ["displayed_items", "displayed", "slate", "items"],
               "clicked": ["clicked_item", "clicked", "click"]},
}
FILES = {
    "catalog": ["catalog.csv", "catalogue.csv"],
    "catalog_parquet": ["catalog.parquet", "catalogue.parquet"],       # only to read the itemID dtype
    "x_pred": ["x_pred.csv"],
    "x_pred_parquet": ["x_pred.parquet"],
    "events": ["feedback.jsonl", "*.jsonl", "**/*.jsonl"],   # cumulative snapshots: deduplicated by event_id
    "round_config": ["round_config.json"],
}
SETTINGS = {
    "budget_s": 200.0,       # model work stops BUDGET_S - MARGIN_S after import (venue: 240 s wall, loading included)
    "margin_s": 20.0,
    "early_s": 60.0,         # model / events not ready by then: start yielding fallback batches meanwhile,
    "early_every_s": 2.0,    # one batch every this many seconds (so a late model still gets most rows)
    "k_model": 50,           # lane A candidates per row (50 = the market sweep)
    "k_pop": 10,             # + this many popular items valid at the row's time
    "top_m": 256,
    "model_chunk": 2048,
    "recent_days": 7.0,      # popularity window (event clicks) for the fallback
    "hist_len": 50,
    "reoffer_recent": 0,     # 1: offer the user's most recent past click valid at the row's time; 2: the user's most-
                             # clicked valid item, tie -> most recent (else lane A). 0 = off. #90, round-1 labels.
                             # 4: best response to the predicted pooled slate (bestresp.py, own_prev.json), else mode 2
    "br_mode": "model",      # reoffer_recent 4: 'model' (switch if P gain >= br_delta) or 'rival' (LB-safe variant)
    "br_delta": 0.10,
    "br_rival_thr": 0.5,     # br_mode 'rival': may only switch to items the user's rivals offered on > this share of
                             # the user's earlier pooled slates. 0.5 = as before. #144
    "tie_decay": 0.95,       # tie on click count -> sum(tie_decay ** user events since each click), then most recent.
    "warm_rule": "",         # round 3: "" (off), "ratio" = (c+warm_a)/(s+warm_b), "missdecay" = (c-warm_m*miss)/
                             # (1+warm_d*since); ranks the user's valid past clicks (round-2 labels, #123)
                             # "last" = the user's MOST RECENT past click valid at the row time (organiser hint for
                             # round 3: the user's last pick is the one they pick again; nihal/r3-last-click)
    "warm_a": 1.0, "warm_b": 14.0, "warm_m": 0.1, "warm_d": 0.1,
    "warm_guard": 0.0,       # >0: only switch away from the mode-2 pick if its score is beaten by > this (insurance)
    "warm_early_h": 0.0,     # >0: rows before (first x_pred time + this many hours) use warm_early_m/_d in 'missdecay'
    "warm_early_m": 0.2, "warm_early_d": 0.1,   # (night loop area C, round-2 labels: X=36, m0.2 d0.1, +0.47 +- 0.14)
    "new_user_item": "",     # round 3: "prev_round" = users with no event get the last round's most-clicked
                             # item valid at the row time, falling back down its ranking (#133)
    "nu_window_days": 5.0,
                             # Drives BOTH solution.py mode 2/4 fallback picks (#126) and bestresp's default pick
                             # (#144). Default ON at 0.95 (Adarsh 14 Nov; +0.53 SE 0.20 run 8, +0.0054 Tanmai). 0 = off.
    "alt_hits": [],          # item keys of 'hit' items, best first. Rows with NO valid past click whose pick is a hit the
                             # user was already shown (never clicked) get the first listed hit they were never shown,
                             # valid at the row's time. [] = off. (round-2 labels: never-clicked items lose share with
                             # every exposure, 14.5 % -> 9.6 % -> 8.2 %; a fresh hit wins ~14-15 % per first exposure)
    "cold_k": 0,             # >0: users with no click history get one of the top cold_k items by smoothed CTR
    "cold_prior": 300.0,     # (prior cold_prior) valid at the row's time, spread by crc32(user) % cold_k. cold_k 0 =
                             # off (lane A on an empty history). Users absent from the events only; no events -> off.
                             # phase2/appeal/COLD_R2.md
    "appeal_alpha": 0.0,     # >0: rank by logit(lane A p) + alpha * logit(smoothed item CTR) (item_ctr.json). OFF:
                             # the independent review found the top-CTR picks do not hold out (winner's curse); see
                             # phase2/appeal/PREREG.md. Only switch on after a check on held-out argmax picks.
    "id_output": ID_OUTPUT,
    "rowid_output": ROWID_OUTPUT,
}
NULLS = {"", "none", "null", "na", "n/a", "nan", "nat", "<na>", "-", "--"}
# ------------------------------------------------------------------------------------------------------------------


def log(msg):
    print(f"[solution {time.time() - _T_IMPORT:6.1f}s] {msg}", file=sys.stderr, flush=True)


def _settings():
    s = dict(SETTINGS)
    md = model_dir()
    cp = os.path.join(md or HERE, "config.json")
    if os.path.exists(cp):
        try:
            s.update(json.load(open(cp)).get("settings", {}))
        except Exception as e:  # noqa: BLE001
            log(f"config.json unreadable ({e}); defaults")
    for k, v in list(s.items()):
        ev = os.environ.get("SOLUTION_" + k.upper())
        if ev is not None:
            s[k] = type(v)(ev) if isinstance(v, (int, float)) else ev
    return s


def model_dir():
    """Folder holding model_meta.json: next to this file, a single sub-folder, or one level up."""
    cands = [HERE] + sorted(d for d in glob.glob(os.path.join(HERE, "*")) if os.path.isdir(d)) + \
        [os.path.dirname(HERE)]
    for d in cands:
        if os.path.exists(os.path.join(d, "model_meta.json")):
            return d
    return None


# ------------------------------------------------------------------------------------------------- reading
def norm_name(c):
    """Header name for matching: BOM, whitespace and quotes stripped, lower case."""
    return str(c).replace("\ufeff", "").strip().strip("\"'").strip().lower()


def _pick(cols, names):
    low = {}
    for c in cols:
        low.setdefault(norm_name(c), c)
    for n in names:
        if n in cols:
            return n
        if norm_name(n) in low:
            return low[norm_name(n)]
    return None


def _find(data_dir, patterns):
    out = []
    for p in patterns:
        for f in sorted(glob.glob(os.path.join(data_dir, p), recursive=True)):
            if os.path.isfile(f) and f not in out:
                out.append(f)
    return out


def read_csv_cols(path):
    """{column: [cell text]} with the standard library (cells exactly as in the file)."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        head = fh.read(4096)
        fh.seek(0)
        sep = "\t" if head.count("\t") > head.count(",") else ","
        r = csv.reader(fh, delimiter=sep)
        hdr = [h.replace("\ufeff", "").strip().strip("\"'").strip() for h in next(r)]
        cols = [[] for _ in hdr]
        for row in r:
            if not row:
                continue
            for j in range(len(hdr)):
                cols[j].append(row[j] if j < len(row) else "")
    return dict(zip(hdr, cols))


def read_parquet_cols(path):
    """{column: [text or None]} from a parquet file (pyarrow, else polars); numbers as their plain text."""
    try:
        import pyarrow.parquet as pq
        t = pq.read_table(path)
        cols = {c: t.column(c).to_pylist() for c in t.column_names}
    except ImportError:
        import polars as pl
        df = pl.read_parquet(path)
        cols = {c: df[c].to_list() for c in df.columns}

    def txt(v):
        if v is None:
            return None
        if isinstance(v, datetime):
            return v.isoformat()
        if isinstance(v, float) and v == v and v == int(v) and abs(v) < 1e18:
            return str(int(v))
        return str(v)
    return {c: [txt(v) for v in vs] for c, vs in cols.items()}


def canonical_files(data_dir):
    """File names round_config.json's `files` manifest marks as canonical (any shape: {"x_pred": {"canonical":
    "x_pred.csv", ...}}, {"canonical": [...]}, ...). Never raises; [] if there is nothing usable."""
    out = []
    try:
        fs = _find(data_dir, FILES["round_config"])
        if not fs:
            return out
        cfg = json.load(open(fs[0], encoding="utf-8-sig"))
        files = cfg.get("files") if isinstance(cfg, dict) else None

        def walk(o, canon):
            if isinstance(o, dict):
                for k, v in o.items():
                    c = canon or "canonical" in str(k).lower()
                    if isinstance(v, str) and c and v.lower().endswith((".csv", ".jsonl")):
                        out.append(os.path.basename(v))
                    elif isinstance(v, bool) and v and "canonical" in str(k).lower():
                        for kk in ("path", "name", "file", "filename"):
                            if isinstance(o.get(kk), str):
                                out.append(os.path.basename(o[kk]))
                    else:
                        walk(v, c)
            elif isinstance(o, list):
                for v in o:
                    if isinstance(v, str) and canon and v.lower().endswith((".csv", ".jsonl")):
                        out.append(os.path.basename(v))
                    else:
                        walk(v, canon)
        walk(files, False)
    except Exception as e:  # noqa: BLE001
        log(f"round_config.json files manifest unreadable ({type(e).__name__}: {e}); default file names")
    return [f for f in dict.fromkeys(out) if os.path.isfile(os.path.join(data_dir, f))]


def _with_canonical(data_dir, names, stem):
    """names with the manifest's canonical file for this stem (x_pred / catalog / feedback) first."""
    ext = os.path.splitext(names[0])[1].lower()                 # .csv for tables, .jsonl for the events
    c = [f for f in canonical_files(data_dir) if f.lower().startswith(stem) and f.lower().endswith(ext)]
    return c + [n for n in names if n not in c]


def read_cols(data_dir, csv_names, pq_names):
    """CSV (canonical) if present, else the parquet copy. Returns (cols, csv path or None, parquet path or None)."""
    stem = os.path.splitext(csv_names[0])[0].lower()[:5]
    fs, pq = _find(data_dir, _with_canonical(data_dir, csv_names, stem)), _find(data_dir, pq_names)
    if fs:
        return read_csv_cols(fs[0]), fs[0], (pq[0] if pq else None)
    if pq:
        log(f"!! no {csv_names[0]}: reading {os.path.basename(pq[0])}")
        return read_parquet_cols(pq[0]), pq[0], pq[0]
    raise FileNotFoundError(f"no {csv_names} / {pq_names} in {data_dir}; edit FILES")


def is_null(v):
    return v is None or (isinstance(v, float) and v != v) or (isinstance(v, str) and v.strip().lower() in NULLS)


_INT_RE = re.compile(r"^[+-]?[0-9]+$", re.ASCII)            # ASCII digits only ('٥'.isdigit() is True)
_WHOLE_FLOAT_RE = re.compile(r"^[+-]?[0-9]+\.0*$", re.ASCII)


def id_key(v):
    """Canonical id key: integers as int text ('007', 7, '7.0' -> '7'), other text stripped; null -> None."""
    if is_null(v):
        return None
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v == int(v) else repr(v)
    s = str(v).strip()
    if _INT_RE.match(s) or _WHOLE_FLOAT_RE.match(s):
        return str(int(float(s))) if not _INT_RE.match(s) else str(int(s))
    return s


def _parquet_kind(path, col):
    """'int' | 'str' | None: the column type in a parquet copy (pyarrow or polars, if importable)."""
    if not path:
        return None
    try:
        import pyarrow.parquet as pq
        t = pq.read_schema(path).field(col).type
        import pyarrow as pa
        return "int" if pa.types.is_integer(t) else "float" if pa.types.is_floating(t) else "str" \
            if pa.types.is_string(t) or pa.types.is_large_string(t) else None
    except Exception:  # noqa: BLE001
        pass
    try:
        import polars as pl
        t = pl.read_parquet_schema(path)[col]
        return "int" if t.is_integer() else "float" if t.is_float() else "str" if t == pl.Utf8 else None
    except Exception:  # noqa: BLE001
        return None


PANDAS_NA = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>",
             "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"}
_FLOAT_RE = re.compile(r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$", re.ASCII)


def emulate_pandas_kind(cells):
    """What pandas.read_csv would infer for this column: 'int' (int64: every non-null cell is ASCII integer text
    after strip, leading zeros / '+' allowed, no NA), 'float' (numbers, or ints with an NA), else 'str'."""
    n_null, all_int, all_num, n = 0, True, True, 0
    for c in cells:
        s = "" if c is None else str(c).strip()
        if s in PANDAS_NA:
            n_null += 1
            continue
        n += 1
        if not _INT_RE.match(s):
            all_int = False
            if not _FLOAT_RE.match(s) and s.lower() not in ("inf", "-inf", "+inf"):
                all_num = False
                break
    if n == 0:
        return "float"
    if all_int and not n_null:
        return "int"
    return "float" if all_num else "str"


def pandas_kind(path, col):
    """dtype pandas.read_csv gives column `col` of `path` -> 'int' | 'float' | 'str'; None if pandas is missing."""
    try:
        import pandas as pd
    except Exception:  # noqa: BLE001
        return None
    try:
        s = pd.read_csv(path, usecols=lambda c: norm_name(c) == norm_name(col), encoding="utf-8-sig").iloc[:, 0]
        k = s.dtype.kind
        if k == "O":  # object: Python ints beyond int64 stay ints in pandas (review 3, item 1)
            vals = s.dropna()
            if len(vals) and all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
                return "int"
        return "int" if k in "iu" else "float" if k == "f" else "str"
    except Exception as e:  # noqa: BLE001
        log(f"pandas could not read {os.path.basename(path)}:{col} ({type(e).__name__}: {e}); emulating it")
        return None


def column_kind(cells, mode, csv_path=None, col=None, parquet_kind=None, what="itemID"):
    """The kind of the id column as the grader (pandas on the canonical CSV) most likely holds it. Forced 'str' /
    'int' (ID_OUTPUT) wins; then pandas on the CSV, else its emulation; the CSV beats a disagreeing parquet copy."""
    if mode in ("str", "int"):
        return mode
    if csv_path:
        k = pandas_kind(csv_path, col)
        src = "pandas"
        if k is None:
            k, src = emulate_pandas_kind(cells), "emulated pandas"
        if parquet_kind and parquet_kind != k:
            log(f"!! {what}: parquet copy says {parquet_kind}, {src} on the CSV says {k}: the CSV wins")
        log(f"{what}: kind {k} ({src} on {os.path.basename(csv_path)})")
        return k
    return parquet_kind or emulate_pandas_kind(cells)


def to_value(cell, kind):
    """A cell as the grader holds it: int64 -> int; float64 -> int if integral else float; str -> the exact text."""
    if kind == "int":
        return int(cell.strip())
    if kind == "float":
        f = float(cell.strip())
        return int(f) if f.is_integer() else f
    return cell if isinstance(cell, str) else str(cell)


def out_values(cells, kind, what="itemID"):
    """(kind, values to yield) for these (non-null) cells. Never raises: a cell that does not convert -> the whole
    column as exact text, logged. Two different cells with the same value (007 and 7 -> 7) are logged loudly."""
    if kind in ("int", "float"):
        try:
            vals = [to_value(c, kind) for c in cells]
        except (ValueError, TypeError, AttributeError) as e:
            log(f"!! {what}: {kind} conversion failed ({e}); yielding the exact text of each cell (str)")
            kind, vals = "str", None
    if kind not in ("int", "float"):
        kind, vals = "str", [to_value(c, "str") for c in cells]
    first, n_coll = {}, 0
    for c, v in zip(cells, vals):
        if first.setdefault(v, c) != c:
            n_coll += 1
    if n_coll:
        log(f"!! {what}: {n_coll} different cells share a yielded value (e.g. '007' and '7' -> 7 as {kind})")
    return kind, vals


_LO, _FAR = 631152000.0, 4102444800.0          # 1990-01-01, 2100-01-01


def _num_s(x):
    """A number -> epoch seconds, unit decided PER VALUE: the first of s / ms / us / ns that lands in 1990-2100;
    beyond 2100 in every unit (9999-12-31 placeholders) -> +inf (open-ended); small values stay seconds."""
    if x != x:
        return float("nan")
    if x in (float("inf"), float("-inf")):
        return x
    for d in (1.0, 1e3, 1e6, 1e9):
        y = x / d
        if _LO <= y <= _FAR:
            return y
    return float("inf") if x > _FAR else x


def _iso(s):
    try:
        v = s[:-1] + "+00:00" if s[-1:] in "Zz" else s
        d = datetime.fromisoformat(v)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d"):
            try:
                d = datetime.strptime(s[:19], fmt)
                break
            except ValueError:
                d = None
        if d is None:
            return float("nan")
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    try:
        x = d.timestamp()
    except (OverflowError, OSError, ValueError):
        return float("inf")
    return float("inf") if x > _FAR else x


def to_seconds(values):
    """Per value: numbers (s / ms / us / ns), numeric text, ISO text; null tokens / unparseable -> nan."""
    cache, out = {}, np.empty(len(values), np.float64)
    for k, v in enumerate(values):
        if is_null(v):
            out[k] = np.nan
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = _num_s(float(v))
        else:
            s = str(v).strip()
            r = cache.get(s)
            if r is None:
                try:
                    r = _num_s(float(s))
                except ValueError:
                    r = _iso(s)
                cache[s] = r
            out[k] = r
    return out


class Catalog:
    """Unique items (key -> index), the yielded value per item, and merged validity windows per item.
    valid(ci, t) is vectorised (searchsorted over window starts), valid1 is the scalar check used by the Guard."""

    def __init__(self, cols, id_mode="auto", parquet_kind=None, csv_path=None):
        names = list(cols)
        c = COLS["catalog"]
        ci, cf, ct = _pick(names, c["item"]), _pick(names, c["valid_from"]), _pick(names, c["valid_to"])
        if ci is None:
            raise ValueError(f"catalog: no item column among {c['item']} (columns {names}); edit COLS")
        raw = cols[ci]
        m = len(raw)
        vf = to_seconds(cols[cf]) if cf else np.full(m, np.nan)
        vt = to_seconds(cols[ct]) if ct else np.full(m, np.nan)
        vf = np.where(np.isnan(vf), -np.inf, vf)            # empty valid_from: always
        vt = np.where(np.isnan(vt), np.inf, vt)             # empty valid_to: open-ended
        self.cols_used = {"item": ci, "valid_from": cf, "valid_to": ct}
        kind = column_kind(raw, id_mode, csv_path, ci, parquet_kind, "itemID")
        # str: one item per EXACT cell text (' 1003' and '01003' are two items to a string grader); int / float: per
        # value. alias: canonical key (id_key) -> first item, to match ids from the events / the model's item map
        exact = kind == "str"
        self.index, self.alias, self.keys, cells, wi = {}, {}, [], [], []
        for k, cell in enumerate(raw):
            ck = id_key(cell)
            if ck is None:
                wi.append(-1)
                continue
            key = cell if exact else ck
            j = self.index.get(key)
            if j is None:
                j = self.index[key] = len(self.keys)
                self.keys.append(key)
                cells.append(cell)
                self.alias.setdefault(ck, j)
            wi.append(j)
        self.n = len(self.keys)
        if not self.n:
            raise ValueError("catalog: no items")
        self.kind, self.out = out_values(cells, kind, "itemID")
        self.out_set = set(self.out)
        wi = np.array(wi, np.int64)
        keep = (wi >= 0) & (vf < vt)
        self.rows, self.n_windows_raw = m, int(keep.sum())
        self._windows(wi[keep], vf[keep], vt[keep])

    def _windows(self, it, f, e):
        o = np.lexsort((f, it))
        it, f, e = it[o], f[o], e[o]
        mi, mf, me = [], [], []
        for a, b, c in zip(it.tolist(), f.tolist(), e.tolist()):     # merge overlapping / touching windows
            if mi and mi[-1] == a and b <= me[-1]:
                if c > me[-1]:
                    me[-1] = c
            else:
                mi.append(a)
                mf.append(b)
                me.append(c)
        self.w_item = np.array(mi, np.int64)
        self.w_f = np.array(mf, np.float64)
        self.w_e = np.array(me, np.float64)
        self.U = np.unique(self.w_f)
        self.R = len(self.U) + 1
        self.w_key = self.w_item * self.R + np.searchsorted(self.U, self.w_f, "right")
        self.w_off = np.searchsorted(self.w_item, np.arange(self.n + 1))
        self.w_f_list, self.w_e_list, self.w_off_list = mf, me, self.w_off.tolist()

    def valid(self, ci, t):
        """ci: item indices (any shape; -1 = not in the catalogue), t: broadcastable times -> bool."""
        ci, t = np.broadcast_arrays(np.asarray(ci, np.int64), np.asarray(t, np.float64))
        if not len(self.w_key):
            return np.zeros(ci.shape, bool)
        q = ci * self.R + np.searchsorted(self.U, t, "right")
        pos = np.searchsorted(self.w_key, q, "right") - 1
        pc = np.clip(pos, 0, len(self.w_key) - 1)
        return (ci >= 0) & (ci < self.n) & (pos >= 0) & (self.w_item[pc] == ci) & (t < self.w_e[pc])

    def lookup(self, k):
        """Item index for an id from anywhere (catalogue key, model item map, events): exact, else canonical; -1."""
        if k is None:
            return -1
        j = self.index.get(k)
        if j is None:
            j = self.alias.get(id_key(k))
        return -1 if j is None else j

    def valid1(self, ci, t):
        if ci < 0 or ci >= self.n:
            return False
        a, b = self.w_off_list[ci], self.w_off_list[ci + 1]
        if a == b:
            return False
        j = bisect.bisect_right(self.w_f_list, t, a, b) - 1
        return j >= a and t < self.w_e_list[j]

    def first_valid_by_time(self, rank):
        """Sweep line over window edges: (edges T, best[k] = the item with the lowest rank valid on [T[k], T[k+1]),
        -1 if none). rank: (n,) popularity rank per item (lower = better)."""
        ev = sorted([(f, 1, i) for i, f in zip(self.w_item.tolist(), self.w_f_list)] +
                    [(e, -1, i) for i, e in zip(self.w_item.tolist(), self.w_e_list) if e != float("inf")])
        T = np.unique(np.array([x[0] for x in ev], np.float64)) if ev else np.zeros(0)
        best = np.full(len(T), -1, np.int64)
        active = [0] * self.n
        heap, k, rk = [], 0, rank.tolist()
        for j, tt in enumerate(T.tolist()):
            while k < len(ev) and ev[k][0] == tt:
                _, s, i = ev[k]
                active[i] += s
                if s > 0 and active[i] == 1:
                    heapq.heappush(heap, (rk[i], i))
                k += 1
            while heap and active[heap[0][1]] <= 0:
                heapq.heappop(heap)
            best[j] = heap[0][1] if heap else -1
        return T, best


def read_catalog(data_dir, id_mode=None):
    cols, f, pq = read_cols(data_dir, FILES["catalog"], FILES["catalog_parquet"])
    ci = _pick(list(cols), COLS["catalog"]["item"])
    mode = id_mode or ID_OUTPUT
    pk = _parquet_kind(pq, ci) if (pq and ci and mode == "auto") else None
    return Catalog(cols, mode, pk, f if f != pq else None), f


def _round_ref_time(data_dir):
    fs = _find(data_dir, FILES["round_config"])
    if not fs:
        return None
    try:
        cfg = json.load(open(fs[0]))
    except Exception:  # noqa: BLE001
        return None
    found = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if re.search(r"(ref|now|cutoff|start|time|ts|date)", str(k), re.I) and not isinstance(v, (dict, list)):
                    found.append(v)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(cfg)
    for v in found:
        x = to_seconds([v])[0]
        if np.isfinite(x) and _LO <= x <= _FAR:
            return float(x)
    return None


def read_x_pred(data_dir, id_mode=None):
    cols, xf, pqf = read_cols(data_dir, FILES["x_pred"], FILES["x_pred_parquet"])
    names = list(cols)
    c = COLS["x_pred"]
    cr, cu, ct = _pick(names, c["rowid"]), _pick(names, c["user"]), _pick(names, c["ts"])
    n = len(next(iter(cols.values()))) if cols else 0
    if cr is None:
        log(f"!! x_pred has no rowid column among {c['rowid']} (columns {names}): using the 0-based row number")
        cells = [str(i) for i in range(n)]
    else:
        cells = cols[cr]
    keep = [i for i, v in enumerate(cells) if not is_null(v)]
    if len(keep) < n:
        log(f"!! {n - len(keep)} x_pred rows with a null rowid are SKIPPED (no rowid to yield)")
    mode = id_mode or ROWID_OUTPUT
    pk = _parquet_kind(pqf, cr) if (pqf and cr and mode == "auto") else None
    kind = column_kind(cells, mode, xf if (xf != pqf and cr) else None, cr, pk, "rowid")
    kind, rowout = out_values([cells[i] for i in keep], kind, "rowid")
    n_dup = len(rowout) - len(set(rowout))
    if n_dup:
        log(f"!! {n_dup} x_pred rows repeat a rowid VALUE (as {kind}: e.g. '1' and '01'): only the first is yielded")
    users = [id_key(cols[cu][i]) for i in keep] if cu else [None] * len(keep)
    t = to_seconds([cols[ct][i] for i in keep]) if ct else np.full(len(keep), np.nan)
    bad = ~np.isfinite(t)
    if bad.any():
        ref = _round_ref_time(data_dir)
        fill = ref if ref is not None else (float(np.median(t[~bad])) if (~bad).any() else None)
        if fill is None:
            fill = float(np.nanmax(np.where(np.isfinite(t), t, np.nan))) if np.isfinite(t).any() else 0.0
        log(f"!! {int(bad.sum())} x_pred rows without a usable timestamp: using "
            f"{'round_config reference' if ref is not None else 'the median'} {fill}")
        t = np.where(bad, fill, t)
    return {"rowout": rowout, "user": users, "t": t, "kind": kind, "file": xf,
            "cols_used": {"rowid": cr, "user": cu, "ts": ct}, "skipped_null_rowid": n - len(keep)}


def _list_items(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [id_key(x) for x in v if id_key(x) is not None]
    s = str(v).strip()
    if s.startswith("["):
        try:
            return _list_items(json.loads(s))
        except ValueError:
            pass
    return [id_key(x) for x in re.split(r"[\s,;|\[\]'\"]+", s) if id_key(x) is not None]


def read_events(paths):
    """Event JSONL (event_id, user_id, timestamp, displayed_items, clicked_item) from files / folders; cumulative
    snapshots deduplicated by event_id (first copy kept). Returns dict of lists (keys: text ids) + info."""
    files = []
    for p in paths:
        files += [p] if os.path.isfile(p) else _find(p, _with_canonical(p, FILES["events"], "feedback"))
    seen, ev, us, ts, disp, clk = set(), [], [], [], [], []
    cols, n_bad, n_dup = None, 0, 0
    for f in files:
        with open(f, encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    n_bad += 1
                    continue
                if not isinstance(r, dict):
                    n_bad += 1
                    continue
                if cols is None or any(v is not None and v not in r for v in cols.values()):
                    c = COLS["events"]
                    cols = {k: _pick(list(r), c[k]) for k in c}
                e = r.get(cols["event"]) if cols["event"] else None
                if e is not None:
                    if e in seen:
                        n_dup += 1
                        continue
                    seen.add(e)
                ev.append(e)
                us.append(id_key(r.get(cols["user"])) if cols["user"] else None)
                ts.append(r.get(cols["ts"]) if cols["ts"] else None)
                disp.append(_list_items(r.get(cols["displayed"])) if cols["displayed"] else [])
                clk.append(id_key(r.get(cols["clicked"])) if cols["clicked"] else None)
    info = {"files": files, "events": len(ev), "duplicates": n_dup, "bad_lines": n_bad, "cols": cols}
    return {"event": ev, "user": us, "t": to_seconds(ts), "displayed": disp, "clicked": clk}, info


# ------------------------------------------------------------------------------------------------- guard
class Guard:
    """The yield path: one item per rowid, never the same yielded rowid value twice, every item in the catalogue and
    valid at the row's time. emit() tries the ranked keys, then the precomputed fallback, then a scan in popularity
    order; only when NO catalogue item is valid at that time does it yield a (catalogue) item that is not valid."""

    def __init__(self, cat, seen=None):
        self.cat = cat
        self.seen = set(seen or ())
        self.n = {"model": 0, "next_best": 0, "fallback": 0, "rescan": 0, "none_valid": 0, "dup_skipped": 0}

    def emit(self, rowout, t, ranked, fb_ci, state):
        """O(1) per row (plus the ranked keys): state = Solver.state (pop order, per-row fallback, the sweep's edges
        T / best item per interval, the item used where nothing is valid)."""
        if rowout in self.seen:
            self.n["dup_skipped"] += 1
            return None
        ci = -1
        for j, key in enumerate(ranked or ()):
            c = self.cat.lookup(key)
            if self.cat.valid1(c, t):
                ci = c
                self.n["model" if j == 0 else "next_best"] += 1
                break
        if ci < 0 and self.cat.valid1(fb_ci, t):
            ci = fb_ci
            self.n["fallback"] += 1
        if ci < 0:                                 # the interval's best item (cached by the sweep), O(log edges)
            _, _, T, best, none_ci = state
            k = bisect.bisect_right(T, t) - 1
            b = best[k] if k >= 0 else -1
            if b >= 0 and self.cat.valid1(b, t):
                ci = b
                self.n["rescan"] += 1
            else:
                ci = none_ci                       # nothing valid at this time: a catalogue item, scores 0
                self.n["none_valid"] += 1
        item = self.cat.out[ci]
        assert item in self.cat.out_set
        self.seen.add(rowout)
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
        self.early = _T_IMPORT + float(s["early_s"])
        self.hook = _hook()
        self.mdir = model_dir()
        t = time.time()
        self.cat, _ = read_catalog(data_dir, s["id_output"])
        self.x = read_x_pred(data_dir, s["rowid_output"])
        log(f"catalog {self.cat.n} items, {self.cat.rows} rows -> {len(self.cat.w_item)} merged windows, ids as "
            f"{self.cat.kind}; x_pred {len(self.x['rowout'])} rows, rowids as {self.x['kind']} "
            f"({time.time() - t:.1f}s)")
        self.model_keys, self.k2d, self.d2c = [], {}, np.zeros(0, np.int64)
        if self.mdir:
            ip = os.path.join(self.mdir, "item_ids.json")
            if os.path.exists(ip):
                self.model_keys = json.load(open(ip))
                self.k2d = {k: i for i, k in enumerate(self.model_keys)}
                self.d2c = np.array([self.cat.lookup(k) for k in self.model_keys], np.int64)
                self.k2d_alias = {}
                for i, k in enumerate(self.model_keys):
                    self.k2d_alias.setdefault(id_key(k), i)
        self.appeal = None                                      # (n_model_items,) logit smoothed CTR, prior last
        try:
            ap = os.path.join(self.mdir, "item_ctr.json") if self.mdir else ""
            if float(self.s.get("appeal_alpha", 0) or 0) > 0 and ap and os.path.exists(ap):
                a = json.load(open(ap))
                v = np.asarray(a["logit"], np.float64)
                if len(v) != len(self.model_keys):
                    log(f"appeal: item_ctr.json has {len(v)} values for {len(self.model_keys)} items; off")
                elif not np.isfinite(v).all():
                    log("appeal: item_ctr.json has non-finite values; off")
                else:
                    self.appeal = np.append(v, float(a["prior_logit"]))
                    log(f"appeal: item CTR prior for {len(v)} items, alpha {self.s['appeal_alpha']}")
        except Exception as e:  # noqa: BLE001  (never block the model on the prior)
            log(f"appeal: off ({type(e).__name__}: {e})")
            self.appeal = None
        self.cold_rank = None                                   # model ids, best smoothed CTR first (in catalogue)
        try:
            ck = int(self.s.get("cold_k", 0) or 0)
            ap = os.path.join(self.mdir, "item_ctr.json") if self.mdir else ""
            if ck > 0 and ap and os.path.exists(ap):
                a = json.load(open(ap))
                clk, imp = np.asarray(a["clk"], np.float64), np.asarray(a["imp"], np.float64)
                if len(clk) == len(imp) == len(self.model_keys) and len(self.d2c) == len(clk):
                    pr = float(self.s.get("cold_prior", 300.0))
                    m = float(clk.sum() / max(imp.sum(), 1.0))
                    sc = np.where(self.d2c >= 0, (clk + pr * m) / (imp + pr), -1.0)
                    self.cold_rank = np.argsort(-sc, kind="stable")[: max(1000, 4 * ck)]
                    self.cold_rank = self.cold_rank[sc[self.cold_rank] >= 0]
                    log(f"cold: top-{ck} smoothed CTR (prior {pr:g}) for users with no history")
                else:
                    log("cold: item_ctr.json has no usable clk/imp; off")
        except Exception as e:  # noqa: BLE001
            log(f"cold: off ({type(e).__name__}: {e})")
            self.cold_rank = None
        self.hu = {}
        self.seen_users = set()                                 # every user in the events (cold_k: never-seen only)
        t = time.time()
        self._set_popularity(None)
        log(f"fallback for {len(self.state[1])} rows, {len(self.state[2])} window edges, "
            f"{int((self.state[1] < 0).sum())} rows at a time with no valid item ({time.time() - t:.2f}s)")

    # popularity: event clicks (recent window, then all), build-time popular.json, catalogue order
    def _set_popularity(self, evs):
        n = self.cat.n
        recent, total = np.zeros(n), np.zeros(n)
        if evs is not None and len(evs["clicked"]):
            ci = np.array([self.cat.lookup(k) for k in evs["clicked"]], np.int64)
            ts = evs["t"]
            ok = ci >= 0
            np.add.at(total, ci[ok], 1)
            fin = np.isfinite(ts) & ok
            if fin.any():
                rec = fin & (ts >= ts[fin].max() - float(self.s["recent_days"]) * 86400)
                np.add.at(recent, ci[rec], 1)
        build = np.full(n, 1e9)
        pp = os.path.join(self.mdir, "popular.json") if self.mdir else ""
        if pp and os.path.exists(pp):
            for r, k in enumerate(json.load(open(pp))):
                j = self.cat.lookup(k)
                if j >= 0:
                    build[j] = min(build[j], r)
        pop_ci = np.lexsort((np.arange(n), build, -total, -recent)).astype(np.int64)
        rank = np.empty(n, np.int64)
        rank[pop_ci] = np.arange(n)
        T, best = self.cat.first_valid_by_time(rank)
        k = np.searchsorted(T, self.x["t"], "right") - 1
        fb = np.where(k >= 0, best[np.clip(k, 0, max(len(best) - 1, 0))] if len(best) else -1, -1)
        self.state = (pop_ci, fb, T.tolist(), best.tolist(), int(pop_ci[0]))   # one atomic swap (worker refresh)

    def _histories(self, evs):
        """Per-user click arrays (dense model ids, seconds), for as-of histories."""
        hu = {}
        if not self.k2d:
            return hu
        ka = getattr(self, "k2d_alias", {})
        rows = [(u, self.k2d.get(c, ka.get(c, -1)), t) for u, c, t in zip(evs["user"], evs["clicked"],
                                                                         evs["t"].tolist())
                if c is not None and u is not None and t == t]
        rows = sorted((r for r in rows if r[1] >= 0), key=lambda r: (r[0], r[2]))
        a = 0
        for b in range(1, len(rows) + 1):
            if b == len(rows) or rows[b][0] != rows[a][0]:
                hu[rows[a][0]] = (np.array([r[1] for r in rows[a:b]], np.int64),
                                  np.array([r[2] for r in rows[a:b]], np.float64))
                a = b
        return hu

    def history(self, u, t):
        h = self.hu.get(u)
        if h is None:
            return []
        e = int(np.searchsorted(h[1], t, side="left"))         # clicks strictly before the row's time
        a = max(0, e - int(self.s["hist_len"]))
        return [(int(i), int(x), 1) for i, x in zip(h[0][a:e], h[1][a:e])]

    def _precompute_reoffer(self, evs):
        """reoffer_recent > 0: the re-offer pick for every x_pred row as a catalogue key, from the raw events with
        catalogue ids (no model needed), so the fallback paths re-offer too (model missing / late / failed: before
        this they gave the popular item). Same rule as score_rows: the last hist_len clicks strictly before the row's
        time; mode 1 = most recent valid; 2/4 = most-clicked valid, tie -> decayed count (tie_decay > 0) -> most
        recent. self.ro_key[r] = key or None. Never raises (any failure: self.ro_key = None, old behaviour)."""
        self.ro_key = None
        mode = int(self.s.get("reoffer_recent", 0) or 0)
        if mode <= 0:
            return
        try:
            t0 = time.time()
            dec, hl = float(self.s.get("tie_decay", 0) or 0), int(self.s["hist_len"])
            clk, evt = {}, {}
            for u, c, tt in zip(evs["user"], evs["clicked"], evs["t"].tolist()):
                if u is None or tt != tt:
                    continue
                evt.setdefault(u, []).append(tt)
                if c is not None:
                    ci = self.cat.lookup(c)
                    if ci >= 0:
                        clk.setdefault(u, []).append((tt, ci))
            for v in clk.values():
                v.sort()
            for v in evt.values():
                v.sort()
            keys, out, n = self.cat.keys, [None] * len(self.x["rowout"]), 0
            for r, (u, tt) in enumerate(zip(self.x["user"], self.x["t"].tolist())):
                h = clk.get(u)
                if not h:
                    continue
                e = bisect.bisect_left(h, (tt, -1))                # clicks strictly before the row's time
                h = h[max(0, e - hl):e]
                if not h:
                    continue
                if mode == 1:
                    order = [ci for _, ci in reversed(h)]
                else:
                    cnt, last, ds = {}, {}, {}
                    ev_u = evt.get(u, [])
                    nb = bisect.bisect_left(ev_u, tt)
                    for k, (ts, ci) in enumerate(h):
                        cnt[ci] = cnt.get(ci, 0) + 1
                        last[ci] = k
                        if dec > 0:
                            ds[ci] = ds.get(ci, 0.0) + dec ** max(0, nb - bisect.bisect_right(ev_u, ts))
                    order = sorted(cnt, key=lambda i: (cnt[i], ds.get(i, 0.0), last[i]), reverse=True)
                for ci in order:
                    if self.cat.valid1(ci, tt):
                        out[r] = keys[ci]
                        n += 1
                        break
            if (self.s.get("warm_rule") or self.s.get("new_user_item")) and mode >= 2:
                out = self._r3_rules(evs, out)
            self.ro_key = out
            log(f"reoffer precompute: mode {mode}, tie_decay {dec:g}: {n} of {len(out)} rows have a valid past click "
                f"({time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            self.ro_key = None
            log(f"!! reoffer precompute failed ({type(e).__name__}: {e}); model path only, as before")

    def _r3_rules(self, evs, out):
        """Round-3 rules (round-2 labels, #123 / #133), both off by default; returns a new catalogue-keyed pick list.
        warm_rule 'ratio'     : among the user's past clicks valid at the row time, maximise (c + warm_a) / (s + warm_b)
                                (c = the user's clicks on the item, s = the user's events that displayed it, both before
                                the row time); tie -> more clicks -> most recent click.
                  'missdecay' : maximise (c - warm_m * (s - c)) / (1 + warm_d * since), since = displays of the item after
                                its last click; tie -> most recent click.
        new_user_item 'prev_round': users with NO event at all get the most-clicked item of the last nu_window_days of
                                feedback (the previous round) that is valid at the row time, falling back down that ranking.
        Rows the rules don't cover keep the existing pick. Any exception -> the existing picks (logged with !!)."""
        try:
            t0 = time.time()
            wr = str(self.s.get("warm_rule") or "")
            a, b = float(self.s.get("warm_a", 1.0)), float(self.s.get("warm_b", 14.0))
            m_, d_ = float(self.s.get("warm_m", 0.1)), float(self.s.get("warm_d", 0.1))
            guard = float(self.s.get("warm_guard", 0.0) or 0.0)
            eh = float(self.s.get("warm_early_h", 0.0) or 0.0)
            em, ed = float(self.s.get("warm_early_m", m_)), float(self.s.get("warm_early_d", d_))
            xt = self.x["t"].tolist()
            t_early = (min(xt) + eh * 3600.0) if (eh > 0 and xt) else None
            lk = self.cat.lookup
            ev_u = {}
            for u, tt, disp, c in zip(evs["user"], evs["t"].tolist(), evs["displayed"], evs["clicked"]):
                if u is None or tt != tt:
                    continue
                ds = []
                for k in dict.fromkeys(disp or ()):
                    ci = lk(k)
                    if ci >= 0:
                        ds.append(ci)
                cc = lk(c) if c is not None else -1
                if cc >= 0 and cc not in ds:
                    ds.append(cc)
                ev_u.setdefault(u, []).append((tt, ds, cc))
            rows_u = {}
            for r, (u, tt) in enumerate(zip(self.x["user"], self.x["t"].tolist())):
                rows_u.setdefault(u, []).append((tt, r))
            new, n_w, n_new = list(out), 0, 0
            keys = self.cat.keys
            if wr == "last":
                for u, R in rows_u.items():
                    E = ev_u.get(u)
                    if not E:
                        continue
                    E.sort(key=lambda e: e[0])
                    R.sort()
                    lastc, j = {}, 0
                    for tt, r in R:
                        while j < len(E) and E[j][0] < tt:          # events strictly before the row time
                            if E[j][2] >= 0:
                                lastc[E[j][2]] = j
                            j += 1
                        best, bj = None, -1
                        for ci, k in lastc.items():
                            if k > bj and self.cat.valid1(ci, tt):
                                best, bj = ci, k
                        if best is not None:
                            if new[r] != keys[best]:
                                n_w += 1
                            new[r] = keys[best]
            if wr in ("ratio", "missdecay"):
                for u, R in rows_u.items():
                    E = ev_u.get(u)
                    if not E:
                        continue
                    E.sort(key=lambda e: e[0])
                    R.sort()
                    cnt, shw, lastc, since, j = {}, {}, {}, {}, 0
                    for tt, r in R:
                        mm, dd = (em, ed) if (t_early is not None and tt < t_early) else (m_, d_)
                        while j < len(E) and E[j][0] < tt:          # events strictly before the row time
                            _, ds, cc = E[j]
                            for ci in ds:
                                shw[ci] = shw.get(ci, 0) + 1
                                if ci in lastc and ci != cc:
                                    since[ci] = since.get(ci, 0) + 1
                            if cc >= 0:
                                cnt[cc] = cnt.get(cc, 0) + 1
                                lastc[cc] = j
                                since[cc] = 0
                            j += 1
                        best, bs = None, None
                        for ci, c in cnt.items():
                            if not self.cat.valid1(ci, tt):
                                continue
                            s_ = shw.get(ci, c)
                            if wr == "ratio":
                                sc = ((c + a) / (s_ + b), c, lastc[ci])
                            else:
                                num = c - mm * (s_ - c)          # shootout rule B: numerator alone when <= 0
                                sc = ((num / (1.0 + dd * since.get(ci, 0))) if num > 0 else num, lastc[ci])
                            if bs is None or sc > bs:
                                best, bs = ci, sc
                        if best is not None and guard > 0 and out[r] is not None:
                            cm = lk(out[r])                       # warm_guard: keep the mode-2 pick unless clearly beaten
                            if cm >= 0 and cm in cnt and cm != best:
                                c0 = cnt[cm]; s0 = shw.get(cm, c0)
                                if wr == "ratio":
                                    sm = (c0 + a) / (s0 + b)
                                else:
                                    n0 = c0 - mm * (s0 - c0)
                                    sm = (n0 / (1.0 + dd * since.get(cm, 0))) if n0 > 0 else n0
                                if bs[0] - sm <= guard:
                                    best = None
                        if best is not None:
                            if new[r] != keys[best]:
                                n_w += 1
                            new[r] = keys[best]
            if str(self.s.get("new_user_item") or "") == "prev_round":
                tmax = max((e[0] for E in ev_u.values() for e in E), default=None)
                if tmax is not None:
                    lo = tmax - float(self.s.get("nu_window_days", 5.0)) * 86400.0
                    pc = {}
                    for E in ev_u.values():
                        for tt, _, cc in E:
                            if cc >= 0 and tt >= lo:
                                pc[cc] = pc.get(cc, 0) + 1
                    rank = sorted(pc, key=lambda i: pc[i], reverse=True)[:50]
                    for u, R in rows_u.items():
                        if u is None or u in ev_u:
                            continue                                  # only (known-id) users with no event at all
                        for tt, r in R:
                            for ci in rank:
                                if self.cat.valid1(ci, tt):
                                    new[r] = keys[ci]
                                    n_new += 1
                                    break
                    log(f"r3 new_user_item: top previous-round items {[keys[i] for i in rank[:3]]} "
                        f"(clicks {[pc[i] for i in rank[:3]]}); {n_new} new-user rows")
            log(f"r3 rules: warm_rule '{wr}' changed {n_w} rows, new_user_item rows {n_new} ({time.time() - t0:.1f}s)")
            self.n_r3 = (n_w, n_new)
            return new
        except Exception as e:  # noqa: BLE001
            log(f"!! r3 rules failed ({type(e).__name__}: {e}); round-2 picks kept")
            return out

    def _ro_ranked(self, r):
        """Fallback paths: [re-offer key] for x_pred row r, else None (the Guard re-checks catalogue + validity)."""
        ro = getattr(self, "ro_key", None)
        if ro is None or r >= len(ro) or ro[r] is None:
            return None
        self.n_reoffer_fb = getattr(self, "n_reoffer_fb", 0) + 1
        return [ro[r]]

    def _work(self, box):
        """Worker: events -> popularity + histories, then the model. Never raises."""
        try:
            if self.hook is not None and getattr(self.hook, "EVENTS_DELAY_S", 0):
                time.sleep(self.hook.EVENTS_DELAY_S)
            t = time.time()
            evs, info = read_events([self.data_dir])
            log(f"events: {info['events']} ({info['duplicates']} duplicate event_ids dropped, {info['bad_lines']} "
                f"bad lines) from {[os.path.basename(f) for f in info['files']]} cols {info['cols']} "
                f"({time.time() - t:.1f}s)")
            if info["events"]:
                self._set_popularity(evs)
                self.hu = self._histories(evs)
                self.seen_users = {u for u in evs["user"] if u is not None}
                if self.s.get("alt_hits"):
                    hs_ = set(self.s["alt_hits"])
                    shown = {}
                    for u_, d_ in zip(evs["user"], evs["displayed"]):
                        if u_ is not None:
                            for it_ in d_ or ():
                                if it_ in hs_:
                                    shown.setdefault(u_, set()).add(it_)
                    self.hit_shown = shown                      # user -> alt_hits items they were already shown
                self._precompute_reoffer(evs)
        except Exception as e:  # noqa: BLE001
            log(f"events unusable ({type(e).__name__}: {e}); cold start, build-time popularity")
        if int(self.s.get("reoffer_recent", 0) or 0) >= 4:
            self._bestresp(info.get("files") if "info" in locals() and info else None)
        try:
            t = time.time()
            if self.hook is not None and getattr(self.hook, "LOAD_DELAY_S", 0):
                time.sleep(self.hook.LOAD_DELAY_S)
            if not self.mdir:
                raise FileNotFoundError("no model_meta.json next to solution.py, in a sub-folder or one level up")
            if self.mdir not in sys.path:
                sys.path.insert(0, self.mdir)
            import venue_offer as vo
            box["model"] = vo.load_native(self.mdir)
            log(f"model loaded in {time.time() - t:.1f}s ({box['model'].n_items} items) from {self.mdir}")
        except BaseException as e:  # noqa: BLE001  (ImportError: lightgbm / offer missing)
            box["err"] = f"{type(e).__name__}: {e}"

    def _bestresp(self, files):
        """reoffer_recent 4: best response to the predicted pooled slate (bestresp.py next to this file). Fills
        self.br = {rowid text: item key} for warm rows. Any failure -> log, self.br = {} (mode 2 then applies)."""
        self.br = {}
        try:
            t0 = time.time()
            if HERE not in sys.path:
                sys.path.insert(0, HERE)
            import bestresp
            seen, fb = set(), []
            for f in files or []:
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            e = json.loads(line)
                        except ValueError:
                            continue
                        k = e.get("event_id")
                        if k in seen:
                            continue
                        seen.add(k)
                        if e.get("user_id") is not None and e.get("timestamp") is not None:
                            e["displayed_items"] = list(e.get("displayed_items") or [])
                            fb.append(e)
            op = os.path.join(HERE, "own_prev.json")
            own = json.load(open(op)) if os.path.exists(op) else None
            cv = {}
            with open(self.cat_file if getattr(self, "cat_file", None) else os.path.join(self.data_dir, "catalog.csv"),
                      newline="", encoding="utf-8-sig") as fh:
                rd = csv.DictReader(fh)
                for row in rd:
                    try:
                        a = float(row.get("valid_from") or "-inf")
                        b = row.get("valid_to")
                        b = float(b) if b not in (None, "", "null", "NaN", "nan") else float("inf")
                        cv[row["itemID"]] = (a, b)
                    except (ValueError, KeyError):
                        continue
            xp = list(zip(self.x["rowout"], self.x["user"], self.x["t"].tolist()))
            self.br = bestresp.pick(fb, cv, xp, mode=str(self.s.get("br_mode", "model")),
                                    delta=float(self.s.get("br_delta", 0.10)), own_prev=own,
                                    tie_decay=float(self.s.get("tie_decay", 0) or 0),
                                    rival_thr=float(self.s.get("br_rival_thr", 0.5))) or {}
            log(f"bestresp: {len(self.br)} warm rows picked from {len(fb)} events, own_prev "
                f"{'yes' if own else 'NO'} ({time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            self.br = {}
            log(f"!! bestresp failed ({type(e).__name__}: {e}); reoffer mode 2 instead")

    def score_rows(self, m, idx):
        """Ranked candidate keys (best first, valid at the row's time only) for rows idx; [] = use the fallback."""
        t = self.x["t"][idx]
        users = [self.x["user"][i] for i in idx]
        hs = [self.history(u, tt) for u, tt in zip(users, t)]
        cand = m.candidates(hs, int(self.s["k_model"]))
        kp = int(self.s["k_pop"])
        if kp and len(self.d2c):                           # popular items valid now, known to the model
            top = self.state[0][: int(self.s["top_m"])]
            c2d = np.full(self.cat.n, -1, np.int64)
            c2d[self.d2c[self.d2c >= 0]] = np.flatnonzero(self.d2c >= 0)
            td = c2d[top]
            V = self.cat.valid(top[None, :], t[:, None]) & (td >= 0)[None, :]
            o = np.argsort(~V, axis=1, kind="stable")[:, :kp]
            cand = np.hstack([cand, np.where(np.take_along_axis(V, o, 1), td[o], -1)])
        p = np.asarray(m.score(hs, cand), np.float64)
        if self.appeal is not None:                          # rank only: logit(p) + alpha * logit(item CTR)
            pc = np.clip(p, 1e-6, 1 - 1e-6)
            na = len(self.appeal) - 1
            z = np.log(pc / (1 - pc)) + float(self.s["appeal_alpha"]) * self.appeal[np.where((cand >= 0) & (cand < na), cand, na)]
            p = np.where(np.isfinite(p), z, -np.inf)          # keep score()'s "-inf = unscorable" marker
        inr = (cand >= 0) & (cand < len(self.d2c))
        ci = np.where(inr, self.d2c[np.where(inr, cand, 0)], -1) if len(self.d2c) else np.full(cand.shape, -1)
        valid = self.cat.valid(ci, t[:, None])
        if self.hook is not None and hasattr(self.hook, "scores"):
            p = self.hook.scores(p, valid)
        p = np.where(valid & np.isfinite(p), p, -np.inf)       # greedy lane A over VALID candidates only
        o = np.argsort(-p, axis=1, kind="stable")[:, :3]
        out = [[self.model_keys[cand[r, j]] for j in o[r] if np.isfinite(p[r, j])] for r in range(len(idx))]
        if int(self.s.get("reoffer_recent", 0) or 0) > 0:
            # #90 (round-1 labels): the winner was the user's own past click on 61.8 % of clicked pooled slates; the
            # rule "most recent past click valid at the row's time" scored 38.8 vs lane A's 24.9. Put that item first;
            # rows without one keep lane A. hs[r] = clicks strictly before the row's time, oldest first.
            # Mode 1 = most recent valid past click. Mode 2 = the user's MOST-CLICKED valid item, tie -> most recent
            # click (round-1 labels, emulated round 2 with 4 days of round-1 history: +9.4 (SE 0.6) lower bound over
            # mode 1; click count dominates: on-slate win 18 % at 1 click, 50 % at 3, 74 % at 5+).
            mode = int(self.s.get("reoffer_recent", 0) or 0)
            n_ro = 0
            for r in range(len(idx)):
                best, best_key = None, None
                cnt, last = {}, {}
                for k, (it, _, _) in enumerate(hs[r]):
                    cnt[it] = cnt.get(it, 0) + 1
                    last[it] = k
                order = sorted(cnt, key=lambda i: (cnt[i], last[i]), reverse=True) if mode >= 2 else \
                    [it for it, _, _ in reversed(hs[r])]
                for it in order:
                    if 0 <= it < len(self.d2c) and it < len(self.model_keys):
                        c = int(self.d2c[it])
                        if c >= 0 and self.cat.valid1(c, float(t[r])):
                            best = self.model_keys[it]
                            break
                ro = getattr(self, "ro_key", None)
                if ro is not None and ro[idx[r]] is not None:  # catalogue-keyed pick (same rule; tie_decay if set)
                    best = ro[idx[r]]
                if mode >= 4 and getattr(self, "br", None):
                    b = self.br.get(self.x["rowout"][idx[r]])
                    if b is not None and b != best:      # Guard re-checks catalogue + validity; mode-2 pick stays 2nd
                        head = [b] + ([best] if best is not None else [])
                        out[r] = head + [k for k in out[r] if k not in head]
                        n_ro += 1
                        continue
                if best is not None:
                    out[r] = [best] + [k for k in out[r] if k != best]
                    n_ro += 1
            self.n_reoffer = getattr(self, "n_reoffer", 0) + n_ro
        if self.cold_rank is not None and len(self.cold_rank):
            import zlib
            ck = int(self.s["cold_k"])
            su = self.seen_users                             # never-seen users only (COLD_R2.md); no events -> off
            cold = [r for r in range(len(idx)) if su and users[r] not in su] if su else []
            if cold:
                ci = self.d2c[self.cold_rank]
                V = self.cat.valid(np.broadcast_to(ci, (len(cold), len(ci))), t[cold][:, None])
                for j, r in enumerate(cold):
                    ok = self.cold_rank[V[j]][:ck]
                    if len(ok):
                        pick = self.model_keys[int(ok[zlib.crc32(str(users[r]).encode()) % len(ok)])]
                        out[r] = [pick] + [k for k in out[r] if k != pick]
        alt = list(self.s.get("alt_hits") or [])
        if alt and getattr(self, "hit_shown", None) is not None:
            n_alt = 0
            for r in range(len(idx)):
                if not out[r] or out[r][0] not in alt:
                    continue
                u, tt = users[r], float(t[r])
                if out[r][0] not in self.hit_shown.get(u, ()):
                    continue                                   # pick is a hit the user has NOT seen: keep it
                has_valid = False                              # only rows with no valid past click
                for it, _, _ in hs[r]:
                    if 0 <= it < len(self.d2c) and int(self.d2c[it]) >= 0 and self.cat.valid1(int(self.d2c[it]), tt):
                        has_valid = True
                        break
                if has_valid:
                    continue
                for h in alt:
                    if h in self.hit_shown.get(u, ()):
                        continue
                    c = self.cat.lookup(h)
                    if c >= 0 and self.cat.valid1(c, tt):
                        out[r] = [h] + [k for k in out[r] if k != h]
                        n_alt += 1
                        break
            self.n_alt = getattr(self, "n_alt", 0) + n_alt
        if self.hook is not None and hasattr(self.hook, "ranked"):
            out = self.hook.ranked(out, self, idx)
        return out

    def run(self, batch_size):
        """Never raises after the first yield: any error -> log, then the fallback for every row not yet yielded."""
        self.yielded = set()
        try:
            for b in self._run(batch_size):
                self.yielded.update(r for r, _ in b)
                yield b
        except Exception as e:  # noqa: BLE001
            import traceback
            log(f"!! {type(e).__name__}: {e} after {len(self.yielded)} yielded rows; fallback for the rest\n"
                + traceback.format_exc()[-1500:])
            yield from self._rescue(batch_size)

    def _rescue(self, batch_size):
        guard = Guard(self.cat, self.yielded)
        t, rowout, pending, n_fail = self.x["t"], self.x["rowout"], [], 0
        for r in range(len(rowout)):
            try:
                st = self.state
                item = guard.emit(rowout[r], t[r], self._ro_ranked(r), int(st[1][r]), st)
                if item is not None:
                    pending.append((rowout[r], item))
            except Exception:  # noqa: BLE001
                n_fail += 1
            if len(pending) >= batch_size:
                yield pending
                pending = []
        if pending:
            yield pending
        log(f"rescue done: {len(guard.seen)} rows covered, {n_fail} rows failed, picks {guard.n}")

    def _run(self, batch_size):
        n = len(self.x["rowout"])
        t, rowout = self.x["t"], self.x["rowout"]
        guard = Guard(self.cat)
        done = np.zeros(n, bool)
        pending = []

        def emit(rows, ranked=None):
            nonlocal pending
            st = self.state
            if self.hook is not None and hasattr(self.hook, "emit_fail") and self.hook.emit_fail(len(guard.seen)):
                raise RuntimeError("test hook: emit failure")
            for j, r in enumerate(rows):
                item = guard.emit(rowout[r], t[r], ranked[j] if ranked else self._ro_ranked(r), int(st[1][r]), st)
                done[r] = True
                if item is not None:
                    pending.append((rowout[r], item))

        box = {}
        worker = threading.Thread(target=self._work, args=(box,), daemon=True)
        worker.start()
        tail = n                                              # early fallback batches come from the end
        while worker.is_alive():
            now = time.time()
            if now >= self.deadline:
                log("deadline while events / model were loading: fallback for everything left")
                break
            if now < self.early:
                worker.join(timeout=min(0.5, self.early - now))
                continue
            if tail == 0:
                worker.join(timeout=0.5)
                continue
            a = max(0, tail - batch_size)
            emit(range(a, tail))
            tail = a
            if pending:
                yield pending
                pending = []
            worker.join(timeout=float(self.s["early_every_s"]))
        if tail < n:
            log(f"{n - tail} rows yielded with the fallback while events / model were loading")
        model = box.get("model") if not worker.is_alive() else None
        if not worker.is_alive() and "err" in box:
            log(f"MODEL UNAVAILABLE ({box['err']}); fallback for every row")
        rest = np.flatnonzero(~done)
        hu = self.hu                                # snapshot: the worker may still rebind self.hu
        warm = np.array([(hu.get(u) is not None and hu[u][1][0] < tt) for u, tt in
                         zip([self.x["user"][i] for i in rest], t[rest])], bool) if len(rest) else np.zeros(0, bool)
        order = np.r_[rest[warm], rest[~warm]]     # warm users first: the model gains most there
        log(f"rows left {len(order)} (warm {int(warm.sum())}); deadline in {self.deadline - time.time():.0f}s")
        per_row, pos, n_model_rows, model_ok = None, 0, 0, model is not None
        chunk0 = min(256, int(self.s["model_chunk"]))
        while pos < len(order):
            left = self.deadline - time.time()
            size = chunk0 if per_row is None else int(self.s["model_chunk"])
            if per_row:
                size = max(64, min(size, int((left - 5.0) / (1.5 * per_row))))
            idx = order[pos:pos + size]
            ranked = None
            need = (per_row or 0) * len(idx) * 1.5
            if model_ok and left > max(need, 5.0):
                ranked, err, dt = self._timed(model, idx, left)
                if ranked is None:
                    log(f"model stopped: {err}; fallback for the remaining {len(order) - pos} rows")
                    model_ok = False
                else:
                    pr = dt / max(len(idx), 1)
                    per_row = pr if per_row is None else max(per_row, pr)
                    n_model_rows += len(idx)
            elif model_ok:
                log(f"deadline: fallback for the remaining {len(order) - pos} rows ({left:.1f}s left)")
                model_ok = False
            for b0 in range(0, len(idx), batch_size):
                emit(idx[b0:b0 + batch_size], ranked[b0:b0 + batch_size] if ranked else None)
                while len(pending) >= batch_size:
                    yield pending[:batch_size]
                    pending = pending[batch_size:]
            pos += len(idx)
        if pending:
            yield pending
        self.stats = dict(guard.n, rows=len(guard.seen), model_rows=n_model_rows)
        log(f"done: {len(guard.seen)} rows, model-scored {n_model_rows}, picks {guard.n}"
            + (f", reoffer_recent rows {getattr(self, 'n_reoffer', 0)} (model path) + "
               f"{getattr(self, 'n_reoffer_fb', 0)} (fallback path)" if int(self.s.get("reoffer_recent", 0) or 0) else "")
            + (f", alt_hits rows {getattr(self, 'n_alt', 0)}" if self.s.get("alt_hits") else ""))

    def _timed(self, model, idx, left):
        """Score in a worker thread; give up (keep the fallback) if it would run past the deadline."""
        box = {}

        def work():
            try:
                if self.hook is not None and getattr(self.hook, "BATCH_DELAY_S", 0):
                    time.sleep(self.hook.BATCH_DELAY_S)
                box["r"] = self.score_rows(model, idx)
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
    try:
        solver = Solver(data_dir, s)
    except Exception as e:  # noqa: BLE001  (no / empty catalogue, no x_pred): nothing valid can be yielded
        log(f"!! CANNOT START ({type(e).__name__}: {e}): yielding nothing")
        return
    yield from solver.run(int(batch_size))
