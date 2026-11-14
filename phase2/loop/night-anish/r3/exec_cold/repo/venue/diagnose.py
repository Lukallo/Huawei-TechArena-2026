#!/usr/bin/env python3
"""venue/diagnose.py: the round-1 diagnostic (ADVISORY ONLY): released responses -> POLICY: mask + CANDIDATE lines.

  python venue/diagnose.py RESPONSES [--offers OURS.csv ...] [--model SUBDIR] [--requests P ...] [--data DIR]
                           [--self NAME] [--map venue_col=canonical ...] [--json OUT.json] [--refit-out DIR]
                           [--boot B] [--seed S]
  (or: bash venue/run.sh diagnose RESPONSES [same options])

Prints a one-screen report and writes the full numbers as JSON. Target: < 2 min at 100k responses on 2 threads.
Needs numpy; polars (or pandas) only to read parquet; --model also needs lightgbm AND scipy (phase2/offer/offer.py
imports scipy.sparse). Refit: on <= 50k user-sampled rows, --no-refit skips it.

INPUT: the adapter (`adapt()`, `load_responses()`). One row per (request, agent offer). Canonical columns:
  required  user_id      int     the listener
            item_id      int     the item THIS row's agent offered (dense ids as in history.parquet)
            response     0/1     1 = the user took this agent's offer (credited). Strings play/replay/click/accept
                                 map to 1; skip/none/ignore/reject to 0 (a typed event column also goes here).
  optional  request_id   str     one user-step (default: round + user_id)
            round        int     (default 1)
            agent        str     who offered (absent = every row is ours). Ours is 'self' or --self NAME.
            chosen_item  int     the item the user picked (-1 = nothing; null = not released)
            reward       float   credit actually given to this agent (e.g. 0.5 on a split)
            position     int     display position of this agent's offer (0 = first)
            latency      float   this agent's response time (faster-wins hypothesis)
            p            float   OUR predicted P(pick) of this offer (a probability or any monotone score)
            segment      str     any user segment the venue gives
            value        float   item value, if items carry values (switch rule c)
  Only columns whose name IS a canonical name (any case) are used; every other venue column needs an explicit
  `--map their_name=canonical` (repeatable). Nothing is guessed: `score`, `rank`, `chosen` ... are NOT taken as
  p / position / response. The final mapping is printed at the top of the report (COLUMNS line).
  Ids: numbers, or strings (factorised; item_id and chosen_item share one map). chosen_item null = not released;
  'none' / '' / -1 = no pick. Duplicate (request, agent, item) rows are dropped. Several rows per request without an
  `agent` column is refused (we could not tell our offer from a rival's). Files: parquet / csv / tsv / jsonl (utf-8,
  BOM ok); a file, a glob or a folder (recursive, hidden folders skipped; our `released/us/` works as is).
  Our harness (phase2/market) feedback parquet is read directly: release='own' (only 'self' rows, chosen_item null)
  and release='all' (every agent's rows, chosen_item set).
  --offers OURS.csv: our submitted lines user_id,item_id[,propensity,tag][,p] (joined on user_id, item_id) to get p.
  --model SUBDIR:    a venue bundle (native model_* files; run.sh r2/policy/calibrate) or a .pkl: lane A scores of every
                     offered item, given the request histories (--requests). Also enables the refit (--refit-out).
  --requests P:      requests.jsonl of the released rounds (file, glob or folder searched recursively for
                     *requests*.jsonl): request_id/user_id -> history_item_ids (re-offer family, segments, lane A).
  --data DIR:        folder with history.parquet (popularity family; else popularity is counted out-of-fold).

OUTPUT sections (numbered as in the brief):
  1 no-pick rate overall / per segment       2 user model: smooth (U1 MNL) vs step (U2 argmax / U3 uniform)
  3 position effect (U4)                    4 collisions + which collision rule is consistent
  5 which model family predicts the simulator's picks (+ lane A refit on them)
  6 noise floor (bootstrap SE per round)    7 POLICY: mask (DEFAULT) + its do:, CANDIDATE ... (decide by hand)
                                              lines with CHECK lines, then WORLD and why (printed FIRST, above 1-6)
Every number is computed from the released rows; nothing is assumed beyond the schema above.
POLICY: ADVISORY ONLY. The POLICY line is always `mask` (laneA_mask), exploration 0 %. Possible switches are printed
as `CANDIDATE ... (decide by hand)` lines with CHECK lines that need outside knowledge (rules sheet, data dictionary):
mnlclone (nobody-credited collisions or one twin rival), r1 --fast (faster wins AND our collision rate >= 0.5; never r0),
--value-col (only if the scoring rule pays item values). Five review rounds found wrong automatic switches, hence this.
The user model (section 2) and the best model family (section 5) are informational and never change the policy.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
T0 = time.time()

CANONICAL = ["request_id", "user_id", "round", "agent", "item_id", "response", "chosen_item", "reward", "position",
             "latency", "p", "segment", "value"]
# NOT applied automatically (review item 4: ambiguous names such as score / rank / chosen silently changed the
# meaning). Only used to suggest a --map in the error / report.
HINTS = {
    "request_id": ["req_id", "request", "impression_id", "query_id", "session_id", "step_id"],
    "user_id": ["user", "uid", "listener_id", "listener", "customer_id"],
    "agent": ["agent_id", "team", "team_id", "team_name", "offerer", "source", "player"],
    "item_id": ["item", "offer", "offered_item", "offer_item", "track_id", "song_id", "content_id"],
    "response": ["clicked", "click", "picked", "chosen", "accepted", "label", "win", "won", "event", "event_type",
                 "outcome"],
    "chosen_item": ["selected_item", "picked_item", "choice", "chosen_item_id"],
    "reward": ["credit", "points", "payoff"],
    "position": ["pos", "slot", "display_position"],
    "latency": ["latency_ms", "response_time", "response_time_ms", "elapsed_ms"],
    "p": ["pred", "prediction", "p_pick", "p_click"],
    "value": ["item_value", "price", "revenue"],
}
POS_WORDS = {"1", "true", "yes", "play", "played", "replay", "replayed", "click", "clicked", "accept", "accepted",
             "pick", "picked", "chosen", "win", "won", "like", "liked", "complete", "completed"}
NEG_WORDS = {"0", "false", "no", "skip", "skipped", "ignore", "ignored", "reject", "rejected", "not_chosen",
             "notchosen", "not chosen", "none", "pass", "passed", "lost", "lose", "declined", "no_pick", "nopick"}
EXTRA_WORDS = {"pos": set(), "neg": set()}     # --pos-words / --neg-words
NOPICK_WORDS = {"", "none", "null", "nan", "-1", "no", "nothing", "no_choice", "nochoice", "na", "n/a"}
KEEP_MSG = "→ KEEP the current policy (`mask`); paste this to the laptop AI."
COLUMN_MAP = {}          # final venue column -> canonical (printed at the top of the report)
LOADED_FILES = []        # absolute paths of the response files actually read
SCHEMA_WARN = []         # warnings about files that differ in columns


def log(msg):
    print(f"[diagnose {time.time() - T0:5.1f}s] {msg}", file=sys.stderr, flush=True)


# ====================================================================================== reading
def _files(spec, exts=(".parquet", ".csv", ".tsv", ".jsonl", ".json"), name_has=None):
    """Files under spec (file / glob / folder, recursive). Never descends into hidden folders (.hidden/, .git/ ...)
    and never follows symlinked folders."""
    out = []
    for s in (spec if isinstance(spec, (list, tuple)) else [spec]):
        if os.path.isdir(s):
            for r, ds, fs in os.walk(s):
                ds[:] = [d for d in ds if not d.startswith(".")]
                out += [os.path.join(r, f) for f in fs if f.endswith(exts) and (name_has is None or name_has in f)
                        and not f.startswith(".")]
        else:
            out += [f for f in glob.glob(s) if f.endswith(exts)] or ([s] if os.path.isfile(s) else [])
    return sorted(set(out))


# ------------------------------------------------------------------ path guard (run.sh passes --guard)
_GUARD = {"on": False, "allow": [], "write": [], "write_dirs": [], "code": []}


def _real(p):
    return os.path.realpath(os.path.abspath(os.fsdecode(p) if isinstance(p, bytes) else p))


def _under(p, roots):
    return any(p == a or p.startswith(a.rstrip(os.sep) + os.sep) for a in roots)


def _allowed(path):
    if not _GUARD["on"] or isinstance(path, int):
        return True
    return _under(_real(path), _GUARD["allow"])


def _write_ok(path):
    p = _real(path)
    if p in _GUARD["write"] or _under(p, _GUARD["write_dirs"]) or _under(p, ["/dev"]):
        return True
    return "__pycache__" in p and _under(p, _GUARD["code"])     # Python's own .pyc cache next to the code


def check_path(path):
    """Explicit check for readers that bypass Python's audit hooks (polars / LightGBM native code)."""
    if not _allowed(path):
        raise SystemExit(f"diagnose guard: refusing to read {path!r}: outside the paths given on the command line")


def _expand(s):
    """A file / folder / glob argument -> the explicit paths it may read (globs expanded BEFORE guarding)."""
    if any(ch in s for ch in "*?["):
        return sorted(glob.glob(s))
    return [s]


def install_guard(a, out_json):
    """Python audit hook (as venue/check.py's) on open / listdir / scandir. READ: only the paths given (responses,
    --offers, --requests, --data, --model, --sasrec; globs expanded to their files first), the code this script
    imports (venue/, phase2/offer, phase2/sasrec, toolkit/), Python's own install and system folders (/usr /proc /dev
    /etc /sys). WRITE: only the --json file itself and the --refit-out folder; never read from them (review 7: the
    output folder is often $HOME/venue_work/logs, and allowing it to be read opened far more than intended).
    Native readers (polars, LightGBM) are checked explicitly with check_path()."""
    import sysconfig
    roots = []
    resp = a.responses if isinstance(a.responses, list) else [a.responses]
    for s in resp + a.offers + a.requests + [a.data, a.model, a.sasrec]:
        if s:
            roots += _expand(s)
    code = [os.path.join(REPO, d) for d in ("venue", "toolkit", os.path.join("phase2", "offer"),
                                            os.path.join("phase2", "sasrec"))]
    roots += code
    roots += [sysconfig.get_paths().get(k, "") for k in ("stdlib", "platstdlib", "purelib", "platlib")]
    roots += [p for p in sys.path if p and "-packages" in p]
    roots += [sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, "/usr", "/proc", "/dev", "/etc",
              "/sys"]
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    if a.refit_out:
        os.makedirs(a.refit_out, exist_ok=True)
    _GUARD.update(allow=sorted({_real(p) for p in roots if p}), write=[_real(out_json)],
                  write_dirs=[_real(a.refit_out)] if a.refit_out else [], code=[_real(p) for p in code], on=True)
    list_only = {_real(REPO), _real(os.path.join(REPO, "phase2"))}     # importlib lists these to find packages

    def hook(event, args):
        if event not in ("open", "os.listdir", "os.scandir") or not args or args[0] is None or \
                isinstance(args[0], int):
            return
        if event != "open":
            if _real(args[0]) in list_only or _allowed(args[0]):
                return
            raise PermissionError(f"diagnose guard: listing outside the given paths: {event} {args[0]!r}")
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
            (mode is None and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND)))
        if writing:
            if _write_ok(args[0]):
                return
            raise PermissionError(f"diagnose guard: write outside --json / --refit-out: {args[0]!r}")
        if _allowed(args[0]):
            return
        raise PermissionError(f"diagnose guard: read outside the given paths: {args[0]!r}")

    sys.addaudithook(hook)
    log(f"guard on: {len(_GUARD['allow'])} readable roots, writes only to {out_json}"
        f"{' and ' + a.refit_out if a.refit_out else ''}")


def load_model(path):
    """Lane A model: a venue bundle folder with native files (venue_offer.load_native, format venue-native-2:
    model_meta.json, model_state.npz, model_gbdt_<k>.txt/.json/.cbm per booster), or a .pkl (training checkpoint)."""
    sys.path[:0] = [REPO, os.path.join(REPO, "phase2", "offer"), os.path.join(HERE, "agents")]
    import offer
    if path.endswith(".pkl") or (os.path.isdir(path) and not os.path.exists(os.path.join(path, "model_meta.json"))
                                 and os.path.exists(os.path.join(path, "model.pkl"))):
        mp = path if path.endswith(".pkl") else os.path.join(path, "model.pkl")
        check_path(mp)
        return offer.OfferModel.load(mp)
    import venue_offer as vo
    if not os.path.exists(os.path.join(path, "model_meta.json")):
        raise SystemExit(f"--model {path}: no model_meta.json (native bundle) and no model.pkl")
    # booster files are read by native code (LightGBM / XGBoost / CatBoost): checked explicitly under --guard
    for f in list(vo.NATIVE_FILES) + sorted(x for x in os.listdir(path) if x.startswith("model_gbdt")):
        check_path(os.path.join(path, f))
    try:
        return vo.load_native(path)
    except ValueError as e:      # e.g. an older bundle format: say so instead of a traceback
        raise SystemExit(f"--model {path}: {e}")


def _read_table(path):
    """One file -> dict of numpy arrays (column name -> array). polars, else pandas, else csv/json (stdlib)."""
    check_path(path)
    if path.endswith(".parquet"):
        try:
            import polars as pl
            df = pl.read_parquet(path)
            return {c: df[c].to_numpy() for c in df.columns}
        except ImportError:
            try:
                import pandas as pd
                df = pd.read_parquet(path)
            except ImportError:
                raise SystemExit(f"{path}: reading parquet needs polars (or pandas + pyarrow) in {sys.executable}; "
                                 "use the venv (VENUE_PY=...) or convert the file to csv")
            return {c: df[c].to_numpy() for c in df.columns}
    rows = []
    if path.endswith((".jsonl", ".json")):
        with open(path, encoding="utf-8-sig") as f:
            txt = f.read().strip()
        try:
            if txt.startswith("[") or (txt.startswith("{") and "\n" not in txt.rstrip()) or \
                    (path.endswith(".json") and txt.startswith("{")):
                obj = json.loads(txt)
                rows = obj if isinstance(obj, list) else [obj]
            else:
                rows = [json.loads(x) for x in txt.splitlines() if x.strip()]
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path}: not valid JSON / JSON lines ({e.msg} at line {e.lineno} col {e.colno})")
        rows = [r for r in rows if isinstance(r, dict)]
    else:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if path.endswith(".tsv") else ",", restkey="_extra"))
        short = [k + 2 for k, r_ in enumerate(rows) if any(v is None for v in r_.values()) or "_extra" in r_]
        if short:          # a short / long line is a broken file, not a blank value
            raise SystemExit(f"{path}: {len(short)} malformed line(s) (wrong number of fields), first at line "
                             f"{short[0]}")
    cols = {}
    for r in rows:
        for k in r:
            cols.setdefault(k, None)
    return {k: _to_array([r.get(k) for r in rows]) for k in cols}


def _to_array(v):
    try:
        return np.array([np.nan if x in (None, "") else float(x) for x in v])
    except (TypeError, ValueError):
        return np.array([None if x is None else str(x) for x in v], dtype=object)


def _numeric(a):
    """float array if every non-missing value is a number, else None."""
    a = np.asarray(a)
    if a.dtype.kind in "fiub":
        return a.astype(np.float64)
    try:
        return np.array([np.nan if (x is None or (isinstance(x, str) and x.strip() == "")) else float(x) for x in a])
    except (TypeError, ValueError):
        return None


def adapt(raw, colmap=None):
    """Venue table (dict of arrays) -> canonical dict (module docstring). A column is used only if its name IS a
    canonical name (case-insensitive) or `colmap` {venue_col: canonical} maps it; nothing is guessed (review item 4).
    Ids stay raw here (numbers or strings); load_responses() turns them into ints AFTER all files are read, so string
    ids get one factorisation for item_id and chosen_item together."""
    colmap = dict(colmap or {})
    bad = [d for d in colmap.values() if d not in CANONICAL]
    if bad:
        raise SystemExit(f"--map: unknown canonical name(s) {bad}; canonical: {CANONICAL}")
    lower = {c.lower(): c for c in raw}
    out, used = {}, {}
    for src, dst in colmap.items():
        if src not in raw:
            raise SystemExit(f"--map {src}={dst}: no column {src!r}; columns are {sorted(raw)}")
        out[dst] = raw[src]
        used[src] = dst
    for canon in CANONICAL:
        if canon not in out and canon in lower and lower[canon] not in used:
            out[canon] = raw[lower[canon]]
            used[lower[canon]] = canon
    miss = [c for c in ("user_id", "item_id", "response") if c not in out]
    if miss:
        sugg = [f"--map {c}={k}" for k, names in HINTS.items() if k in miss for c in raw if c.lower() in names]
        raise SystemExit(f"responses: missing {miss}; columns are {sorted(raw)}. Only exact canonical names are used "
                         f"automatically; map the others explicitly with --map their_col=canonical"
                         f"{' (e.g. ' + ' '.join(sugg) + ')' if sugg else ''}; canonical: {CANONICAL}")
    COLUMN_MAP.update(used)
    ignored = [c for c in raw if c not in used]
    if ignored:
        COLUMN_MAP.update({c: "(ignored)" for c in ignored})
    n = len(out["user_id"])
    r = out["response"]
    rn = _numeric(r)
    # response: 1 / 0 / NaN = UNKNOWN (blank). Never guess: a blank is not a 0 (review 2), an unknown word or a
    # code other than 0/1 stops the run (review 3).
    if rn is None:
        pos, neg = POS_WORDS | EXTRA_WORDS["pos"], NEG_WORDS | EXTRA_WORDS["neg"]
        words = ["" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x).strip().lower() for x in r]
        unk = sorted({w for w in words if w and w not in pos and w not in neg})
        if unk:
            raise SystemExit(f"unknown response values {', '.join(repr(u) for u in unk[:8])}"
                             f"{' ...' if len(unk) > 8 else ''}: declare them with --pos-words W1,W2 (= the user took "
                             f"the offer) and --neg-words W3,W4 (= not taken), or --map another column to response")
        out["event"] = np.array(words, dtype=object)
        out["response"] = np.array([1.0 if w in pos else (0.0 if w in neg else np.nan) for w in words], np.float64)
    else:
        vals = set(np.unique(rn[np.isfinite(rn)]).tolist())
        if not vals <= {0.0, 1.0}:
            raise SystemExit(f"response has values {sorted(vals)[:8]}: only 0 / 1 (or words) are accepted. A 1/2 or "
                             f"a count coding is not read as 'picked'; recode it to 0/1 first")
        out["response"] = rn                      # NaN stays NaN = unknown
    if "round" in out:
        rr = _numeric(out["round"])
        if rr is None or np.isnan(rr).any():
            raise SystemExit("responses: 'round' must be a number on every row")
        out["round"] = rr.astype(np.int64)
    else:
        out["round"] = np.ones(n, np.int64)
    if "agent" in out:
        out["agent"] = np.array(["" if x is None else str(x) for x in out["agent"]], dtype=object)
    for c in ("reward", "position", "latency", "p", "value"):
        if c in out:
            v = _numeric(out[c])
            if v is None:
                raise SystemExit(f"responses: column mapped to {c!r} is not numeric")
            out[c] = v
    if "segment" in out:
        out["segment"] = np.array([str(x) for x in out["segment"]], dtype=object)
    if "request_id" in out:
        out["request_id"] = np.array([str(x) for x in out["request_id"]], dtype=object)
    return out


def _finish_ids(R):
    """After concatenation: users -> int (missing = error), items and chosen items -> int with ONE shared map when
    any of them is a string; chosen: null = not released (-2), 'none' / '' / -1 = no pick (-1)."""
    u = R["user_id"]
    un = _numeric(u)
    if un is not None:
        if np.isnan(un).any():
            raise SystemExit(f"responses: {int(np.isnan(un).sum())} row(s) without a user_id")
        R["user_id"] = un.astype(np.int64)
    else:
        su = np.array(["" if x is None else str(x).strip() for x in u], dtype=object)
        if (su == "").any():
            raise SystemExit(f"responses: {int((su == '').sum())} row(s) without a user_id")
        R["user_id"] = np.unique(su, return_inverse=True)[1].astype(np.int64)
        log("note: user_id is not numeric: factorised")
    it = R["item_id"]
    itn = _numeric(it)
    ch = R.get("chosen_item")
    chn = _numeric(ch) if ch is not None else None
    # review r3-4: an item id < 0 or null = NO OFFER (the agent timed out / offered nothing): -1, dropped in build()
    if itn is not None and (ch is None or chn is not None):
        R["item_id"] = np.where(np.isnan(itn) | (itn < 0), -1, itn).astype(np.int64)
        if ch is not None:
            R["chosen_item"] = np.where(np.isnan(chn), -2, np.where(chn < 0, -1, chn)).astype(np.int64)
        return
    # string ids somewhere: one map for offered and chosen items. Review r4-4: ids are normalised first, so a numeric
    # item 123.0 (a float column) and a chosen item '123' (a column that also holds 'none') are the same item
    def norm_id(x):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return ""
        s_ = str(x).strip()
        try:
            f_ = float(s_)
            if math.isfinite(f_) and f_ == int(f_):
                return str(int(f_))
        except ValueError:
            pass
        return s_

    si = np.array([norm_id(x) for x in it], dtype=object)
    noof = np.array([s.lower() in NOPICK_WORDS or s.startswith("-") and s[1:].isdigit() for s in si])  # no offer
    if ch is not None:
        raw_c = list(ch)
        sc = np.array([norm_id(x) for x in raw_c], dtype=object)
        notrel = np.array([x is None or (isinstance(x, float) and math.isnan(x)) for x in raw_c])
        nopick = np.array([s.lower() in NOPICK_WORDS or (s.startswith("-") and s[1:].isdigit()) for s in sc]) & ~notrel
    else:
        sc = np.array([], dtype=object)
    real_c = sc[(~notrel) & (~nopick)] if ch is not None else sc
    vocab, inv = np.unique(np.concatenate([si[~noof], real_c]), return_inverse=True)
    n_it = int((~noof).sum())
    ids = np.full(len(si), -1, np.int64)
    ids[~noof] = inv[:n_it]
    R["item_id"] = ids
    if ch is not None:
        c = np.full(len(sc), -2, np.int64)
        c[nopick] = -1
        c[(~notrel) & (~nopick)] = inv[n_it:]
        R["chosen_item"] = c
    R["_item_vocab"] = vocab
    log(f"note: item ids are strings: factorised {len(vocab)} values for item_id and chosen_item together "
        "(--model / --data need the dense ids of history.parquet: they are skipped)")


REPORT_MARKER = "_diagnose_report"


def _is_own_report(path):
    """Our own output json (re-runs often point at a folder that also holds it): by the marker key near the top, or
    by the shape of a report written before the marker existed."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            head = f.read(4096)
    except OSError:
        return False
    if f'"{REPORT_MARKER}"' in head:
        return True
    return '"7_policy"' in head or ('"input"' in head and '"1_no_pick"' in head)


def load_responses(spec, colmap=None):
    fs = [f for f in _files(spec) if "requests" not in os.path.basename(f) and "offers" not in os.path.basename(f)]
    if not fs:
        raise SystemExit(f"no response files at {spec}")
    parts, seen = [], {}
    for f in fs:
        import hashlib
        check_path(f)
        h = hashlib.md5()
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        h = h.hexdigest()
        if h in seen:      # e.g. a parent released/ folder holding the same round for several agents
            log(f"WARNING: {f} has the same content as {seen[h]}: skipped (point at one agent's folder)")
            continue
        seen[h] = f
        if f.endswith(".json") and _is_own_report(f):
            log(f"skipping {f}: a diagnose report (our own output), not responses")
            continue
        t = _read_table(f)
        if not t or not len(next(iter(t.values()))):
            log(f"note: {f} has no rows")
            continue
        parts.append(adapt(t, colmap))
        LOADED_FILES.append(os.path.abspath(f))
    if not parts:
        raise SystemExit(f"no response rows at {spec} (the file(s) are empty or header-only)")
    # review r3-2: files must share one schema; an agent column in some files only = own-only and release=all
    # views mixed (e.g. a parent folder with us/ and all/)
    schemas = [frozenset(k for k in p if k != "event") for p in parts]
    with_agent = ["agent" in p for p in parts]
    if any(with_agent) and not all(with_agent):
        no_ag = [os.path.basename(LOADED_FILES[k]) for k, w in enumerate(with_agent) if not w][:3]
        raise SystemExit(f"the response files do not share one schema: {no_ag} have no agent column, others do "
                         "(own-only and release=all views mixed?). Point at one view only")
    if len(set(schemas)) > 1:
        allk = set().union(*schemas)
        common = set.intersection(*[set(s) for s in schemas])
        msg = f"WARNING: response files differ in columns {sorted(allk - common)}: only the common ones are used"
        log(msg)
        SCHEMA_WARN.append(msg)
    keys = set(parts[0])
    for p in parts[1:]:
        keys &= set(p)
    R = {}
    for k in keys:
        vs = [p[k] for p in parts]
        if any(np.asarray(v).dtype == object for v in vs):
            vs = [np.asarray(v, dtype=object) for v in vs]
        R[k] = np.concatenate(vs)
    _finish_ids(R)
    # the request key always includes the round: venues may restart request ids each round (r3 review)
    if "request_id" not in R:
        R["request_id"] = np.array([f"{a}_{b}" for a, b in zip(R["round"], R["user_id"])], dtype=object)
    else:
        R["raw_request_id"] = R["request_id"]
        R["request_id"] = np.array([f"{a}|{b}" for a, b in zip(R["round"], R["request_id"])], dtype=object)
    log(f"read {len(R['user_id']):,} response rows from {len(parts)} file(s); columns {sorted(R)}")
    return R


def load_requests(spec):
    """request_id -> (history item ids list); also (round, user_id) -> same."""
    by_id, by_ru = {}, {}
    fs = _files(spec, exts=(".jsonl",), name_has="requests")
    for f in fs:
        with open(f, encoding="utf-8-sig") as fh:
            for line in fh:
                if not line.strip():
                    continue
                q = json.loads(line)
                h = [int(x) for x in q.get("history_item_ids", []) or []]
                ts = [int(x) for x in q.get("history_timestamps", []) or []] or list(range(len(h)))
                v = (h, ts)
                if "request_id" in q:
                    by_id[str(q["request_id"])] = v
                if "user_id" in q:
                    by_ru[(int(q.get("round", 1)), int(q["user_id"]))] = v
    log(f"read {len(by_id) or len(by_ru):,} requests from {len(fs)} file(s)")
    return by_id, by_ru


def load_offers(paths):
    """user_id,item_id[,propensity,tag][,p|score] lines (header optional) -> {(user, item): p}."""
    out = {}
    for f in _files(paths, exts=(".csv", ".tsv", ".txt")):
        with open(f, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh, delimiter="\t" if f.endswith(".tsv") else ","))
        if not rows:
            continue
        head = [c.strip().lower() for c in rows[0]]
        has_head = not head[0].lstrip("-").isdigit()
        pcol = None
        if has_head:
            for nm in ("p",):                  # exact name only (review item 4)
                if nm in head:
                    pcol = head.index(nm)
                    break
            rows = rows[1:]
        for r in rows:
            if len(r) < 2:
                continue
            try:
                u, i = int(r[0]), int(r[1])
            except ValueError:
                continue
            p = np.nan
            if pcol is not None and pcol < len(r):
                try:
                    p = float(r[pcol])
                except ValueError:
                    pass
            out[(u, i)] = p
    return out


# ====================================================================================== statistics helpers
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def to_logit(p):
    p = np.asarray(p, np.float64)
    if np.nanmin(p) >= 0 and np.nanmax(p) <= 1:
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(q / (1 - q))
    return (p - np.nanmean(p)) / (np.nanstd(p) + 1e-12)     # a raw score: standardise


def logistic_fit(X, y, w=None, iters=30, ridge=1e-6):
    """Weighted logistic regression by Newton. X (n, k) includes the intercept column. Returns (beta, loglik)."""
    n, k = X.shape
    w = np.ones(n) if w is None else w
    b = np.zeros(k)
    for _ in range(iters):
        p = sigmoid(X @ b)
        g = X.T @ (w * (y - p)) - ridge * b
        H = (X * (w * p * (1 - p))[:, None]).T @ X + ridge * np.eye(k)
        try:
            d = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        b += d
        if np.abs(d).max() < 1e-8:
            break
    p = np.clip(sigmoid(X @ b), 1e-12, 1 - 1e-12)
    return b, float(np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))))


def _bern(k, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(n > 0, k / np.maximum(n, 1e-12), 0.0)
        a = np.where(k > 0, k * np.log(np.maximum(q, 1e-300)), 0.0)
        b = np.where(n - k > 0, (n - k) * np.log(np.maximum(1 - q, 1e-300)), 0.0)
    return a + b


def step_fit(xs, ys, ws, cut_idx):
    """Step model on SORTED x: P = p_lo below the cut, p_hi above; cut scanned over cut_idx positions.
    Returns (loglik, cut position index, p_lo, p_hi)."""
    cw, cy = np.cumsum(ws), np.cumsum(ws * ys)
    W, Y = cw[-1], cy[-1]
    nl, kl = cw[cut_idx - 1], cy[cut_idx - 1]
    ll = _bern(kl, nl) + _bern(Y - kl, W - nl)
    j = int(np.argmax(ll))
    return float(ll[j]), int(cut_idx[j]), float(kl[j] / max(nl[j], 1e-12)), float((Y - kl[j]) / max(W - nl[j], 1e-12))


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, float)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    o = np.argsort(s, kind="mergesort")
    ss = s[o]
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    # average ranks of ties
    _, first, cnt = np.unique(ss, return_index=True, return_counts=True)
    if (cnt > 1).any():
        avg = first + (cnt + 1) / 2.0
        r[o] = np.repeat(avg, cnt)
    return float((r[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def chi2_sf(x, k):
    """P(chi2_k > x): regularised upper incomplete gamma Q(k/2, x/2) (series / continued fraction)."""
    if x <= 0:
        return 1.0
    a, z = k / 2.0, x / 2.0
    gl = math.lgamma(a)
    if z < a + 1:
        s, t, n = 1.0 / a, 1.0 / a, a
        for _ in range(500):
            n += 1
            t *= z / n
            s += t
            if t < s * 1e-12:
                break
        return max(0.0, 1.0 - s * math.exp(-z + a * math.log(z) - gl))
    b, c, d = z + 1 - a, 1e300, 1.0 / (z + 1 - a)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        h *= d * c
        if abs(d * c - 1) < 1e-12:
            break
    return min(1.0, math.exp(-z + a * math.log(z) - gl) * h)


def user_weights(user_codes, n_users, rng):
    """Poisson(1) bootstrap weights per user, mapped to rows (resampling users, not rows)."""
    return rng.poisson(1.0, n_users).astype(np.float64)[user_codes]


def ci(a, lo=5, hi=95):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))] if len(a) else [float("nan")] * 2


def r4(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), 4)


# ====================================================================================== analyses
def sec_nopick(D, req_hist):
    """1. No-pick rate. release=all (or chosen_item released): exact. own-only: only 'our offer not taken'."""
    out = {}
    q = D["q_self"]
    known = D["chosen_q"] > -2
    out["n_requests"] = int(len(q))
    out["our_pick_rate"] = r4(np.nanmean(D["y_q"])) if np.isfinite(D["y_q"]).any() else None if len(q) else None
    if D["chosen_known"]:
        nop = (D["chosen_q"][known] == -1)
        out["no_pick_rate"] = r4(nop.mean())
        out["no_pick_basis"] = "chosen item released" if D["has_chosen"] else "release=all: no agent credited"
    else:
        out["no_pick_rate"] = None
        out["no_pick_basis"] = "not identifiable (own-only release): upper bound = 1 - our pick rate"
    segs = {}
    seg_keys = {}
    if "segment" in D:
        seg_keys["venue segment"] = D["segment_q"]
    if req_hist is not None:
        hl = np.array([len(h) if h is not None else -1 for h in D["hist_q"]])
        b = np.where(hl < 0, "unknown", np.where(hl == 0, "cold(0)", np.where(hl < 5, "1-4", np.where(
            hl < 20, "5-19", "20+")))).astype(object)
        seg_keys["history length"] = b
    seg_keys["round"] = np.array([f"r{r}" for r in D["round_q"]], dtype=object)
    for name, key in seg_keys.items():
        rows = []
        for v in sorted(set(key.tolist())):
            m = key == v
            row = {"segment": str(v), "n": int(m.sum()), "our_pick_rate": r4(np.nanmean(D["y_q"][m])) if np.isfinite(D["y_q"][m]).any() else None}
            km = m & known
            row["no_pick_rate"] = r4((D["chosen_q"][km] == -1).mean()) if D["chosen_known"] and km.any() else None
            rows.append(row)
        segs[name] = rows
    out["segments"] = segs
    return out


def _binstats(xs, ys, w, b, nb):
    n = np.bincount(b, weights=w, minlength=nb)
    k = np.bincount(b, weights=w * ys, minlength=nb)
    xm = np.bincount(b, weights=w * xs, minlength=nb) / np.maximum(n, 1e-12)
    m = n > 0
    return xm[m], k[m], n[m]


def _ll(P, k, n):
    P = np.clip(P, 1e-9, 1 - 1e-9)
    return float(np.sum(k * np.log(P) + (n - k) * np.log(1 - P)))


def ramp_fit(xm, k, n, sx):
    """Threshold with a heterogeneous cut: P = lo + (hi - lo) * sigmoid((x - c) / tau). Floor lo (picks below the
    cut), ceiling hi (U3: ~ E[1/#acceptable] < 1, a plateau). Grid over (c, tau), Newton on (lo, hi). Binned."""
    best = (-np.inf, None)
    cs = np.quantile(xm, np.linspace(0.05, 0.95, 19))
    for c in cs:
        for tau in (0.05, 0.1, 0.2, 0.4, 0.8):
            g = sigmoid((xm - c) / (tau * sx))
            lo_m, hi_m = g < 0.5, g >= 0.5
            th = np.array([min(max(k[lo_m].sum() / max(n[lo_m].sum(), 1e-9), 1e-3), 0.5),
                           min(max(k[hi_m].sum() / max(n[hi_m].sum(), 1e-9), 2e-3), 1 - 1e-3)])
            G = np.stack([1 - g, g], 1)
            for _ in range(25):
                P = np.clip(G @ th, 1e-6, 1 - 1e-6)
                r = k / P - (n - k) / (1 - P)
                gr = G.T @ r
                H = -(G * (k / P ** 2 + (n - k) / (1 - P) ** 2)[:, None]).T @ G - 1e-9 * np.eye(2)
                try:
                    d = -np.linalg.solve(H, gr)
                except np.linalg.LinAlgError:
                    break
                th = np.clip(th + d, 1e-4, 1 - 1e-4)
                if np.abs(d).max() < 1e-7:
                    break
            ll = _ll(G @ th, k, n)
            if ll > best[0]:
                best = (ll, (float(c), tau, float(th[0]), float(th[1])))
    return best


def sec_usermodel(x, y, users, B, rng, n_bins=10, n_fit_bins=40):
    """2a. Own rows: binned calibration of P(pick ours) vs our predicted logit x, and three fits on 40 quantile bins:
      logistic (smooth: U1 soft MNL)       2 params
      step at a cut (U2 / U3, sharp)       3 params
      ramp with floor + ceiling            4 params (threshold with a per-user cut; ceiling < 1 = U3 plateau)
    AIC per model; bootstrap over users (Poisson weights) for the CI of dAIC. Own-only data cannot separate U1 from
    U2 in general (both rise to 1; the cut is blurred by per-user cuts and predictor noise): a plateau (U3) can."""
    n = len(x)
    o = np.argsort(x, kind="mergesort")
    xs, ys, us = x[o], y[o], users[o]
    sx = float(np.std(xs)) or 1.0
    edges = np.quantile(xs, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, xs, side="right") - 1, 0, n_bins - 1)
    bins = []
    for kk in range(n_bins):
        m = b == kk
        if m.any():
            bins.append({"bin": kk, "n": int(m.sum()), "x_mean": r4(xs[m].mean()), "pred": r4(sigmoid(xs[m]).mean()),
                         "obs": r4(ys[m].mean())})
    fe = np.unique(np.quantile(xs, np.linspace(0, 1, n_fit_bins + 1)))
    fb = np.clip(np.searchsorted(fe, xs, side="right") - 1, 0, len(fe) - 2)
    nb = len(fe) - 1
    uniq, ucode = np.unique(us, return_inverse=True)

    def fit_all(w):
        xm, k, nn = _binstats(xs, ys, w, fb, nb)
        X = np.stack([np.ones(len(xm)), xm], 1)
        bl, _ = logistic_fit(X, k / nn, nn)
        ll_l = _ll(sigmoid(X @ bl), k, nn)
        cut = np.arange(1, len(xm))
        ll_s, j, plo, phi = step_fit(xm, k / nn, nn, cut)
        ll_r, (c, tau, lo, hi) = ramp_fit(xm, k, nn, sx)
        return dict(ll_logit=ll_l, ll_step=ll_s, ll_ramp=ll_r, a=bl[0], b=bl[1], cut=float(xm[j]),
                    p_lo=plo, p_hi=phi, r_c=c, r_tau=tau, r_lo=lo, r_hi=hi,
                    d_step=(4 - 2 * ll_l) - (6 - 2 * ll_s), d_ramp=(4 - 2 * ll_l) - (8 - 2 * ll_r),
                    top=float(k[-3:].sum() / nn[-3:].sum()))

    f = fit_all(np.ones(n))
    boots = [fit_all(user_weights(ucode, len(uniq), rng)) for _ in range(B)]
    d_ci = ci([z["d_step"] for z in boots])
    r_ci = ci([z["d_ramp"] for z in boots])
    hi_ci = ci([z["r_hi"] for z in boots])
    b_ci = ci([z["b"] for z in boots])
    # Own rows only: no verdict without '?' (review item 1). The slope b is printed but never used: it measures how
    # well our logit is calibrated as much as the user model. A plateau (ceiling < PLATEAU_MAX over the top bins) is
    # the one shape that hints at U3; U1 and U2 cannot be told apart from own rows.
    if r_ci[0] > 0 and hi_ci[1] < PLATEAU_MAX:
        kind, shape = "U3?", "plateau"
    elif d_ci[0] > 0 or r_ci[0] > 0:
        kind, shape = "U2/U3?", "threshold"
    else:
        kind, shape = "U1|U2", "smooth"
    return {"n": n, "bins": bins,
            "logistic": {"a": r4(f["a"]), "b": r4(f["b"]), "b_ci90": [r4(v) for v in b_ci], "loglik": r4(f["ll_logit"]),
                         "aic": r4(4 - 2 * f["ll_logit"])},
            "step": {"cut_logit": r4(f["cut"]), "p_below": r4(f["p_lo"]), "p_above": r4(f["p_hi"]),
                     "loglik": r4(f["ll_step"]), "aic": r4(6 - 2 * f["ll_step"])},
            "ramp": {"cut_logit": r4(f["r_c"]), "tau_sd": f["r_tau"], "floor": r4(f["r_lo"]), "ceiling": r4(f["r_hi"]),
                     "ceiling_ci90": [r4(v) for v in hi_ci], "loglik": r4(f["ll_ramp"]), "aic": r4(8 - 2 * f["ll_ramp"])},
            "lr_step_vs_logistic": r4(2 * (f["ll_step"] - f["ll_logit"])),
            "d_aic_logistic_minus_step": r4(f["d_step"]), "d_aic_ci90": [r4(v) for v in d_ci],
            "d_aic_logistic_minus_ramp": r4(f["d_ramp"]), "d_aic_ramp_ci90": [r4(v) for v in r_ci],
            "obs_top_bins": r4(f["top"]), "shape": shape, "user_model": kind,
            "rule": f"own rows never give a firm verdict: 'U3?' if ramp beats logistic (dAIC CI90 > 0) with ceiling "
                    f"CI90 < {PLATEAU_MAX}; 'U2/U3?' if step or ramp beats logistic; else U1|U2", "boot": B}


PLATEAU_MAX = 0.8       # U3 ceiling ~ E[1/#acceptable]; test_diagnose.py oracle worlds: U3 0.72-0.77, U2 ~1.0
CHOICE_MAX_REQ = 30000  # choice-set test on at most this many requests (sampled by user)


def sec_choice(D, x_rows, B, rng):
    """2b. release=all (or chosen item released) AND a predicted logit for EVERY offered item (a p column on all rows,
    or --model): which choice rule explains the chosen item among the distinct offered items + nothing?
      MNL      P(j) ~ exp(s x_j), P(none) ~ exp(c0)                                       (U1, U4)
      U2       the best acceptable item; item j acceptable with prob sigmoid((x_j - c) / tau)
      U3       a uniform acceptable item (same acceptability)
    Each has 2 parameters; AIC; bootstrap over users (parameters fixed) for the CI of the gap best vs runner-up.
    Repeated on monotone rescalings of x, so a verdict cannot come from how our p happens to be scaled."""
    if x_rows is None or not D["chosen_known"]:
        return {"available": False, "why": "needs the chosen item (release=all) and p for every offered item (--model)"}
    rq, it = D["rq_rows"], D["item"]
    ok = np.isfinite(x_rows)
    bad_req = np.zeros(int(rq.max()) + 1, bool)
    bad_req[rq[~ok]] = True
    keep = ~bad_req[rq]
    if keep.sum() < 200:
        return {"available": False, "why": f"p known for all offers of only {int((~bad_req).sum())} requests"}
    r, i, x = rq[keep], it[keep], x_rows[keep]
    o = np.lexsort((i, r))
    r, i, x = r[o], i[o], x[o]
    first = np.r_[True, (r[1:] != r[:-1]) | (i[1:] != i[:-1])]
    r, i, x = r[first], i[first], x[first]
    ur, rcode = np.unique(r, return_inverse=True)
    newr = np.r_[True, r[1:] != r[:-1]]
    slot = np.arange(len(r)) - np.flatnonzero(newr)[np.cumsum(newr) - 1]
    nr, A = len(ur), int(slot.max()) + 1
    X = np.full((nr, A), -np.inf)
    I = np.full((nr, A), -1, np.int64)
    X[rcode, slot] = x
    I[rcode, slot] = i
    chosen_all = D["chosen_all"][ur]
    valid = np.isfinite(X)
    ch = np.full(nr, -1)
    hit = (I == chosen_all[:, None]) & valid
    ch[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
    lost = (chosen_all >= 0) & (ch < 0)            # chosen item not among the offers (should not happen): drop
    X, I, valid, ch = X[~lost], I[~lost], valid[~lost], ch[~lost]
    users = D["user_of_req"][ur[~lost]]
    uq, ucode = np.unique(users, return_inverse=True)
    if len(ch) > CHOICE_MAX_REQ:                   # subsample by user (keeps the test < ~15 s at 100k requests)
        keep_u = rng.random(len(uq)) < CHOICE_MAX_REQ / len(ch)
        sel = keep_u[ucode]
        X, valid, ch, ucode = X[sel], valid[sel], ch[sel], ucode[sel]
        uq, ucode = np.unique(ucode, return_inverse=True)
    m_opt = valid.sum(1) + 1                       # options incl. nothing
    nr_, A_ = X.shape
    ar = np.arange(nr_)
    EPS = 1e-3
    xv_raw = X[valid]

    def transforms():
        """Monotone rescalings of x (review item 1: the verdict must not hinge on how our p is calibrated)."""
        sd = float(np.std(xv_raw)) or 1.0
        z = (xv_raw - np.mean(xv_raw)) / sd
        rk = (np.argsort(np.argsort(xv_raw, kind="stable"), kind="stable") + 0.5) / len(xv_raw)
        out = {"raw": xv_raw, "rank-logit": np.log(rk / (1 - rk)), "convex exp": np.exp(np.clip(z, -10, 10)),
               "concave exp": -np.exp(-np.clip(z, -10, 10))}
        return out

    def fit3(xv):
        Xc = np.zeros(X.shape)
        Xc[valid] = xv
        mx = np.max(np.where(valid, Xc, -np.inf), 1)
        xch = np.where(ch >= 0, Xc[ar, np.maximum(ch, 0)], 0.0)
        fch = np.stack([np.where(ch >= 0, xch, 0.0), (ch < 0).astype(float)], 1)
        # MNL: P(j) ~ exp(s x_j), P(none) ~ exp(c0); Newton on (s, c0)
        th = np.array([1.0 / (float(np.std(xv)) or 1.0), float(np.median(mx))])
        for _ in range(60):
            v = np.where(valid, th[0] * Xc, -np.inf)
            mm = np.maximum(v.max(1), th[1])
            e = np.where(valid, np.exp(v - mm[:, None]), 0.0)
            e0 = np.exp(th[1] - mm)
            Z = e.sum(1) + e0
            pj, p0 = e / Z[:, None], e0 / Z
            Ex = (pj * Xc).sum(1)
            Ex2 = (pj * Xc * Xc).sum(1)
            g = (fch - np.stack([Ex, p0], 1)).sum(0)
            H = np.array([[(Ex2 - Ex ** 2).sum(), (-Ex * p0).sum()], [(-Ex * p0).sum(), (p0 - p0 ** 2).sum()]])
            d = np.linalg.solve(H + 1e-9 * np.eye(2), g)
            th = th + np.clip(d, -5, 5)
            if np.abs(d).max() < 1e-7:
                break
        v = np.where(valid, th[0] * Xc, -np.inf)
        mm = np.maximum(v.max(1), th[1])
        lZ = mm + np.log(np.where(valid, np.exp(v - mm[:, None]), 0.0).sum(1) + np.exp(th[1] - mm))
        rows = {"U1": np.where(ch >= 0, th[0] * xch, th[1]) - lZ}
        prm = {"U1": {"scale": float(th[0]), "none": float(th[1])}}
        # soft-threshold models: item j acceptable with a_j = sigmoid((x_j - c) / tau)
        sx = float(np.std(xv)) or 1.0
        cgrid = np.quantile(xv, np.linspace(0.05, 0.95, 13))
        tgrid = np.array([0.05, 0.15, 0.4, 1.0]) * sx
        above = (Xc[:, None, :] > Xc[:, :, None]) | ((Xc[:, None, :] == Xc[:, :, None]) &
                                                      (np.arange(A_)[None, None, :] < np.arange(A_)[None, :, None]))
        above &= valid[:, None, :] & valid[:, :, None]

        def soft_rows(c, tau, kind):
            a = np.where(valid, sigmoid((Xc - c) / tau), 0.0)
            p_none = np.prod(1 - a, 1)
            if kind == "U2":            # the best acceptable item: a_j * prod_{k above j} (1 - a_k)
                lg = np.log(np.maximum(1 - a, 1e-300))
                pj = a * np.exp((above * lg[:, None, :]).sum(2))
            else:                       # a uniform acceptable item: a_j * E[1 / (1 + K_j)] (Poisson-binomial)
                pj = np.zeros_like(a)
                for j in range(A_):
                    dist = np.zeros((nr_, A_ + 1))
                    dist[:, 0] = 1
                    for k in range(A_):
                        if k != j:
                            ak = a[:, k][:, None]
                            dist = dist * (1 - ak) + np.c_[np.zeros(nr_), dist[:, :-1]] * ak
                    pj[:, j] = a[:, j] * (dist / np.arange(1, A_ + 2)[None, :]).sum(1)
            pc = np.where(ch >= 0, pj[ar, np.maximum(ch, 0)], p_none)
            return np.log((1 - EPS) * pc + EPS / m_opt)

        for kind in ("U2", "U3"):
            best = (-np.inf, None, None)
            for c in cgrid:
                for t in tgrid:
                    lr_ = soft_rows(c, t, kind)
                    s_ = float(lr_.sum())
                    if s_ > best[0]:
                        best = (s_, {"cut": float(c), "tau_sd": float(t / sx)}, lr_)
            rows[kind], prm[kind] = best[2], best[1]
        return rows, prm

    per_t = {}
    for name, xv in transforms().items():
        rows, prm = fit3(xv)
        L = {k: float(v_.sum()) for k, v_ in rows.items()}
        order = sorted(L, key=lambda k: -L[k])
        bst, sec = order[0], order[1]
        diff = rows[bst] - rows[sec]
        W = rng.poisson(1.0, (max(B, 200), len(uq))).astype(float)
        gaps = 2 * (W[:, ucode] @ diff)
        g_ci = ci(gaps)
        per_t[name] = {"aic": {k: r4(4 - 2 * v_) for k, v_ in L.items()}, "params": prm, "best": bst,
                       "runner_up": sec, "aic_gap": r4(2 * (L[bst] - L[sec])), "aic_gap_ci90": [r4(v) for v in g_ci],
                       "firm": bool(g_ci[0] > 0)}
    bests = {v["best"] for v in per_t.values()}
    firm = all(v["firm"] for v in per_t.values())
    if bests == {"U3"} and firm:
        verdict = "U3"
    elif bests == {"U2"} and firm:
        verdict = "U2"
    elif bests == {"U1"}:
        verdict = "U1|U2"          # MNL fits best, but an argmax user seen through a noisy p looks the same
    else:
        verdict = "/".join(sorted(bests)) + "?"
    raw = per_t["raw"]
    return {"available": True, "n_requests": int(len(ch)), "aic": raw["aic"], "params": raw["params"],
            "best": raw["best"], "aic_gap": raw["aic_gap"], "aic_gap_ci90": raw["aic_gap_ci90"],
            "transforms": per_t, "user_model": verdict,
            "rule": "fit MNL (U1) / soft-threshold best-acceptable (U2) / soft-threshold uniform-acceptable (U3) on x and "
                    "on 3 monotone rescalings of x (rank-logit, convex exp, concave exp); U2 or U3 only if that model "
                    "wins with gap CI90 > 0 under ALL four; MNL best everywhere = U1|U2 (not separable); else '?'"}


def sec_position(D, x_rows, B, rng):
    """3. Position effects, calibration-free (no predicted p used; review: a misspecified p control gave false alarms).
    Chosen item known (release=all): among requests with a pick, compare the chosen offer's position with a uniform
    pick over the positions offered (expected count of position k = sum over requests of 1[k offered] / #offers);
    one observation per request, Pearson chi2 (conservative for unequal per-request probabilities).
    Own rows only: pick rate of our offer by its position (2 x K table, Pearson chi2).
    Assumes positions are assigned at random (not by agent): if the venue fixes positions per agent, a 'position
    effect' is also an agent-quality effect."""
    pos = D["pos"]
    if np.isfinite(pos).sum() < 50:
        return {"available": False}
    rq = D["rq_rows"]
    if D["chosen_known"] and D["release_all"]:
        ok = np.isfinite(pos)
        P = np.where(ok, pos, -1).astype(int)
        levels = sorted(set(P[ok].tolist()))[:10]
        lv = {v: k for k, v in enumerate(levels)}
        K = len(levels)
        nq = int(rq.max()) + 1
        offered = np.zeros((nq, K))
        sel = ok & np.isin(P, levels)
        np.add.at(offered, (rq[sel], np.array([lv[v] for v in P[sel]], int)), 1.0)
        m = offered.sum(1)
        ch_row = D["chosen_all"][rq]
        hit = sel & (ch_row >= 0) & (ch_row == D["item"])
        obs_q = np.full(nq, -1)
        obs_q[rq[hit]] = np.array([lv[v] for v in P[hit]], int)   # a shared item: the last offer's position
        use = (obs_q >= 0) & (m >= 2)
        if use.sum() < 50:
            return {"available": False, "why": "fewer than 50 picks among >= 2 positioned offers"}
        E = (offered[use] / m[use, None]).sum(0)
        O = np.bincount(obs_q[use], minlength=K).astype(float)
        stat = float(((O - E) ** 2 / np.maximum(E, 1e-9)).sum())
        by = [{"position": int(v), "picks": int(O[k]), "expected": r4(E[k]), "ratio": r4(O[k] / max(E[k], 1e-9))}
              for k, v in enumerate(levels)]
        basis = f"chosen position vs uniform over offered positions ({int(use.sum())} requests with a pick)"
    else:
        s = D["is_self"] & np.isfinite(pos) & np.isfinite(D["resp"])
        P = pos[s].astype(int)
        y = D["resp"][s]
        levels = sorted(set(P.tolist()))[:10]
        K = len(levels)
        n_k = np.array([(P == v).sum() for v in levels], float)
        k_k = np.array([y[P == v].sum() for v in levels], float)
        pbar = k_k.sum() / max(n_k.sum(), 1)
        E1, E0 = n_k * pbar, n_k * (1 - pbar)
        stat = float((((k_k - E1) ** 2 / np.maximum(E1, 1e-9)) + ((n_k - k_k - E0) ** 2 / np.maximum(E0, 1e-9))).sum())
        by = [{"position": int(v), "n": int(n_k[k]), "pick_rate": r4(k_k[k] / max(n_k[k], 1))}
              for k, v in enumerate(levels)]
        basis = "our pick rate by our position (2 x K table)"
    df = max(K - 1, 1)
    pval = chi2_sf(stat, df)
    return {"available": True, "basis": basis, "by_position": by, "chi2": r4(stat), "df": df,
            "p_value": float(f"{pval:.3g}"), "effect": bool(pval < 1e-3),
            "rule": "position effect if chi2 p < 0.001 (no predicted p used)"}


def wilson_lo(k, n, z=1.96):
    """Lower bound of the 95% Wilson interval of a proportion k / n."""
    if n <= 0:
        return 0.0
    p = k / n
    den = 1 + z * z / n
    return float((p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den)


def sec_collisions(D):
    """4. Collision rate and outcome. Needs other agents' offers (release=all), or a fractional reward column.
    Twin rule input (review 1): per SINGLE rival, the share of our requests where it offered our item, with the
    lower 95% Wilson bound. Collision-rule verdicts are '?' when any collided group has a blank response (review 2),
    when responses disagree with chosen_item on uncontested offers (review 3), or, for 'faster wins', when the speed
    order inside a rival pair never flips (review 4: a fixed priority of a faster rival looks the same)."""
    out = {"available": False}
    if not D["release_all"]:
        rw = D.get("reward")
        if rw is not None and np.isfinite(rw).any():
            fr = np.isfinite(rw) & (rw > 0) & (rw < 1)
            out.update(note="own-only release: rival offers not visible", fractional_rewards=int(fr.sum()),
                       hint="fractional rewards seen: credit is SPLIT on collisions" if fr.any() else
                       "no fractional rewards: no split seen (or no collisions)")
        else:
            out["note"] = "own-only release: rival offers not visible -> collision rate / rule not identifiable"
        return out
    rq, it, ag = D["rq_rows"], D["item"], D["agent_code"]
    resp, rew, pos, lat = D["resp"], D.get("reward"), D["pos"], D.get("lat")
    is_self = D["is_self"]
    chosen_row = D["chosen_all"][rq]
    nq = int(rq.max()) + 1
    o = np.lexsort((ag, it, rq))
    key_r, key_i = rq[o], it[o]
    new = np.r_[True, (key_r[1:] != key_r[:-1]) | (key_i[1:] != key_i[:-1])]
    gid = np.cumsum(new) - 1
    k_of = np.bincount(gid)[gid]
    multi = k_of >= 2
    self_rows = is_self[o]
    req_coll = np.zeros(nq, bool)
    req_coll[key_r[multi]] = True
    our_coll = np.zeros(nq, bool)
    our_coll[key_r[multi & self_rows]] = True
    out.update(available=True, any_collision_rate=r4(req_coll[D["q_self"]].mean()),
               our_collision_rate=r4(our_coll[D["q_self"]].mean()), our_collisions_n=int(len(D["q_self"])))
    # ---- twin evidence (reviews r3-3, r4-2/3/5): LATEST round only; denominators = ALL our users and requests of that
    # round (a rival that is absent counts as not copying); both the mean per-user copy share and the request copy
    # rate need a lower 95% bound >= 0.90 (bootstrap over users). Pooled over rounds: printed for information only.
    ours_q = np.full(nq, -9, np.int64)
    ours_q[rq[is_self]] = it[is_self]
    our_resp_q = np.full(nq, np.nan)
    our_resp_q[rq[is_self]] = resp[is_self]
    rnd_row = D["round_rows"]
    users = D["user"]
    names = D.get("agent_names")
    raw = D.get("raw_label") or {}
    brng = np.random.default_rng(11)
    last = int(rnd_row.max())
    per, per_pool = {}, {}

    def twin_stats(a_code, rows_mask):
        """copy evidence of rival a_code against our offers on the rows in rows_mask (our + its rows)."""
        ours = is_self & rows_mask
        oq = np.unique(rq[ours])                                    # our requests (denominator)
        ou = users[ours]                                            # their users, one per our request
        m = rows_mask & ~is_self & (ag == a_code) & (ours_q[rq] != -9)
        hit_q = np.zeros(nq, bool)
        hit_q[rq[m][it[m] == ours_q[rq[m]]]] = True
        pres_q = np.zeros(nq, bool)
        pres_q[rq[m]] = True
        q_of_our = rq[ours]
        h = hit_q[q_of_our].astype(float)
        uu, uc = np.unique(ou, return_inverse=True)
        n_u, n_r = len(uu), len(oq)
        hit_u = np.bincount(uc, weights=h, minlength=n_u)
        req_u = np.bincount(uc, minlength=n_u).astype(float)
        share_u = hit_u / np.maximum(req_u, 1)
        if n_u:
            idx = brng.integers(0, n_u, (200, n_u))
            b_share = share_u[idx].mean(1)
            b_rate = hit_u[idx].sum(1) / np.maximum(req_u[idx].sum(1), 1)
            lo_share, lo_rate = float(np.percentile(b_share, 2.5)), float(np.percentile(b_rate, 2.5))
        else:
            lo_share = lo_rate = 0.0
        pres_u = len(np.unique(ou[pres_q[q_of_our]]))
        # mirror check on the requests where the rival is present
        ra, ro = resp[m], our_resp_q[rq[m]]
        ok_r = np.isfinite(ra) & np.isfinite(ro)
        mirror_resp = float((ra[ok_r] == ro[ok_r]).mean()) if ok_r.sum() >= 50 else None
        n_sh = int(m.sum())
        sh_rate = float((it[m] == ours_q[rq[m]]).mean()) if n_sh else 0.0
        return {"our_requests": n_r, "our_users": n_u, "copied_requests": int(h.sum()),
                "request_rate": r4(h.sum() / max(n_r, 1)), "request_rate_lo95": r4(lo_rate),
                "mean_user_share": r4(share_u.mean() if n_u else 0.0), "user_share_lo95": r4(lo_share),
                "present_requests": int(pres_q[oq].sum()), "present_users": int(pres_u),
                "shared_request_copy_rate": r4(sh_rate), "shared_requests": n_sh,
                "same_response": r4(mirror_resp) if mirror_resp is not None else None,
                "lo95": r4(min(lo_share, lo_rate))}

    for a_code in np.unique(ag[~is_self]):
        nm = str(names[a_code]) if names is not None else str(a_code)
        lab = raw.get(nm, nm)
        st = twin_stats(a_code, rnd_row == last)
        st["label"] = lab
        per[nm] = st
        per_pool[nm] = twin_stats(a_code, np.ones(len(rq), bool))
        # review r3-2: a 'rival' that IS us (us/ + all/ folders, a renamed label): refuse, never a candidate
        p = per_pool[nm]
        if not D.get("allow_mirror") and p["shared_requests"] >= 50 and (
                p["shared_request_copy_rate"] > 0.99 or
                (p["same_response"] is not None and p["same_response"] >= 0.999 and p["shared_request_copy_rate"] > 0.9
                 and np.nansum(our_resp_q) > 0)):
            raise SystemExit(f"agent {lab!r} offers OUR item on {p['shared_request_copy_rate']:.1%} of the "
                             f"{p['shared_requests']} requests it shares with us"
                             f"{' and gives the same response on ' + format(p['same_response'], '.1%') if p['same_response'] is not None else ''}"
                             f": that is almost certainly US under another label (two views of the same release, e.g. "
                             f"folders us/ and all/, or a renamed label). Point at ONE view, or pass --self {lab!r} if "
                             f"that is our label. (A real exact twin rival: --rival-may-mirror)")
    out["per_rival_copy_rate"] = per
    out["per_rival_copy_rate_pooled"] = per_pool
    out["twin_round"] = last
    if per:
        top = max(per, key=lambda k: per[k]["lo95"])
        t = per[top]
        out.update(twin_rival=t["label"], twin_rate=t["mean_user_share"], twin_rate_lo95=t["lo95"],
                   twin_n=t["our_users"], twin_requests=t["our_requests"], twin_request_rate=t["request_rate"],
                   twin_detail=t, twin_pooled=per_pool[top])
    # ---- consistency (review 3): on uncontested offers, response must equal 'this item was chosen'
    unc = ~multi[np.argsort(o)] if len(o) else np.zeros(0, bool)       # back to row order
    chk = unc & np.isfinite(resp) & (chosen_row > -2)
    consistent = None
    if D["has_chosen"] and chk.sum() >= 50:
        agree = ((resp[chk] > 0) == (it[chk] == chosen_row[chk])).mean()
        out["response_agrees_with_chosen"] = r4(agree)
        consistent = bool(agree >= 0.99)
    # ---- per collided group
    G = np.unique(gid[multi])
    hyp = {"split/shared (all colliders credited)": [], "one winner": [], "first position wins": [],
           "faster wins": [], "nobody credited": []}
    rew_split = []
    n_inf = n_blank = 0
    starts = np.searchsorted(gid, G)
    ends = np.searchsorted(gid, G, side="right")
    has_pos = np.isfinite(pos).any()
    has_lat = lat is not None and np.isfinite(lat).any()
    our_out = {"credited": 0, "informative": 0}
    pairs = {}          # (agent a, agent b), a < b -> list of (a won, a faster)
    has_rew = rew is not None and np.isfinite(rew).any()
    # review r3-1: credit = reward > 0 where a reward is given (a split tie may report response 0, reward 0.5)
    credit = np.where(np.isfinite(rew), (rew > 0).astype(float), resp) if has_rew else resp
    n_coll_rows, max_rew_coll, n_chosen_coll, n_contra = 0, 0.0, 0, 0
    for s, e in zip(starts, ends):
        rows = o[s:e]
        cr = credit[rows]
        if not (np.isfinite(cr).all() and np.isfinite(resp[rows]).all()):    # any blank response = unknown
            n_blank += 1
            continue
        n_coll_rows += len(rows)
        if rew is not None and np.isfinite(rew[rows]).any():
            max_rew_coll = max(max_rew_coll, float(np.nanmax(rew[rows])))
        if has_rew and ((resp[rows] > 0) & np.isfinite(rew[rows]) & (rew[rows] <= 0)).any():
            n_contra += 1
            continue
        wins = cr > 0
        ch = chosen_row[rows[0]]
        chosen_this = (ch == it[rows[0]]) if ch > -2 else None
        informative = wins.any() or bool(chosen_this)
        if not informative:
            continue
        n_inf += 1
        k = len(rows)
        nw = int(wins.sum())
        hyp["split/shared (all colliders credited)"].append(nw == k)
        hyp["one winner"].append(nw == 1)
        hyp["nobody credited"].append(nw == 0)
        if nw == 0 and chosen_this:
            n_chosen_coll += 1
        if has_pos:
            pr = pos[rows]
            hyp["first position wins"].append(nw == 1 and np.isfinite(pr).all() and bool(wins[np.nanargmin(pr)]))
        if has_lat:
            lr_ = lat[rows]
            hyp["faster wins"].append(nw == 1 and np.isfinite(lr_).all() and bool(wins[np.nanargmin(lr_)]))
            if nw == 1 and np.isfinite(lr_).all():
                wi = int(np.flatnonzero(wins)[0])
                for j in range(k):
                    if j == wi or ag[rows[j]] == ag[rows[wi]]:
                        continue
                    a_, b_ = sorted((int(ag[rows[wi]]), int(ag[rows[j]])))
                    ia = wi if int(ag[rows[wi]]) == a_ else j
                    ib = j if ia == wi else wi
                    pairs.setdefault((a_, b_), []).append((ia == wi, lr_[ia] < lr_[ib]))
        if rew is not None and np.isfinite(rew[rows]).all() and nw == k:
            rew_split.append(bool(np.allclose(rew[rows], 1.0 / k, atol=0.02)))
        if is_self[rows].any():
            our_out["informative"] += 1
            our_out["credited"] += int(wins[is_self[rows]].any())
    cons = {h: (r4(np.mean(v)) if v else None) for h, v in hyp.items()}
    out["collided_groups_informative"] = n_inf
    out["collided_groups_blank_response"] = n_blank
    out["collided_groups_response_reward_disagree"] = n_contra
    out["total_rows"] = int(len(rq))
    out.update(collided_rows=n_coll_rows, reward_column=bool(has_rew), max_reward_on_collided_rows=r4(max_rew_coll),
               nobody_groups_with_chosen=n_chosen_coll)
    out["consistency"] = cons
    if rew_split:
        out["reward_eq_1_over_k"] = r4(np.mean(rew_split))
    out["our_collisions_won"] = our_out
    # ---- latency flip evidence (review 4): inside a pair, does the FASTER one win when the order flips?
    flip = None
    num = den = var = 0.0
    used = []
    for (a_, b_), lst in pairs.items():
        arr = np.array(lst, bool)
        fa, sa = arr[arr[:, 1], 0], arr[~arr[:, 1], 0]      # a's wins when a faster / when a slower
        if len(fa) >= 10 and len(sa) >= 10:
            d = fa.mean() - sa.mean()
            w = min(len(fa), len(sa))
            num += w * d
            den += w
            var += w * w * (fa.mean() * (1 - fa.mean()) / len(fa) + sa.mean() * (1 - sa.mean()) / len(sa))
            used.append([int(a_), int(b_), len(fa), len(sa), r4(d)])
    if den > 0:
        dm = num / den
        lo = dm - 1.96 * math.sqrt(var) / den
        flip = {"pairs": used, "win_gain_when_faster": r4(dm), "lo95": r4(lo), "evidence": bool(lo >= 0.5)}
    out["latency_flip_test"] = flip
    # ---- verdict: the most specific hypothesis with >= 95% consistency (n >= 10); '?' when not safe
    verdict = "unknown (too few informative collisions)" if n_inf < 10 else "none consistent (>= 95%)"
    if n_inf >= 10:
        order = ["first position wins", "faster wins", "split/shared (all colliders credited)", "nobody credited",
                 "one winner"]
        ok = [h for h in order if cons.get(h) is not None and cons[h] >= 0.95]
        if "first position wins" in ok and "faster wins" in ok:
            ok = ["first position wins / faster wins (positions follow latency)"] + ok[2:]
        if ok:
            verdict = ok[0]
            if verdict.startswith("split") and rew_split:
                verdict += " -> reward 1/k (split)" if np.mean(rew_split) > 0.95 else " -> full credit each"
            if verdict in ("nobody credited", "faster wins"):       # switching rules: need a strong count too
                v_ = hyp[verdict]
                lo_ = wilson_lo(int(np.sum(v_)), len(v_))
                if lo_ < 0.9:
                    verdict += f"? (only {len(v_)} informative collisions: lower 95% consistency {lo_:.2f} < 0.90)"
            if verdict == "faster wins" and not (flip and flip["evidence"]):
                verdict = "faster wins? (the speed order never flips inside a rival pair, or the faster one does " \
                          "not win more often when it does: a fixed priority looks the same)"
    if verdict == "nobody credited" and not has_rew:
        verdict = ("nobody credited? (no reward column: a split may report response 0 for every collider, so "
                   "'nobody' cannot be proven)")
    if n_contra:
        verdict = (f"? ({n_contra} collided groups have response > 0 with reward 0: response and reward disagree, "
                   f"credit unknown; was: {verdict})")
    if n_blank:
        verdict = f"? ({n_blank} collided groups have blank responses; was: {verdict})"
    if consistent is False:
        verdict = f"? (responses disagree with chosen_item on {1 - out['response_agrees_with_chosen']:.1%} of " \
                  f"uncontested offers; was: {verdict})"
    out["rule"] = verdict
    out["verdict_rule"] = ("most specific hypothesis consistent with >= 95% of >= 10 informative collisions; '?' if "
                           "any collided group has a blank response or responses disagree with chosen_item; 'faster "
                           "wins' also needs the speed order to flip inside a rival pair (win gain lo95 >= 0.5)")
    return out


def sec_families(D, fam_scores, B, rng):
    """5. Which family predicts the simulator's picks: AUC and 2-fold (by user) calibrated log-loss per family, all on
    the SAME rows (those every family scores; a family covering < 30% of the labelled rows is left out of the
    comparison and reported on its own rows)."""
    lab = D["label"]
    ok = np.isfinite(lab)
    users = D["user"]
    fold = (np.unique(users, return_inverse=True)[1] * 2654435761 % 2**32) % 2
    cover = {k: (ok & np.isfinite(s)).sum() / max(ok.sum(), 1) for k, s in fam_scores.items()}
    main = [k for k in fam_scores if cover[k] >= 0.3]
    common = ok.copy()
    for k in main:
        common &= np.isfinite(fam_scores[k])
    res = {}
    for name, s in fam_scores.items():
        m = (common if name in main else ok) & np.isfinite(s)
        if m.sum() < 50 or lab[m].std() == 0:
            continue
        y, z = lab[m], s[m]
        zs = (z - z.mean()) / (z.std() + 1e-12)
        ll = 0.0
        for f in (0, 1):
            tr, te = fold[m] != f, fold[m] == f
            X = np.stack([np.ones(len(zs)), zs], 1)
            b, _ = logistic_fit(X[tr], y[tr])
            p = np.clip(sigmoid(X[te] @ b), 1e-9, 1 - 1e-9)
            ll -= np.sum(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
        base = y.mean()
        ll0 = -np.sum(y * np.log(base) + (1 - y) * np.log(1 - base))
        res[name] = {"n": int(m.sum()), "auc": r4(auc(z, y)), "logloss": r4(ll / len(y)),
                     "logloss_gain_vs_const": r4((ll0 - ll) / len(y)), "compared": name in main}
    cand = [k for k in res if res[k]["compared"]] or list(res)
    best = max(cand, key=lambda k: (res[k]["auc"] or 0)) if cand else None
    return {"families": res, "best": best, "label": D["label_name"]}


def sec_noise(D, B, rng):
    """6. Per-round score and its SE by bootstrap over users. Score = credit / requests (own-only: our pick rate)
    and, with release=all, share = our credit / requests with a pick."""
    out = {}
    cred = D["cred_q"]
    for r in sorted(set(D["round_q"].tolist())):
        m = (D["round_q"] == r) & np.isfinite(cred)
        u = D["user_q"][m]
        c = cred[m]
        uniq, code = np.unique(u, return_inverse=True)
        cu = np.bincount(code, weights=c, minlength=len(uniq))
        nu = np.bincount(code, minlength=len(uniq)).astype(float)
        has_share = D["chosen_known"]
        if has_share:
            pk = np.bincount(code, weights=(D["chosen_q"][m] >= 0).astype(float), minlength=len(uniq))
        W = rng.poisson(1.0, (B, len(uniq))).astype(float)
        rates = (W @ cu) / np.maximum(W @ nu, 1)
        row = {"n_requests": int(m.sum()), "rate": r4(cu.sum() / nu.sum()), "rate_se": r4(rates.std(ddof=1))}
        if has_share:
            shares = (W @ cu) / np.maximum(W @ pk, 1)
            row.update(share=r4(cu.sum() / max(pk.sum(), 1)), share_se=r4(shares.std(ddof=1)))
        out[f"r{r}"] = row
    return out


# ====================================================================================== policy mapping
TWIN_RATE = 0.90        # ROUNDS.md §C2 switch rule 1: rivals offer our best item for >= 90% of users
TWIN_MIN_N = 100


def map_policy(rep):
    """7. Findings -> the advisory POLICY block (always mask), CANDIDATE lines and WORLD, following
    phase2/market/ROUNDS.md §C2 (market-v3 @ 6b5496a2).
    Principle (reviews 1-4): a CANDIDATE off the default is printed only on strong, calibration-free evidence. The
    user model (section 2) never changes the policy: laneA_mask was best under U1-U4 in the C2 grid. Default = `mask`
    (lane A's best item minus items this user rejected or skipped from us), exploration 0 %.
    ADVISORY ONLY (decision #46 after review 5): the POLICY line is ALWAYS `mask`. Possible switches are printed as
    CANDIDATE lines (decide by hand), each with its evidence, its own `do:` and CHECK lines that need outside
    knowledge (rules sheet, data dictionary):
      mnlclone        collisions earn nobody anything, or ONE rival copies our item (latest round; per-user share AND
                      request rate over ALL our users / requests, both lower 95% >= 0.90)
      r1 --fast       the faster answer wins ties (+ flip test) AND our collision rate >= 0.5 (clone-like rivals);
                      never r0 (pure popularity: 0.06-0.10 share)
      --value-col     a value column >= 0, per item, >= 80% covered, not the reward
    Never: future-value bonus, re-offer / learn from 'best family = re-offer', rival penalty / lambda."""
    import shlex
    um = (rep.get("2_user_model") or {}).get("user_model", "unknown")
    pos = rep.get("3_position", {})
    col = rep.get("4_collisions", {})
    fam = rep.get("5_families", {})
    noise = rep.get("6_noise", {})
    inp = rep["input"]
    world, why, switches, cand_reasons = [], [], [], []
    world.append(f"user model {um}" + ("" if um in ("U1", "U2", "U3") else " (uncertain)"))
    if pos.get("available"):
        world.append("position effect (U4)" if pos.get("effect") else "no position effect")
    rule = col.get("rule") if col.get("available") else None
    if col.get("available"):
        world.append(f"our offer shared with a rival {col.get('our_collision_rate')} of requests; collision rule: {rule}")
    elif col.get("hint"):
        world.append(col["hint"])
    best = fam.get("best")
    if best:
        world.append(f"best family {best} (AUC {fam['families'][best]['auc']}; informational)")
    rate_se = max([v.get("rate_se") or 0 for v in noise.values()], default=0)
    if rate_se:
        world.append(f"pick-rate SE {rate_se:.3f}")

    r = (rule or "").lower()
    contra = (col.get("collided_groups_response_reward_disagree") or 0) > 0
    td = col.get("twin_detail") or {}
    lo_s, lo_r = td.get("user_share_lo95"), td.get("request_rate_lo95")
    twin = bool(col.get("available") and not contra and lo_s is not None and lo_r is not None
                and lo_s >= TWIN_RATE and lo_r >= TWIN_RATE and (td.get("our_users") or 0) >= TWIN_MIN_N)
    nobody = bool(col.get("available") and not contra and r == "nobody credited")
    our_coll = col.get("our_collision_rate")
    fastest = bool(col.get("available") and r == "faster wins")
    fastest_cand = fastest and our_coll is not None and our_coll >= FASTEST_COLL_MIN
    vc = inp.get("value_check") or {}
    if contra:
        why.append("collided rows with response > 0 but reward 0: credit unknown -> no collision candidate")
    if fastest and not fastest_cand:
        why.append(f"fastest-wins pattern, but our offer was shared on only {our_coll:.0%} of requests (< "
                   f"{FASTEST_COLL_MIN:.0%}: bot-like rivals): with bots mask beats re-offer (market table), no candidate")
    if vc.get("present") and not vc.get("ok"):
        why.append(f"value column NOT a candidate: {vc.get('why')}")
    if col.get("available") and td and not twin:
        why.append(f"no twin: most-copying rival {col.get('twin_rival')} in round {col.get('twin_round')}: per-user "
                   f"share {td.get('mean_user_share')} (lo95 {lo_s}), request rate {td.get('request_rate')} "
                   f"(lo95 {lo_r}) of ALL our {td.get('our_requests')} requests")
    why.append("POLICY is always mask (decision #46, review 5: the diagnostic is ADVISORY; every switch is a "
               "CANDIDATE a human decides after the outside-knowledge CHECK lines)")
    rung, objective = "mask", "laneA_mask (lane A best minus items this user rejected or skipped)"

    # ---- commands (review r3-6): absolute run.sh path, every argument quoted, the next round and the limit
    def command(rung_, extra=()):
        notes = []
        args = [os.path.join(REPO, "venue", "run.sh"), rung_, inp.get("data_dir") or os.path.expanduser("~/data"),
                inp.get("subs_dir") or os.path.expanduser("~/subs"), "--round", str(max(inp.get("rounds") or [0]) + 1)]
        if rung_ == "mask":        # mask bakes our released rejections into the bundle (venue/run.sh --feedback)
            src = inp.get("response_files") or []
            args += ["--feedback", ",".join(src)]
            fmts = sorted({os.path.splitext(f)[1].lstrip('.') for f in src})
            lab = inp.get("self_label") or "self"
            if inp.get("has_agent_column"):
                if lab != "self":
                    args += ["--self", lab]
            else:
                args += ["--own-only"]
            mask_canon = {"agent", "user_id", "item_id", "response", "event"}
            maps = [f"{k}={v}" for k, v in (inp.get("column_map") or {}).items() if v in mask_canon and v != k]
            maps += [f"event:{w}=accept" for w in sorted(EXTRA_WORDS["pos"])]
            maps += [f"event:{w}=reject" for w in sorted(EXTRA_WORDS["neg"])]
            if maps:
                args += ["--map", ",".join(maps)]
            notes.append(f"feedback format: {'/'.join(fmts) or '?'} (the mask reader takes parquet / csv / tsv); "
                         "CHECK that the build prints 'mask: baked N pairs for M users ...' with N > 0")
        args += list(extra)
        if not inp.get("data_dir"):
            notes.append(f"DATA folder assumed {args[2]} (rerun diagnose with --data DIR to print the real one)")
        c_ = "bash " + " ".join(shlex.quote(x) for x in args)
        if inp.get("limit"):
            c_ += f" --limit {shlex.quote(str(inp['limit']))}"
        else:
            c_ += ' --limit "$L"'
            notes.insert(0, "set the round's time limit FIRST: L=<seconds> (or rerun diagnose with --limit S)")
        return c_, notes

    cmd, notes = command("mask")
    # ---- CANDIDATES (advisory). CHECK lines ask for OUTSIDE knowledge (rules sheet, data dictionary, what the
    # organisers said), never a re-read of numbers the tool already used (review 5)
    cands = []
    if twin or nobody:
        reasons = []
        if nobody:
            reasons.append(f"identical offers earned nobody anything ({col.get('collided_groups_informative')} "
                           f"informative collisions, reward 0)")
        if twin:
            reasons.append(f"ONE rival ({col['twin_rival']}) copies our item in round {col.get('twin_round')}: "
                           f"{td.get('copied_requests')} of ALL {td.get('our_requests')} our requests, mean per-user "
                           f"share {td.get('mean_user_share')} over {td.get('our_users')} users (lo95 {lo_s}/{lo_r})")
        c_cmd, c_notes = command("mnlclone")
        cands.append({"rung": "mnlclone", "label": "mnlclone", "reasons": reasons, "command": c_cmd, "notes": c_notes,
                      "checklist": [
                          f"[ ] the organisers' list of agents / the rules sheet shows {col.get('twin_rival') or 'the rival'} "
                          f"is ANOTHER team's agent, not us under another label (ask them if unsure)",
                          "[ ] the rules sheet says identical offers split or earn nothing (so differentiating pays); "
                          "if they earn full credit each, KEEP mask",
                          f"[ ] rivals are clone-like: our offer was shared on {our_coll:.0%} of requests; the market "
                          f"sweep (ROUNDS §C2) gives mnlclone +0.04 only against a twin, -0.015..-0.03 otherwise"]})
    if fastest_cand:
        c_cmd, c_notes = command("r1", ("--fast",))
        fl = col.get("latency_flip_test") or {}
        cands.append({"rung": "r1 --fast", "label": "r1fast",
                      "reasons": [f"the faster answer was credited on collisions and the flip test agrees (gain "
                                  f"{fl.get('win_gain_when_faster')}, lo95 {fl.get('lo95')}); our offer was shared on "
                                  f"{our_coll:.0%} of requests (>= {FASTEST_COLL_MIN:.0%}: clone-like rivals)"],
                      "command": c_cmd, "notes": c_notes + ["NEVER r0: pure popularity scored 0.06-0.10 share"],
                      "checklist": [
                          "[ ] the rules sheet says the FASTEST answer wins identical offers (not position, not a "
                          "fixed priority); the flip test here is only correlational",
                          f"[ ] rivals are clones of us (our collision rate {our_coll:.2f} >= 0.5 and the organisers "
                          "confirm copy-like rivals): market table C_U1_bots_fastest mask 0.407 / re-offer 0.404 / "
                          "popularity 0.088; C_U2_bots_fastest 0.620 / 0.616 / 0.060; C_U1_clones_fastest 0.338 / "
                          "re-offer 0.576 / 0.104",
                          "[ ] the latency column is the AGENT's answer time per the data dictionary (not the user's "
                          "reaction time, not tied to the item)"]})
    if vc.get("ok"):
        c_cmd, c_notes = command("mask", ("--value-col", "value"))
        cands.append({"rung": "mask --value-col value", "label": "value",
                      "reasons": ["a 'value' column passed the automatic checks (>= 0, per item, >= 80% covered, not "
                                  "the reward)"],
                      "command": c_cmd, "notes": c_notes,
                      "checklist": [
                          "[ ] the organisers' scoring rule says a pick earns the item's value",
                          "[ ] the data dictionary says this 'value' column IS that scored value (not a play count, "
                          "popularity, price or rank)",
                          "[ ] the DATA folder's catalogue.parquet holds the same column, named 'value'"]})
    for c_ in cands:
        c_["rule"] = "advisory: decide by hand after ticking every CHECK line from outside knowledge"
    setting = {"rung": rung, "objective": objective, "explore_pct": 0, "switch_rules": [], "default": True,
               "command": cmd, "note": "; ".join(notes) or None, "checklist": [], "candidates": cands,
               "candidate": next((c_ for c_ in cands if c_["label"] == "mnlclone"), None)}
    return {"world": world, "policy": setting, "why": why}


FASTEST_COLL_MIN = 0.5      # decision #46: fastest-wins is a candidate only against clone-like rivals


def value_check(R, item, resp):
    """Switch rule c needs a real item value (review 5): present, varying, constant per item across users / agents /
    rounds, and not the credit (|corr| with reward, and with response, < 0.9; not equal to the reward)."""
    if "value" not in R:
        return {"present": False, "ok": False}
    v = R["value"]
    f = np.isfinite(v)
    out = {"present": True, "ok": False}
    if f.sum() < 50 or np.nanstd(v) == 0:
        out["why"] = "constant or (almost) empty"
        return out
    # review r3-5: values >= 0, and known for >= 80% of the offered items
    n_items_all = len(np.unique(item))
    cov = len(np.unique(item[f])) / max(n_items_all, 1)
    out.update(coverage=r4(cov), min_value=r4(float(np.nanmin(v))))
    if np.nanmin(v) < 0:
        out["why"] = f"negative values (min {np.nanmin(v):.3g}): not an item value we can multiply p by"
        return out
    if cov < 0.8:
        out["why"] = f"values known for only {cov:.0%} of the offered items (< 80%)"
        return out
    it, vv = item[f], v[f]
    o = np.lexsort((vv, it))
    it, vv = it[o], vv[o]
    starts = np.r_[0, np.flatnonzero(it[1:] != it[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(it)])
    span = np.maximum.reduceat(vv, starts) - np.minimum.reduceat(vv, starts)
    bad = int((span > 1e-9 * (1 + np.abs(np.maximum.reduceat(vv, starts)))).sum())
    if bad:
        out["why"] = f"not constant per item ({bad} items carry several values: per agent / user / round?)"
        return out
    rep_items = int((counts >= 2).sum())
    out["items_seen_twice"] = rep_items
    if rep_items < 50:     # 'constant per item' is vacuous when items are (almost) never seen twice
        out["why"] = f"only {rep_items} items appear more than once: cannot check that values are per item"
        return out
    for nm, other in (("reward", R.get("reward")), ("response", resp)):
        if other is None:
            continue
        g = f & np.isfinite(other)
        if g.sum() >= 50 and np.std(other[g]) > 0:
            c = float(np.corrcoef(v[g], other[g])[0, 1])
            out[f"corr_with_{nm}"] = r4(c)
            if abs(c) >= 0.9 or np.allclose(v[g], other[g]):
                out["why"] = f"looks like the {nm} (corr {c:.2f})"
                return out
    out["ok"] = True
    return out


# ====================================================================================== main
def build(a):
    rng = np.random.default_rng(a.seed)
    colmap = dict(kv.split("=", 1) for kv in a.map)
    R = load_responses(a.responses, colmap)
    vocab = R.pop("_item_vocab", None)
    if vocab is not None and (a.model or a.data or a.sasrec):
        log("string item ids: --model / --data / --sasrec need the dense ids of history.parquet -> skipped")
        a.model = a.data = a.sasrec = None
    # agent labels compared with whitespace stripped and case folded ('Self ' = 'self', review r3-2); the raw label
    # is kept for the printed command
    raw_label = {}
    if "agent" in R:
        norm = np.array([str(x).strip().casefold() for x in R["agent"]], dtype=object)
        for nv, rv in zip(norm, R["agent"]):
            raw_label.setdefault(nv, str(rv).strip())
        R["agent"] = norm
    # sentinel ids (review r3-4): item_id < 0 / null = no offer -> not an offer, never a collision
    sent = R["item_id"] < 0
    n_sentinel = int(sent.sum())
    if n_sentinel:
        R = {k: v[~sent] for k, v in R.items()}
        log(f"dropped {n_sentinel:,} rows without an offer (item_id < 0 or blank)")
        if not len(R["item_id"]):
            raise SystemExit("no row carries an offered item (every item_id is < 0 or blank)")
    # one row per (request, agent, item): the same offer listed twice must not count as a collision (review 6)
    ag0 = R["agent"] if "agent" in R else np.full(len(R["user_id"]), "", dtype=object)
    key = np.array([f"{q}\x1f{g}\x1f{i}" for q, g, i in zip(R["request_id"], ag0, R["item_id"])], dtype=object)
    _, first = np.unique(key, return_index=True)
    n_dup = len(key) - len(first)
    if n_dup:
        keep = np.sort(first)
        R = {k: v[keep] for k, v in R.items()}
        log(f"dropped {n_dup:,} duplicate (request, agent, item) rows")
    n = len(R["user_id"])
    # several rows per request but no agent column: we cannot tell our offer from a rival's (review 7)
    if "agent" not in R:
        cnt = np.unique(R["request_id"], return_counts=True)[1]
        if (cnt > 1).any():
            raise SystemExit(f"{int((cnt > 1).sum()):,} requests have several rows but there is no 'agent' column: "
                             "this looks like a release of every agent's offers. Map the column that names the agent "
                             "(--map their_col=agent) and say which is us (--self NAME)")
    else:
        # one agent offering several items in one request: the request key is wrong (e.g. no request_id column and
        # users seen more than once per round), so offers of different requests would be compared as collisions
        k2 = np.array([f"{q}\x1f{g}" for q, g in zip(R["request_id"], R["agent"])], dtype=object)
        dup2 = len(k2) - len(np.unique(k2))
        if dup2:
            raise SystemExit(f"{dup2:,} rows repeat an (request, agent) pair with a different item: the request key is "
                             "ambiguous" + ("" if "request_id" in COLUMN_MAP.values() else
                                            " (no request_id column: round + user_id is used, and a user appears in "
                                            "several requests of a round)") +
                             ". Map the column that identifies one user-step: --map their_col=request_id")
    # who is us
    me = "self"
    if "agent" in R:
        labels = sorted(set(R["agent"].tolist()))
        me = a.self_name.strip().casefold() if a.self_name else ("self" if "self" in labels else None)
        if me is None:
            raise SystemExit(f"which agent is us? pass --self NAME; agent labels: {labels[:20]}")
        is_self = R["agent"] == me
        if not is_self.any():
            raise SystemExit(f"no rows for agent {me!r}; labels: {labels[:20]}")
    else:
        is_self = np.ones(n, bool)
    release_all = bool((~is_self).any())
    rq_u, rq = np.unique(R["request_id"], return_inverse=True)
    nq = len(rq_u)
    resp = R["response"]
    item = R["item_id"]
    # per-request chosen item: released column, else (release=all) the credited item, else unknown (-2)
    chosen_q = np.full(nq, -2, np.int64)
    has_chosen = "chosen_item" in R and (R["chosen_item"] > -2).any()
    if has_chosen:
        m = R["chosen_item"] > -2
        chosen_q[rq[m]] = R["chosen_item"][m]
    if release_all:
        unk = chosen_q == -2
        chosen_q[unk] = -1
        w = resp > 0
        np.maximum.at(chosen_q, rq[w & unk[rq]], item[w & unk[rq]])
        # a blank response anywhere in a request: 'nobody was credited' cannot be read off the other rows
        blank_q = np.zeros(nq, bool)
        blank_q[rq[~np.isfinite(resp)]] = True
        chosen_q[unk & blank_q & (chosen_q == -1)] = -2
    else:
        # own-only: if we were picked, the chosen item is ours
        w = (resp > 0) & is_self
        chosen_q[rq[w]] = np.where(chosen_q[rq[w]] == -2, item[w], chosen_q[rq[w]])
    # our row per request (first if several)
    si = np.flatnonzero(is_self)
    q_first = np.full(nq, -1, np.int64)
    q_first[rq[si][::-1]] = si[::-1]
    q_self = np.flatnonzero(q_first >= 0)
    our_row = q_first[q_self]
    reward = R.get("reward")
    cred_rows = np.where(np.isfinite(reward), reward, resp) if reward is not None else resp
    D = {"is_self": is_self, "release_all": release_all, "has_chosen": has_chosen,
         "chosen_known": bool(release_all or has_chosen), "rq_rows": rq, "item": item,
         "resp": resp, "reward": reward, "pos": R.get("position", np.full(n, np.nan)), "lat": R.get("latency"),
         "user": R["user_id"], "agent_code": np.unique(R.get("agent", np.zeros(n)).astype(str), return_inverse=True)[1],
         "q_self": q_self, "chosen_q": chosen_q[q_self], "y_q": resp[our_row], "cred_q": cred_rows[our_row],
         "user_q": R["user_id"][our_row], "round_q": R["round"][our_row], "chosen_all": chosen_q,
         "self_label": me, "raw_label": raw_label, "n_sentinel": n_sentinel, "allow_mirror": a.rival_may_mirror,
         "agent_names": np.unique(R.get("agent", np.zeros(n)).astype(str)), "round_rows": R["round"]}
    uor = np.zeros(nq, np.int64)
    uor[rq] = R["user_id"]
    D["user_of_req"] = uor
    if "segment" in R:
        D["segment"] = R["segment"]
        D["segment_q"] = R["segment"][our_row]
    # label for the simulator-identification families: "the user picked this row's item"
    if release_all or has_chosen:
        ch_row = chosen_q[rq]
        D["label"] = np.where(ch_row > -2, (ch_row == item).astype(float), np.nan)
        D["label_name"] = "user picked this offered item (all agents' rows)"
    else:
        D["label"] = np.where(is_self, resp, np.nan)
        D["label_name"] = "our offer taken (own rows)"
    rows_for_fam = np.flatnonzero(np.isfinite(D["label"]))
    log(f"{nq:,} requests, our rows {len(q_self):,}, release={'all' if release_all else 'own'}, "
        f"chosen released={has_chosen}, positions={np.isfinite(D['pos']).any()}")

    # ---------------- histories
    req_hist = None
    hist_rows = [None] * n
    if a.requests:
        by_id, by_ru = load_requests(a.requests)
        req_hist = True
        for k in range(n):
            v = by_id.get(R.get("raw_request_id", R["request_id"])[k]) or by_ru.get((int(R["round"][k]), int(R["user_id"][k])))
            hist_rows[k] = v
        miss = sum(v is None for v in hist_rows)
        if miss:
            log(f"note: {miss:,} rows without a request history")
    D["hist_q"] = [hist_rows[i][0] if hist_rows[i] is not None else None for i in our_row]

    # ---------------- family scores (rows_for_fam)
    fam = {}
    F = rows_for_fam
    p_ours = np.full(n, np.nan)
    if "p" in R:
        p_ours = R["p"] if np.isfinite(R["p"]).all() else np.where(is_self, R["p"], np.nan)
    if a.offers:
        op = load_offers(a.offers)
        got = np.array([op.get((int(u), int(i)), np.nan) if s else np.nan for u, i, s in
                        zip(R["user_id"], item, is_self)])
        p_ours = np.where(np.isfinite(p_ours), p_ours, got)
        log(f"--offers: p for {np.isfinite(got).sum():,} of our rows")
    x_all = None
    if "p" in R and np.isfinite(R["p"]).all() and release_all:
        x_all = to_logit(R["p"])          # p given for every offered item (e.g. scored by us after the release)
    if np.isfinite(p_ours).any():
        fam["our_p"] = np.where(np.isfinite(p_ours), to_logit(np.where(np.isfinite(p_ours), p_ours, 0.5)), np.nan)
    # popularity
    pop = None
    if a.data:
        hp = None
        for c in (a.data, os.path.join(a.data, "public")):
            if os.path.isfile(os.path.join(c, "history.parquet")):
                hp = os.path.join(c, "history.parquet")
        if hp:
            t = _read_table(hp)
            cl = t["item_id"][np.asarray(t["clicked"]) > 0].astype(np.int64)
            pop = np.bincount(cl, minlength=int(max(item.max(), cl.max())) + 1).astype(float)
    if pop is not None:
        fam["popularity"] = np.log1p(pop[np.clip(item, 0, len(pop) - 1)]) * np.where(item < len(pop), 1, 0)
    else:   # out-of-fold counts of picks in the released rows (no leak: the other half of the users)
        uf = (np.unique(R["user_id"], return_inverse=True)[1] * 2654435761 % 2**32) % 2
        s = np.zeros(n)
        lab = np.nan_to_num(D["label"])
        for f in (0, 1):
            c = np.bincount(item[uf != f], weights=lab[uf != f], minlength=int(item.max()) + 1)
            s[uf == f] = np.log1p(c[item[uf == f]])
        fam["popularity(oof picks)"] = s
    if req_hist:
        ro = np.full(n, np.nan)
        for k in F:
            v = hist_rows[k]
            if v is None:
                continue
            h = v[0]
            ro[k] = 2.0 if (h and h[-1] == item[k]) else (1.0 if item[k] in h else 0.0)
        fam["reoffer_last"] = ro
    model = None
    if a.model:
        model = load_model(a.model)
        import offer
        offer.set_model(model)
        hs = [[(i, t, 1) for i, t in zip(*hist_rows[k])] if hist_rows[k] is not None else [] for k in F]
        sc = np.full(n, np.nan)
        t1 = time.time()
        CH = 20000
        for s0 in range(0, len(F), CH):
            idx = F[s0:s0 + CH]
            p = model.score(hs[s0:s0 + CH], item[idx][:, None])[:, 0]
            sc[idx] = np.where(np.isfinite(p), to_logit(np.clip(np.where(np.isfinite(p), p, 0.5), 0, 1)), np.nan)
        fam["laneA"] = sc
        log(f"lane A scored {len(F):,} rows in {time.time() - t1:.1f}s")
    if a.sasrec:
        try:
            sys.path[:0] = [os.path.join(REPO, "phase2", "sasrec")]
            import sasrec_np as SN
            mn = SN.load(a.sasrec)
            hs = [[(i, t, 1) for i, t in zip(*hist_rows[k])] if hist_rows[k] is not None else [] for k in F]
            sc = np.full(n, np.nan)
            z = SN.score(mn, hs, item[F][:, None])[:, 0]
            sc[F] = to_logit(np.clip(z, 0, 1))
            fam["sasrec"] = sc
        except Exception as e:      # optional family
            log(f"sasrec family skipped: {type(e).__name__}: {e}")

    rep = {REPORT_MARKER: 1,
           "input": {"responses": a.responses, "response_files": list(LOADED_FILES), "rows": n, "requests": nq,
                     "release": "all" if release_all else "own", "self_label": raw_label.get(me, me), "sentinel_rows_dropped": n_sentinel, "schema_warnings": list(SCHEMA_WARN),
                     "agents": [raw_label.get(x, x) for x in sorted(raw_label)], "limit": a.limit,
                     "data_dir": os.path.abspath(a.data) if a.data else None,
                     "subs_dir": os.path.abspath(os.path.expanduser(a.subs)) if a.subs else None, "has_agent_column": "agent" in R,
                     "chosen_released": has_chosen, "positions": bool(np.isfinite(D["pos"]).any()),
                     "latency": bool(D["lat"] is not None and np.isfinite(D["lat"]).any()),
                     "reward": reward is not None, "rounds": sorted(set(R["round"].tolist())),
                     "unknown_responses": int((~np.isfinite(resp)).sum()),
                     "value_check": value_check(R, item, resp),
                     "duplicates_dropped": int(n_dup), "column_map": dict(COLUMN_MAP)}}
    rep["1_no_pick"] = sec_nopick(D, req_hist)
    log("1 done")
    # x for the user-model test: our p, else lane A, else nothing
    xsrc = "our_p" if "our_p" in fam and np.isfinite(fam["our_p"][our_row]).mean() > 0.9 else (
        "laneA" if "laneA" in fam else None)
    if xsrc:
        x = fam[xsrc][our_row]
        m = np.isfinite(x) & np.isfinite(D["y_q"])
        if m.sum() >= 100 and np.nanstd(D["y_q"][m]) > 0:
            um = sec_usermodel(x[m], D["y_q"][m], D["user_q"][m], a.boot, rng)
            um["x_source"] = xsrc
            rep["2_user_model"] = um
        else:
            rep["2_user_model"] = {"skipped": f"only {int(m.sum())} of our rows with p and a known response"}
    else:
        rep["2_user_model"] = {"skipped": "no predicted p: pass --offers with a p column, a p column, or --model"}
    if x_all is None and "laneA" in fam and np.isfinite(fam["laneA"]).mean() > 0.95:
        x_all, xa_src = fam["laneA"], "laneA"
    else:
        xa_src = "p column"
    chc = sec_choice(D, x_all, max(a.boot // 2, 50), rng)
    chc["x_source"] = xa_src if chc.get("available") else None
    rep["2_user_model"]["choice_set"] = chc
    own_v = rep["2_user_model"].get("user_model")
    rep["2_user_model"]["user_model_own_rows"] = own_v
    if chc.get("available"):
        rep["2_user_model"]["user_model"] = chc["user_model"]
        rep["2_user_model"]["verdict_from"] = "choice set (2b)"
    else:
        rep["2_user_model"]["verdict_from"] = "own rows (2a)"
    log("2 done")
    x_rows = x_all if x_all is not None else (fam.get(xsrc) if xsrc else None)
    rep["3_position"] = sec_position(D, x_rows, a.boot, rng)
    rep["4_collisions"] = sec_collisions(D)
    log("3-4 done")
    rep["5_families"] = sec_families(D, fam, a.boot, rng)
    if model is not None and len(F) >= 200 and not a.no_refit:
        Fr = F
        if len(F) > REFIT_MAX_ROWS:                 # review item 8: refit on a user-sampled subset
            uu, uc = np.unique(R["user_id"][F], return_inverse=True)
            Fr = F[rng.random(len(uu))[uc] < REFIT_MAX_ROWS / len(F)]
        rep["5_families"]["refit_laneA"] = refit(model, Fr, hist_rows, item, D["label"], R["user_id"], a.refit_out)
        rep["5_families"]["refit_laneA"]["subsampled_from"] = int(len(F))
    log("5 done")
    rep["6_noise"] = sec_noise(D, max(a.boot, 200), rng)
    rep["7_policy"] = map_policy(rep)
    rep["elapsed_s"] = round(time.time() - T0, 1)
    try:
        import resource
        rep["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0)
    except Exception:
        rep["peak_rss_mb"] = None
    return rep


REFIT_MAX_ROWS = 50000


def refit(model, F, hist_rows, item, label, users, out_dir):
    """Quick 'refit lane A on the simulator's choices' (informational; it never changes the policy line): same 15
    lane A features of (history, offered item), label = the user picked it; 2-fold CV by user for the AUC; with
    --refit-out DIR, a native model (venue_offer.export_native) that `run.sh <rung> ... --from DIR` can ship."""
    import copy
    from toolkit import gbdt
    import offer
    hs = [[(i, t, 1) for i, t in zip(*hist_rows[k])] if hist_rows[k] is not None else [] for k in F]
    cand = np.where(item[F] < model.n_items, item[F], -1)[:, None]
    if hasattr(model, "_hb") and hasattr(model, "_X"):       # scorer v2: HistBatch + typed feature matrix
        X = model._X(model.st, model._hb(hs), cand)
    else:                                                     # scorer v1 (older checkpoints)
        H, N = offer.pad_histories(model._known(hs), offer.HL, model.cfg["use_neg"])
        X = model._matrix(model._features(model.st, H, cand, N))
    y = label[F].astype(np.float32)
    fold = (np.unique(users[F], return_inverse=True)[1] * 2654435761 % 2**32) % 2
    prm = dict(num_leaves=15, min_data_in_leaf=100, learning_rate=0.05, feature_fraction=0.8)
    pred = np.zeros(len(y))
    its = []
    for f in (0, 1):
        tr, te = fold != f, fold == f
        # inner early stopping on a slice of the training fold
        inner = (np.arange(tr.sum()) % 5) == 0
        Xt, yt = X[tr], y[tr]
        m = gbdt.fit(Xt[~inner], yt[~inner], Xt[inner], yt[inner], device="cpu", params=prm, rounds=600,
                     early_stop=50)
        its.append(m[2])
        pred[te] = gbdt.predict(m, X[te])
    base_p = model.score([hs[k] for k in range(len(F))], cand)[:, 0]
    out = {"n": int(len(y)), "cv_auc_refit": r4(auc(pred, y)), "auc_laneA_asis": r4(auc(np.nan_to_num(base_p, nan=-1), y)),
           "trees": its}
    if out_dir:
        if getattr(model, "task", "binary") != "binary":
            # a typed (multiclass) scorer cannot take a binary 'picked' booster in place: report only
            out["saved"] = None
            out["note"] = f"--refit-out skipped: the model is a {model.task} typed scorer (refit is informational)"
            return out
        full = gbdt.fit(X, y, None, None, device="cpu", params=dict(prm, n=max(int(np.mean(its)), 20)), rounds=600)
        m2 = copy.copy(model)
        m2.gbdt = full
        if getattr(model, "gbdt_bag", None) is not None:
            m2.gbdt_bag = [full]
        os.makedirs(out_dir, exist_ok=True)
        import venue_offer as vo
        vo.export_native(m2, out_dir)               # native files: `run.sh policy|calibrate ... --from out_dir`
        out["saved"] = os.path.join(out_dir, "model_meta.json")
    return out


# ====================================================================================== report
def fmt(v, d=3):
    return "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def print_policy(rep, P=print):
    """Decision #46 order: the POLICY word alone, its do:, each CANDIDATE with its CHECK lines, then WORLD and why."""
    pol = rep["7_policy"]
    s = pol["policy"]
    P(f"POLICY: {s['rung']} (DEFAULT)")
    P(f"   do: {s['command']}")
    if s.get("note"):
        P(f"   note: {s['note']}")
    for cd in s.get("candidates") or []:
        P(f"CANDIDATE {cd['rung']} (decide by hand; advisory, NOT the policy): " + "; ".join(cd["reasons"]))
        P(f"   do (only if every CHECK is ticked): {cd['command']}")
        for nt in cd.get("notes") or []:
            P(f"   note: {nt}")
        for line in cd["checklist"]:
            P(f"   CHECK {line}")
    P("WORLD: " + "; ".join(pol["world"]))
    P("   why: " + "; ".join(pol["why"]))


def print_report(rep):
    P = print
    i = rep["input"]
    P("=" * 100)
    print_policy(rep, P)
    P("-" * 100)
    cm = i.get("column_map") or {}
    P(f"ROUND DIAGNOSTIC  rows {i['rows']:,}  requests {i['requests']:,}  release={i['release']}  "
      f"chosen={i['chosen_released']}  positions={i['positions']}  latency={i['latency']}  rounds {i['rounds']}")
    P("COLUMNS  " + "  ".join(f"{k}->{v}" for k, v in cm.items()) +
      (f"   ({i['duplicates_dropped']} duplicate rows dropped)" if i.get("duplicates_dropped") else ""))
    a = rep["1_no_pick"]
    segtxt = []
    for name, rows in a["segments"].items():
        if name == "round" and len(rows) < 2:
            continue
        segtxt.append(name + ": " + "  ".join(f"{r['segment']} n={r['n']} ours={fmt(r['our_pick_rate'])}"
                                             f"{' nopick=' + fmt(r['no_pick_rate']) if r['no_pick_rate'] is not None else ''}"
                                             for r in rows))
    P(f"1 NO-PICK  {fmt(a['no_pick_rate'])} ({a['no_pick_basis']});  our pick rate {fmt(a['our_pick_rate'])}")
    for s in segtxt:
        P("   " + s)
    u = rep["2_user_model"]
    if "skipped" in u:
        P(f"2 USER MODEL  skipped: {u['skipped']}")
    else:
        P(f"2 USER MODEL  x = logit({u['x_source']}), n={u['n']:,}.  calibration (pred -> obs per decile):")
        P("   " + "  ".join(f"{fmt(b['pred'], 2)}>{fmt(b['obs'], 2)}" for b in u["bins"]))
        P(f"   2a own rows: AIC logistic {fmt(u['logistic']['aic'], 1)} (b={fmt(u['logistic']['b'], 2)})  step "
          f"{fmt(u['step']['aic'], 1)} ({fmt(u['step']['p_below'], 2)}->{fmt(u['step']['p_above'], 2)})  ramp "
          f"{fmt(u['ramp']['aic'], 1)} (floor {fmt(u['ramp']['floor'], 2)} ceiling {fmt(u['ramp']['ceiling'], 2)} "
          f"CI90 {u['ramp']['ceiling_ci90']})")
        P(f"      dAIC logit-step {fmt(u['d_aic_logistic_minus_step'], 1)} CI90 {u['d_aic_ci90']}  logit-ramp "
          f"{fmt(u['d_aic_logistic_minus_ramp'], 1)} CI90 {u['d_aic_ramp_ci90']}  -> {u['shape']} => "
          f"{u['user_model_own_rows']}")
        c2 = u["choice_set"]
        if c2.get("available"):
            P(f"   2b choice set (x={c2['x_source']}, {c2['n_requests']:,} requests): AIC " +
              "  ".join(f"{k} {fmt(v, 1)}" for k, v in c2["aic"].items()) +
              f"  gap {fmt(c2['aic_gap'], 1)} CI90 {c2['aic_gap_ci90']} => {c2['user_model']}")
        else:
            P(f"   2b choice set: n/a ({c2.get('why')})")
        P(f"   USER MODEL => {u['user_model']}  (from {u['verdict_from']}; U1|U2 = not separable; informational: "
          "it never moves the policy)")
    p = rep["3_position"]
    if p.get("available"):
        P(f"3 POSITION  " + "  ".join(
            f"pos{b['position']}:" + (fmt(b['pick_rate']) if 'pick_rate' in b else f"x{fmt(b['ratio'], 2)}")
            for b in p["by_position"]) +
          f"  chi2 {fmt(p['chi2'], 1)} df {p['df']} p={p['p_value']}  => {'EFFECT (U4)' if p['effect'] else 'none'}"
          f"  [{p['basis']}]")
    else:
        P("3 POSITION  not released")
    c = rep["4_collisions"]
    if c.get("available"):
        P(f"4 COLLISIONS  any {fmt(c['any_collision_rate'])}  ours {fmt(c['our_collision_rate'])}  informative groups "
          f"{c['collided_groups_informative']}  we won {c['our_collisions_won']['credited']}/"
          f"{c['our_collisions_won']['informative']}")
        P("   consistent: " + "  ".join(f"{k} {fmt(v, 2)}" for k, v in c["consistency"].items() if v is not None) +
          f"  => {c['rule']}")
        if c.get("twin_rival") is not None:
            P(f"   twin test (one rival at a time): {c['twin_rival']} copies our item {fmt(c['twin_rate'])} of "
              f"{c['twin_n']} requests, lower 95% {fmt(c['twin_rate_lo95'])} (switch needs >= {TWIN_RATE})"
              + (f";  latency flip test: {c['latency_flip_test']}" if c.get("latency_flip_test") else ""))
    else:
        P(f"4 COLLISIONS  {c.get('note')}{'; ' + c['hint'] if c.get('hint') else ''}")
    f = rep["5_families"]
    P(f"5 SIMULATOR ID  label: {f['label']}")
    P("   " + "  ".join(f"{k}: AUC {fmt(v['auc'])} LLgain {fmt(v['logloss_gain_vs_const'], 4)}"
                        for k, v in sorted(f["families"].items(), key=lambda kv: -(kv[1]["auc"] or 0))) +
      f"  => best {f['best']}")
    if "refit_laneA" in f:
        r = f["refit_laneA"]
        P(f"   refit lane A on the simulator's picks: CV AUC {fmt(r['cv_auc_refit'])} vs as-is {fmt(r['auc_laneA_asis'])}"
          f"{'  saved ' + r['saved'] if r.get('saved') else ''}")
    nz = rep["6_noise"]
    P("6 NOISE  " + "  ".join(
        f"{k}: rate {fmt(v['rate'])}±{fmt(v['rate_se'])}" + (f" share {fmt(v['share'])}±{fmt(v['share_se'])}"
                                                            if 'share' in v else '') for k, v in nz.items()))
    se = max([v.get("rate_se") or 0 for v in nz.values()], default=0)
    P(f"   rate = credit / requests (the H1 score); SE by bootstrap over users. A change BETWEEN two rounds is noise "
      f"unless it exceeds sqrt(2) x 2 SE = {2.83 * se:.3f}")
    P(f"(elapsed {rep['elapsed_s']}s, peak memory {rep.get('peak_rss_mb')} MB)")
    P("=" * 100)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("responses", nargs="+", help="file(s), glob(s) or folder(s) of released responses")
    ap.add_argument("--offers", action="append", default=[], help="our offers CSV(s) (user_id,item_id[,...,p])")
    ap.add_argument("--model", default=None, help="lane A bundle folder (native model files) or a .pkl checkpoint")
    ap.add_argument("--requests", action="append", default=[], help="requests.jsonl file / glob / folder")
    ap.add_argument("--data", default=None, help="folder with history.parquet (popularity family)")
    ap.add_argument("--sasrec", default=None, help="optional sasrec_np .npz (needs phase2/sasrec/sasrec_np.py)")
    ap.add_argument("--self", dest="self_name", default=None, help="our agent label (default 'self')")
    ap.add_argument("--map", action="append", default=[], help="venue_col=canonical (repeatable)")
    ap.add_argument("--json", default=None, help="write the full report here (default $VENUE_WORK/logs/diagnose.json)")
    ap.add_argument("--refit-out", default=None, help="save the lane A refit as native model files in DIR "
                                                       "(needs --model; then run.sh policy|calibrate --from DIR)")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--guard", action="store_true", help="refuse reads outside the given paths (run.sh sets it)")
    ap.add_argument("--no-refit", action="store_true", help="skip the lane A refit (it runs on <= 50k sampled rows)")
    ap.add_argument("--pos-words", default="", help="extra response words meaning 'took the offer' (comma list)")
    ap.add_argument("--neg-words", default="", help="extra response words meaning 'did not take it' (comma list)")
    ap.add_argument("--limit", default=None, help="the next round's time limit in s (printed into the do: command)")
    ap.add_argument("--subs", default=None, help="bundle parent folder for the do: command (default ~/subs)")
    ap.add_argument("--rival-may-mirror", action="store_true",
                    help="allow a rival that offers our item on > 99%% of requests (a real exact twin, not us)")
    a = ap.parse_args(argv)
    global T0
    T0 = time.time()
    COLUMN_MAP.clear()
    LOADED_FILES.clear()
    SCHEMA_WARN.clear()
    EXTRA_WORDS["pos"] = {w.strip().lower() for w in a.pos_words.split(",") if w.strip()}
    EXTRA_WORDS["neg"] = {w.strip().lower() for w in a.neg_words.split(",") if w.strip()}
    out = a.json or os.path.join(os.environ.get("VENUE_WORK", os.path.expanduser("~/venue_work")), "logs",
                                 "diagnose.json")
    try:                           # review 9: every failure ends with the same instruction, never a bare traceback
        # globs become explicit file lists BEFORE the guard (review 7), so the guard allows exactly those files
        def expand(lst):
            out_ = []
            for s in lst:
                out_ += _expand(s) or ([s] if not any(c in s for c in "*?[") else [])
            return out_
        a.responses, a.offers, a.requests = expand(a.responses), expand(a.offers), expand(a.requests)
        if not a.responses:
            raise SystemExit("the responses argument matches no file")
        if a.guard:
            install_guard(a, out)
        a.responses = a.responses if len(a.responses) > 1 else a.responses[0]
        rep = build(a)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(rep, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    except SystemExit as e:
        if isinstance(e.code, int) or e.code is None:
            raise
        raise SystemExit(f"DIAGNOSE STOPPED: {e.code}\n{KEEP_MSG}") from None
    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stderr)
        raise SystemExit(f"DIAGNOSE CRASHED: {type(e).__name__}: {e}\n{KEEP_MSG}") from None
    if not a.quiet:
        print_report(rep)
    print(f"json: {out}")
    return rep


if __name__ == "__main__":
    main()
