#!/usr/bin/env python3
"""Local stand-in for `sudo check-submission`: unzip model.zip, import solution.predict in a FRESH process whose cwd
is the zip folder (as at the venue), with HOME an empty folder and TMPDIR under /tmp, run it on DATA_DIR under a
wall-clock timeout, and verify what was yielded against a RAW read of catalog.csv / x_pred.csv (stdlib csv, its own
timestamp parser; not the solution's reader).
READ-ONLY PROOF: the venue file system is read-only except /tmp. After the run every file created or modified since
the start under the zip folder, DATA_DIR, the child's HOME and the python's site-packages is listed; any such write
FAILS the check (except solution.py's own .pyc, which python writes before solution.py runs and silently skips on a
read-only file system: reported as tolerated).

  python venue/solution/check_local.py model.zip DATA_DIR [--timeout 240] [--batch-size 256] [--keep DIR]
         [--hook FILE] [--env K=V ...] [--json OUT] [--item-col itemID] [--rowid-col rowid] [--ts-col timestamp]

The child appends every yielded batch to a file as soon as it is yielded (as the scorer saves it), so a timeout or a
crash still leaves the earlier batches, as at the venue. Checks (all must hold for CHECK PASS):
  - every batch is a list of (rowid, itemID) tuples; no duplicate rowid value (FATAL at the venue)
  - every non-null rowid of x_pred.csv is covered (missing rows score 0)
  - every itemID is a catalogue item (FATAL at the venue). DEFAULT (organisers' README: "both strings"): itemID and
    rowid must be str, exactly equal to a catalog.csv / x_pred.csv cell; duplicates by exact text.
    --typed: the pandas.read_csv-typed view instead (7 == 7.0; '1' and '01' in an int column are one rowid).
    Both views are reported (not_in_pandas_typed, not_in_raw_text).
  - every itemID is valid at its row's time ([valid_from, valid_to), empty = open): invalid count must be 0, except
    rows at a time when no catalogue item at all is valid (counted separately; they score 0 whatever we yield)
  - finished before the timeout; wall time and time to the first batch reported
--hook FILE copies FILE into the unzipped folder as _test_hook.py (tests only). --nest puts the zip content into a
single sub-folder and solution.py at the top (the "folder inside the zip" layout).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone

CHILD = r'''
import json, os, sys, time, traceback
t0 = time.time()
sys.path.insert(0, sys.argv[1])
out = open(sys.argv[3], "w")
def note(**k):
    out.write(json.dumps(k) + "\n"); out.flush(); os.fsync(out.fileno())
try:
    import solution
    note(kind="imported", t=time.time() - t0)
    for b in solution.predict(sys.argv[2], batch_size=int(sys.argv[4])):
        note(kind="batch", t=time.time() - t0, rows=[[x[0], x[1]] if isinstance(x, tuple) and len(x) == 2 else
                                                      repr(x) for x in b],
             is_list=isinstance(b, list), pairs=all(isinstance(x, tuple) and len(x) == 2 for x in b))
    note(kind="end", t=time.time() - t0)
except BaseException:
    note(kind="crash", t=time.time() - t0, tb=traceback.format_exc()[-3000:])
    raise
'''
NULLS = {"", "none", "null", "na", "n/a", "nan", "nat", "<na>", "-", "--"}


def raw_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        r = csv.reader(fh)
        hdr = [h.replace("\ufeff", "").strip().strip("\"'").strip() for h in next(r)]
        rows = [row for row in r if row]
    return hdr, rows


def col_index(hdr, name):
    """Case-insensitive header lookup (quotes / whitespace / BOM already stripped)."""
    low = [h.lower() for h in hdr]
    return low.index(name.lower())


def pandas_col(path, name):
    """The column as pandas.read_csv types it (None if pandas is missing): what a pandas-based grader holds."""
    try:
        import pandas as pd
    except Exception:  # noqa: BLE001
        return None
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).replace("\ufeff", "").strip().strip("\"'").strip() for c in df.columns]
    return df[df.columns[col_index(list(df.columns), name)]].tolist()


def canon(v):
    """Comparable id: numbers by value (7 == 7.0), text exact. None for null."""
    if v is None or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, bool):
        return ("s", str(v))
    if isinstance(v, (int, float)):
        return ("n", int(v)) if float(v).is_integer() else ("n", float(v))
    return ("s", v)


def ts(cell):
    """Independent parser: None for null; seconds (ms if that is a 1990-2100 date); +inf past 2100; ISO text."""
    if cell is None or cell.strip().lower() in NULLS:
        return None
    s = cell.strip()
    try:
        x = float(s)
        if x > 4.1e9 and 6.3e8 <= x / 1e3 <= 4.1e9:
            return x / 1e3
        return float("inf") if x > 4.1e9 else x
    except ValueError:
        pass
    try:
        d = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
        d = d if d.tzinfo else d.replace(tzinfo=timezone.utc)
        x = d.timestamp()
        return float("inf") if x > 4.1e9 else x
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("data")
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--keep", default=None)
    ap.add_argument("--hook", default=None)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--json", default=None)
    ap.add_argument("--nest", action="store_true")
    ap.add_argument("--item-col", default="itemID")
    ap.add_argument("--rowid-col", default="rowid")
    ap.add_argument("--ts-col", default="timestamp")
    ap.add_argument("--typed", action="store_true", help="membership by pandas-typed value (not the README's str rule)")
    a = ap.parse_args()
    data = os.path.abspath(a.data)
    work = os.path.join(os.environ.get("VENUE_WORK") or os.path.expanduser("~/venue_work"), "check")
    os.makedirs(work, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="check_sub_", dir=work)      # NOT under /tmp: writes into it are detected
    ctmp = tempfile.mkdtemp(prefix="check_tmp_", dir="/tmp")   # the child's TMPDIR (allowed) + the yielded batches
    home = os.path.join(tmp, "home")
    os.makedirs(home)
    d = a.keep or os.path.join(tmp, "sub")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with zipfile.ZipFile(a.zip) as z:
        names = z.namelist()
        z.extractall(os.path.join(d, "model") if a.nest else d)
    if a.nest:                                  # weights in a sub-folder, solution.py at the top
        shutil.move(os.path.join(d, "model", "solution.py"), os.path.join(d, "solution.py"))
    print(f"zip: {len(names)} files, {os.path.getsize(a.zip) / 1e6:.1f} MB; solution.py at the zip root: "
          f"{'solution.py' in names}{' (nested layout test)' if a.nest else ''}")
    ok = "solution.py" in names
    if a.hook:
        shutil.copy(a.hook, os.path.join(d, "_test_hook.py"))
    cwd = d                                     # the venue: the zip folder is the cwd and on sys.path
    outf = os.path.join(ctmp, "yielded.jsonl")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE")
           and not k.startswith("SOLUTION_")}
    env.update(HOME=home, TMPDIR=ctmp)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    import sysconfig
    roots = [d, data, home] + sorted({sysconfig.get_paths()[k] for k in ("purelib", "platlib")})
    for r in (d, home):                         # read-only for non-root users (root ignores it: the scan decides)
        for dp, dn, fn in os.walk(r):
            for x in fn:
                os.chmod(os.path.join(dp, x), 0o444)
            os.chmod(dp, 0o555)
    time.sleep(1.1)                             # mtime granularity
    t0 = time.time()
    p = subprocess.Popen([sys.executable, "-c", CHILD, d, data, outf, str(a.batch_size)], cwd=cwd, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        log, _ = p.communicate(timeout=a.timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        p.kill()
        log, _ = p.communicate()
        timed_out = True
    wall = time.time() - t0
    writes, tolerated = [], []                  # files created / modified during the run outside /tmp
    for r in roots:
        for dp, dn, fn in os.walk(r):
            for x in fn:
                q = os.path.join(dp, x)
                try:
                    st = os.lstat(q)
                except OSError:
                    continue
                if max(st.st_mtime, st.st_ctime) >= t0 - 0.5:
                    (tolerated if (x.startswith("solution.") and x.endswith(".pyc")) else writes).append(q)
    recs = [json.loads(x) for x in open(outf) if x.strip()] if os.path.exists(outf) else []
    batches = [r for r in recs if r["kind"] == "batch"]
    crash = [r for r in recs if r["kind"] == "crash"]
    ended = any(r["kind"] == "end" for r in recs)
    # raw reference
    if os.path.exists(os.path.join(data, "catalog.csv")):
        hdr, rows = raw_csv(os.path.join(data, "catalog.csv"))
    else:                                       # parquet-only round: raw cells as text
        import pyarrow.parquet as pq
        tb = pq.read_table(os.path.join(data, "catalog.parquet"))
        hdr = tb.column_names
        cols = [["" if v is None else str(v) for v in tb.column(c).to_pylist()] for c in hdr]
        rows = [list(r) for r in zip(*cols)]
    ii, fi, ti = col_index(hdr, a.item_col), col_index(hdr, "valid_from"), col_index(hdr, "valid_to")
    # the grader's view: pandas-typed values (rows aligned with the csv module: both skip blank lines)
    catp = os.path.join(data, "catalog.csv")
    typed = pandas_col(catp, a.item_col) if os.path.exists(catp) else None
    if typed is not None and len(typed) != len(rows):
        print(f"!! pandas read {len(typed)} catalogue rows, csv {len(rows)}: typed check skipped")
        typed = None
    # windows keyed three ways: exact raw cell, ASCII int value of the cell, pandas-typed value
    win = {}
    for k, r in enumerate(rows):
        cell = r[ii]
        f, e = ts(r[fi]), ts(r[ti])
        w = (float("-inf") if f is None else f, float("inf") if e is None else e)
        keys = [("raw", cell)]
        c = cell.strip()
        if c.isascii() and c.lstrip("+-").isdigit():
            keys.append(("int", int(c)))
        if typed is not None and canon(typed[k]) is not None:
            keys.append(("typed", canon(typed[k])))
        for key in keys:
            win.setdefault(key, []).append(w)
    import bisect
    merged = {}
    for key, ws in win.items():                 # independent merge of overlapping windows, then bisect per row
        out = []
        for f, e in sorted(ws):
            if f >= e:
                continue
            if out and f <= out[-1][1]:
                out[-1][1] = max(out[-1][1], e)
            else:
                out.append([f, e])
        merged[key] = ([w[0] for w in out], [w[1] for w in out])
    allw = []
    for f, e in sorted((f, e) for key, (fs_, es_) in merged.items() if key[0] == "raw" for f, e in zip(fs_, es_)):
        if allw and f <= allw[-1][1]:
            allw[-1][1] = max(allw[-1][1], e)
        else:
            allw.append([f, e])
    merged[("any", None)] = ([w[0] for w in allw], [w[1] for w in allw])

    def is_valid(key, t):
        fs, es = merged[key]
        j = bisect.bisect_right(fs, t) - 1
        return j >= 0 and t < es[j]
    xp = os.path.join(data, "x_pred.csv")
    xh, xr = raw_csv(xp)
    ri, tsi = col_index(xh, a.rowid_col), col_index(xh, a.ts_col)
    xtyped = pandas_col(xp, a.rowid_col)
    if xtyped is None or len(xtyped) != len(xr):        # no pandas: integers by value, other text exact
        def emu(c):
            try:
                return int(c.strip()) if c.strip().isascii() else c
            except ValueError:
                try:
                    f = float(c.strip())
                    return f if c.strip().isascii() else c
                except ValueError:
                    return c
        xtyped = [None if r[ri].strip().lower() in NULLS else emu(r[ri]) for r in xr]
    t_of, null_rowid, null_t, raw_dup_values = {}, 0, 0, 0
    for r, v in zip(xr, xtyped):
        k = canon(v) if a.typed else ("s", r[ri])          # README: rowids are strings, compared exactly
        if k is None or r[ri].strip().lower() in NULLS:
            null_rowid += 1
            continue
        t = ts(r[tsi])
        null_t += t is None
        if k in t_of:
            raw_dup_values += 1
        t_of.setdefault(k, t)
    pq_kind = None
    pqf = os.path.join(data, "catalog.parquet")
    if os.path.exists(pqf):
        try:
            import pyarrow.parquet as pq
            pq_kind = str(pq.read_schema(pqf).field(a.item_col).type)
        except Exception as e:  # noqa: BLE001
            pq_kind = f"unreadable ({type(e).__name__})"
    seen, dups, not_cat, invalid, bad_shape, unknown_row, no_time = set(), 0, 0, 0, 0, 0, 0
    not_raw, not_typed = 0, 0
    invalid_dead = 0                            # an invalid row is excused only if NO catalogue item is valid then
    kinds = {"item": set(), "rowid": set()}
    n_rows = 0
    for b in batches:
        if not b["is_list"] or not b["pairs"]:
            bad_shape += 1
        for pair in b["rows"]:
            n_rows += 1
            if not isinstance(pair, list) or len(pair) != 2:
                bad_shape += 1
                continue
            rid, item = pair
            kinds["item"].add(type(item).__name__)
            kinds["rowid"].add(type(rid).__name__)
            if a.typed:                             # duplicates by the typed value: '1' and '01' as int collide
                rkey = canon(rid)
            else:                                   # README: a str, exactly a raw x_pred cell
                rkey = ("s", rid) if isinstance(rid, str) else ("not-a-str", repr(rid))
            if rkey in seen:
                dups += 1
            seen.add(rkey)
            if rkey not in t_of:
                unknown_row += 1
            if isinstance(item, str):
                raw_key = ("raw", item)
            elif isinstance(item, int) and not isinstance(item, bool):
                raw_key = ("int", item)
            else:
                raw_key = None
            raw_key = raw_key if raw_key in merged else None
            if raw_key is None:
                not_raw += 1
            typed_key = ("typed", canon(item)) if typed is not None and ("typed", canon(item)) in merged else None
            if typed is not None and typed_key is None:
                not_typed += 1
            if a.typed and typed is not None:       # --typed: the pandas-typed membership decides
                cell = typed_key
            elif a.typed:
                cell = raw_key
            else:                                   # README: itemID is a str equal to a catalog.csv cell exactly
                cell = ("raw", item) if isinstance(item, str) and ("raw", item) in merged else None
            if cell is None:
                not_cat += 1
                continue
            t = t_of.get(rkey)
            if t is None:
                no_time += 1
                continue
            if not is_valid(cell, t):
                none_at = not is_valid(("any", None), t)
                invalid += 1
                invalid_dead += none_at
    missing = len(set(t_of) - seen)
    first_t = batches[0]["t"] if batches else None
    res = {"rows_x_pred": len(xr), "null_rowids_in_x_pred": null_rowid, "null_ts_in_x_pred": null_t,
           "unique_rowids": len(t_of), "rows_yielded": n_rows, "batches": len(batches), "duplicate_rowids": dups,
           "missing_rows": missing, "unknown_rowids": unknown_row, "not_in_catalogue": not_cat,
           "not_in_raw_text": not_raw, "not_in_pandas_typed": not_typed if typed is not None else "no pandas",
           "x_pred_rows_repeating_a_rowid_value": raw_dup_values, "membership": "typed" if a.typed else "str (exact)",
           "writes_outside_tmp": writes[:20], "n_writes_outside_tmp": len(writes), "tolerated_pyc": len(tolerated),
           "invalid_at_time": invalid, "invalid_no_item_valid": invalid_dead, "unchecked_no_time": no_time, "bad_shape": bad_shape,
           "item_types": sorted(kinds["item"]), "rowid_types": sorted(kinds["rowid"]), "catalog_parquet_type": pq_kind,
           "crashed": bool(crash), "timed_out": timed_out, "finished": ended, "wall_s": round(wall, 1),
           "first_batch_s": round(first_t, 1) if first_t is not None else None,
           "last_batch_s": round(batches[-1]["t"], 1) if batches else None,
           "import_s": next((round(r["t"], 2) for r in recs if r["kind"] == "imported"), None)}
    stats = [ln for ln in log.splitlines() if "[solution" in ln or "Error" in ln]
    print("\n".join(stats[-14:]))
    if crash:
        print("CRASH:\n" + crash[0]["tb"])
    ok &= (not writes and dups == 0 and missing == 0 and not_cat == 0 and invalid == invalid_dead and bad_shape == 0 and unknown_row == 0
           and not crash and not timed_out and ended)
    for k, v in res.items():
        print(f"  {k:22s} {v}")
    print(f"CHECK {'PASS' if ok else 'FAIL'}  {res['rows_yielded']}/{res['unique_rowids']} rows, invalid "
          f"{invalid - invalid_dead} (+{invalid_dead} at times with no valid item at all), dup {dups}, not-in-catalogue {not_cat}, first batch {res['first_batch_s']}s, wall "
          f"{res['wall_s']}s (timeout {a.timeout:.0f}s), writes outside /tmp {len(writes)}"
          + (f" e.g. {writes[:3]}" if writes else ""))
    if a.json:
        json.dump(dict(res, ok=ok, log_tail=log[-6000:]), open(a.json, "w"), indent=1)
    shutil.rmtree(ctmp, ignore_errors=True)
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
