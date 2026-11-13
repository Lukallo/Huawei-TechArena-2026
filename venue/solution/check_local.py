#!/usr/bin/env python3
"""Local stand-in for `sudo check-submission`: unzip model.zip into a temp dir, import solution.predict in a FRESH
process from another cwd, run it on DATA_DIR under a wall-clock timeout, and verify what was yielded.

  python venue/solution/check_local.py model.zip DATA_DIR [--timeout 240] [--batch-size 256] [--keep DIR]
                                       [--hook FILE] [--env K=V ...] [--json OUT]

The child appends every yielded batch to a file as soon as it is yielded (as the scorer saves it), so a timeout or a
crash still leaves the earlier batches, exactly like the venue. Checks (all must hold for CHECK PASS):
  - every batch is a list of (rowid, itemID) pairs; no duplicate rowid (FATAL at the venue)
  - every rowid of x_pred.csv is covered (missing rows score 0)
  - every itemID is in the catalogue, compared with the yielded type (FATAL at the venue)
  - every itemID is valid at its row's time: invalid count must be 0 (each invalid row scores 0)
  - finished before the timeout; wall time reported (import start -> last batch)
--hook FILE copies FILE into the unzipped folder as _test_hook.py (tests only: slow / adversarial model).
Catalogue and x_pred are read with the unzipped solution.py's COLS (the same column map the submission uses).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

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
        note(kind="batch", t=time.time() - t0, rows=[list(x) if isinstance(x, (tuple, list)) else x for x in b],
             is_list=isinstance(b, list), pairs=all(isinstance(x, tuple) and len(x) == 2 for x in b))
    note(kind="end", t=time.time() - t0)
except BaseException:
    note(kind="crash", t=time.time() - t0, tb=traceback.format_exc()[-3000:])
    raise
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("data")
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--keep", default=None, help="unzip here instead of a temp dir (kept)")
    ap.add_argument("--hook", default=None)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    data = os.path.abspath(a.data)
    tmp = tempfile.mkdtemp(prefix="check_sub_", dir=os.environ.get("TMPDIR"))
    d = a.keep or os.path.join(tmp, "sub")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with zipfile.ZipFile(a.zip) as z:
        names = z.namelist()
        z.extractall(d)
    print(f"zip: {len(names)} files, {os.path.getsize(a.zip) / 1e6:.1f} MB; solution.py at top level: "
          f"{'solution.py' in names}")
    ok = "solution.py" in names
    if a.hook:
        shutil.copy(a.hook, os.path.join(d, "_test_hook.py"))
    cwd = os.path.join(tmp, "cwd")
    os.makedirs(cwd)
    outf = os.path.join(tmp, "yielded.jsonl")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("SOLUTION_")}
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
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
    recs = [json.loads(x) for x in open(outf) if x.strip()] if os.path.exists(outf) else []
    batches = [r for r in recs if r["kind"] == "batch"]
    crash = [r for r in recs if r["kind"] == "crash"]
    ended = any(r["kind"] == "end" for r in recs)
    last_t = batches[-1]["t"] if batches else None
    # reference data through the submission's own column map
    sys.path.insert(0, d)
    import solution as S
    cat, _ = S.read_catalog(data)
    x = S.read_x_pred(data)
    t_of = {}
    for k, o, t in zip(x["rowkey"], x["rowout"], x["t"]):
        t_of.setdefault(json.dumps(o), t)
    seen, dups, not_cat, invalid, bad_shape, type_mismatch, unknown_row = set(), 0, 0, 0, 0, 0, 0
    keyset = {json.dumps(v) for v in cat.out}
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
            k = json.dumps(rid)
            if k in seen:
                dups += 1
            seen.add(k)
            if k not in t_of:
                unknown_row += 1
            if json.dumps(item) not in keyset:
                not_cat += 1
                if str(item) in cat.index:
                    type_mismatch += 1
                continue
            ci = cat.index[str(item)]
            if k in t_of and not cat.valid1(ci, t_of[k]):
                invalid += 1
    missing = len(t_of) - len(seen & set(t_of))
    res = {"rows_x_pred": len(x["rowkey"]), "unique_rowids": len(t_of), "rows_yielded": n_rows,
           "batches": len(batches), "duplicate_rowids": dups, "missing_rows": missing, "unknown_rowids": unknown_row,
           "not_in_catalogue": not_cat, "type_mismatch": type_mismatch, "invalid_at_time": invalid,
           "bad_shape": bad_shape, "crashed": bool(crash), "timed_out": timed_out, "finished": ended,
           "wall_s": round(wall, 1), "last_batch_s": round(last_t, 1) if last_t is not None else None,
           "import_s": next((round(r["t"], 2) for r in recs if r["kind"] == "imported"), None)}
    stats = [ln for ln in log.splitlines() if "[solution" in ln]
    print("\n".join(stats[-12:]))
    if crash:
        print("CRASH:\n" + crash[0]["tb"])
    ok &= (dups == 0 and missing == 0 and not_cat == 0 and invalid == 0 and bad_shape == 0 and unknown_row == 0
           and not crash and not timed_out and ended)
    for k, v in res.items():
        print(f"  {k:18s} {v}")
    print(f"CHECK {'PASS' if ok else 'FAIL'}  {res['rows_yielded']}/{res['unique_rowids']} rows, invalid "
          f"{invalid}, dup {dups}, not-in-catalogue {not_cat}, wall {res['wall_s']}s (timeout {a.timeout:.0f}s)")
    if a.json:
        json.dump(dict(res, ok=ok, log_tail=log[-4000:]), open(a.json, "w"), indent=1)
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
