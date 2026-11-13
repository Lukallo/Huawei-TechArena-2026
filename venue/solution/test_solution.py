#!/usr/bin/env python3
"""venue-v2 tests: synthetic rounds -> build_zip.sh -> check_local.py (fresh process, other cwd, timeout).

  python venue/solution/test_solution.py [--work DIR] [--keep]

Cases (each must end CHECK PASS, i.e. no duplicate rowid, every row covered, every item in the catalogue and valid at
its row's time, no crash, within the timeout):
  basic        int ids, epoch seconds; the guard counters show model picks
  laneA / mask / maskx   the policy flag (default laneA; mask and maskx mask something on our rejections);
               maskx_guard: the guard still replaces invalid picks after the maskx policy
  guard        a model that PREFERS invalid items (scores) and ranks a non-catalogue id, a delisted item and a
               not-yet-valid item first: output must still be 100% valid
  duplicates   x_pred with repeated rowids: each yielded once; Guard unit check (second emit refused)
  timeout      slow model (3 s per chunk) with a 25 s budget: all rows covered with valid fallbacks, well inside
  hang         a model chunk that never returns: the worker thread is abandoned at the deadline, fallback finishes
  load_fail    model files missing from the zip: fallback for every row
  cold         no feedback file at all (everyone cold, catalogue only) + the 15% cold users of the other rounds
  string_ids   string item / user / row ids, ISO timestamps, other column names (userID, validFrom, team_name, ...)
  ms           epoch-millisecond timestamps
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
RESULTS = []


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
    return r


def make_round(d, *args):
    r = sh([PY, os.path.join(HERE, "make_round.py"), d, "--rows", "3000", "--users", "1200", "--items", "250",
            *args])
    assert r.returncode == 0, "make_round failed"
    print("  " + r.stdout.strip().splitlines()[-1])


def build(d, z, team="self"):
    env = dict(os.environ, VENUE_PY=PY)
    r = sh(["bash", os.path.join(HERE, "build_zip.sh"), d, "-", team, "--out", z, "--fast"], env=env)
    assert r.returncode == 0, "build_zip failed"
    print("  " + [ln for ln in r.stdout.splitlines() if ln.startswith("== build_zip: ")][-1])


def check(name, z, d, timeout=240, hook=None, env=(), expect=None):
    jf = os.path.join(os.path.dirname(z), f"check_{name}.json")
    cmd = [PY, os.path.join(HERE, "check_local.py"), z, d, "--timeout", str(timeout), "--json", jf]
    if hook:
        hp = os.path.join(os.path.dirname(z), f"hook_{name}.py")
        open(hp, "w").write(hook)
        cmd += ["--hook", hp]
    for e in env:
        cmd += ["--env", e]
    r = sh(cmd)
    res = json.load(open(jf))
    m = re.findall(r"picks (\{.*?\})", res["log_tail"])
    picks = eval(m[-1]) if m else {}   # noqa: S307 (our own log line)
    ok = res["ok"]
    why = ""
    if ok and expect:
        why = expect(res, picks) or ""
        ok = not why
    RESULTS.append((name, ok, res, picks))
    print(f"{'PASS' if ok else 'FAIL'} {name:11s} rows {res['rows_yielded']}/{res['unique_rowids']} invalid "
          f"{res['invalid_at_time']} dup {res['duplicate_rowids']} notcat {res['not_in_catalogue']} wall "
          f"{res['wall_s']}s picks {picks} {why}")
    if not ok:
        print(r.stdout[-4000:])
    return ok


HOOK_GUARD = '''
import numpy as np
def scores(p, valid):                      # prefers every INVALID candidate
    return np.where(valid, 0.01, 0.99)
def ranked(out, solver, idx):              # and ranks a non-catalogue id, a delisted and a not-yet-valid item first
    cat, t = solver.cat, solver.x["t"]
    res = []
    for lst, r in zip(out, idx):
        bad = [k for k in cat.keys[:400] if not cat.valid1(cat.index[k], t[r])][:2]
        res.append(["NOT_IN_CATALOGUE_123"] + bad + lst)
    return res
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.join(os.path.expanduser("~"), "e2e_logs", "solution", "test"))
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    w = a.work
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    os.environ.setdefault("VENUE_WORK", os.path.join(w, "venue_work"))
    sys.path.insert(0, HERE)

    # Guard unit check: a rowid is never emitted twice; non-catalogue / invalid keys fall through to valid ones
    import numpy as np
    import polars as pl
    import solution as S
    cat = S.Catalog(pl.DataFrame({"item_id": ["1", "2", "3"], "valid_from": ["0", "0", "100"],
                                  "valid_to": ["10", None, None]}), S.COLS["catalog"])
    g = S.Guard(cat, np.array([0, 1, 2]))
    assert g.emit("r1", 50.0, ["999", "1", "3", "2"], 0, True) == 2  # 999 not in catalogue, 1 expired, 3 not yet
    assert g.emit("r1", 50.0, ["2"], 1, True) is None                # duplicate rowid refused
    assert g.emit("r2", 5.0, None, 2, False) == 1                    # fallback 3 not valid at 5 -> rescan -> 1
    assert g.n["dup_skipped"] == 1 and g.n["next_best"] == 1 and g.n["rescan"] == 1, g.n
    assert S.to_seconds(pl.Series(["2025-01-20T00:00:00Z", "2025-01-20 00:00:01"]))[1] == 1737331201.0
    assert S.to_seconds(pl.Series([1737331200000]))[0] == 1737331200.0
    assert S.id_values(["007", "1"], "auto") == ["007", "1"] and S.id_values(["7", "1"], "auto") == [7, 1]
    print("PASS guard_unit  (catalogue / window / duplicate / fallback order; timestamp + id parsing)")
    RESULTS.append(("guard_unit", True, {}, {}))

    print("building rounds + zips (--fast)")
    r_int, z_int = os.path.join(w, "r_int"), os.path.join(w, "int.zip")
    make_round(r_int)
    build(r_int, z_int)
    model_rows = lambda res, p: None if p.get("model", 0) > 0 else "no model picks"  # noqa: E731
    check("basic", z_int, r_int, expect=model_rows)
    check("guard", z_int, r_int, hook=HOOK_GUARD,
          expect=lambda res, p: None if p.get("next_best", 0) + p.get("fallback", 0) + p.get("rescan", 0)
          >= res["rows_yielded"] else "the hook's bad picks were not all replaced")
    def masked(pol):
        def f(res, p):
            m = re.findall(rf"policy {pol}: (\d+) masked pairs", res["log_tail"])
            return None if m and int(m[-1]) > 0 and p.get("model", 0) > 0 else f"policy {pol} masked nothing"
        return f
    check("laneA", z_int, r_int, expect=lambda res, p: None if "policy laneA: 0 masked" in res["log_tail"]
          else "default policy is not laneA")
    check("mask", z_int, r_int, env=["SOLUTION_POLICY=mask"], expect=masked("mask"))
    check("maskx", z_int, r_int, env=["SOLUTION_POLICY=maskx"], expect=masked("maskx"))
    check("maskx_guard", z_int, r_int, env=["SOLUTION_POLICY=maskx"], hook=HOOK_GUARD,
          expect=lambda res, p: None if p.get("model", 0) == 0 else "bad picks got through")
    r_dup = os.path.join(w, "r_dup")
    make_round(r_dup, "--dup-rows")
    check("duplicates", z_int, r_dup, expect=lambda res, p: None if p.get("dup_skipped") == 3 and
          res["rows_x_pred"] == res["unique_rowids"] + 3 else "expected 3 duplicate rowids skipped")
    check("timeout", z_int, r_int, timeout=60, hook="BATCH_DELAY_S = 3.0\n",
          env=["SOLUTION_BUDGET_S=25", "SOLUTION_MARGIN_S=5"],
          expect=lambda res, p: None if res["last_batch_s"] < 35 and p.get("model", 0) < res["rows_yielded"] else
          "not cut at the deadline")
    check("hang", z_int, r_int, timeout=60, hook="BATCH_DELAY_S = 1000.0\n",
          env=["SOLUTION_BUDGET_S=20", "SOLUTION_MARGIN_S=5"],
          expect=lambda res, p: None if res["last_batch_s"] < 30 and p.get("model", 0) == 0 else "hang not cut")
    z_nm = os.path.join(w, "nomodel.zip")
    with zipfile.ZipFile(z_int) as zi, zipfile.ZipFile(z_nm, "w") as zo:
        for it in zi.infolist():
            if not it.filename.startswith("model_"):
                zo.writestr(it, zi.read(it.filename))
    check("load_fail", z_nm, r_int, expect=lambda res, p: None if p.get("model", 0) == 0 else "model used?")
    r_cold = os.path.join(w, "r_cold")
    shutil.copytree(r_int, r_cold)
    for f in os.listdir(r_cold):
        if f.startswith("feedback") or f.endswith(".jsonl"):
            os.remove(os.path.join(r_cold, f))
    check("cold", z_int, r_cold)
    r_str, z_str = os.path.join(w, "r_str"), os.path.join(w, "str.zip")
    make_round(r_str, "--string-ids", "--ts", "iso", "--names", "alt", "--seed", "3")
    build(r_str, z_str)
    check("string_ids", z_str, r_str, expect=model_rows)
    r_ms = os.path.join(w, "r_ms")
    make_round(r_ms, "--ts", "ms", "--seed", "4")
    check("ms", z_int, r_ms)       # another world's catalogue with the int zip: unknown items go through fallback
    n_ok = sum(ok for _, ok, _, _ in RESULTS)
    print(f"SOLUTION TESTS {'PASS' if n_ok == len(RESULTS) else 'FAIL'} {n_ok}/{len(RESULTS)}")
    if not a.keep:
        shutil.rmtree(w, ignore_errors=True)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
