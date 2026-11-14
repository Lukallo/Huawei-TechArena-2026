#!/usr/bin/env python3
"""venue-v2 tests: synthetic rounds (organisers' format) -> build_zip.sh -> check_local.py (fresh process, other
cwd, timeout, raw-CSV verification).

  python venue/solution/test_solution.py [--work DIR] [--keep]

Cases (each must end CHECK PASS: no duplicate rowid, every non-null rowid covered, every item a catalogue item
(type-checked against the raw csv) and valid at its row's time, no crash, within the timeout):
  guard_unit   Guard / Catalog / timestamp parsing unit checks (per-value s/ms, null tokens, 9999 placeholder,
               repeated windows, sweep-line fallback == brute force, dedupe on the yielded value)
  basic        int ids, parquet copies (int64 itemID / rowid -> int yielded), epoch seconds; model picks
  guard        a model that PREFERS invalid items and ranks a non-catalogue id, a delisted and a not-yet-valid item
               first: output must still be 100% valid
  duplicates   x_pred with repeated rowids: each yielded once
  quirks       9999-12-31 placeholders as valid_to, NA/null/blank tokens, null x_pred timestamps (round_config
               reference time), null rowids (skipped)
  windows      12000 repeated catalogue rows: first batch fast, all valid
  slow_events  events + model not ready by early_s: fallback batches are yielded meanwhile (first batch early)
  timeout      slow model (3 s per chunk) with a 25 s budget: all rows covered with valid fallbacks
  hang         a model chunk that never returns: abandoned at the deadline, fallback finishes
  load_fail    model files missing from the zip: fallback for every row
  no_libs      lightgbm / polars / pyarrow imports fail (stub packages first on PYTHONPATH): fallback, no crash
  nested       the zip content in a single sub-folder with solution.py on top: model still found
  cold         no event file at all (everyone cold)
  string_ids   string item / user / row ids, ISO timestamps (exact catalogue text yielded)
  ms           epoch-millisecond timestamps
  dead_zone / unicode_id / float_ids / empty_cat / parquet_cat / emit_fail   second review (N1-N5)
  id_quirks    BOM, quoted mixed-case headers, itemIDs ' 1005' / '01006' / '+1007' (pandas: int64 -> int yielded),
               rowids '01' / '+2' / ' 3' repeating 1 / 2 / 3 as values (skipped); _nopd: the same with pandas
               stubbed out (the emulation decides)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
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


def build(d, z):
    env = dict(os.environ, VENUE_PY=PY)
    r = sh(["bash", os.path.join(HERE, "build_zip.sh"), d, "--out", z, "--fast"], env=env)
    assert r.returncode == 0, "build_zip failed"
    print("  " + [ln for ln in r.stdout.splitlines() if ln.startswith("== build_zip: ")][-1])


def check(name, z, d, timeout=240, hook=None, env=(), expect=None, extra=(), must_pass=True):
    jf = os.path.join(os.path.dirname(z), f"check_{name}.json")
    cmd = [PY, os.path.join(HERE, "check_local.py"), z, d, "--timeout", str(timeout), "--json", jf, *extra]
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
    ok = res["ok"] or not must_pass
    why = ""
    if ok and expect:
        why = expect(res, picks) or ""
        ok = not why
    RESULTS.append((name, ok, res, picks))
    print(f"{'PASS' if ok else 'FAIL'} {name:11s} rows {res['rows_yielded']}/{res['unique_rowids']} invalid "
          f"{res['invalid_at_time']} dup {res['duplicate_rowids']} notcat {res['not_in_catalogue']} first "
          f"{res['first_batch_s']}s wall {res['wall_s']}s picks {picks} {why}")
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


def unit():
    import numpy as np
    import solution as S
    cat = S.Catalog({"itemID": ["1", "2", "3", "2", "4"], "valid_from": ["0", "0", "100", "200", "NA"],
                     "valid_to": ["10", "50", "", "300", "null"]})
    T0_, b0_ = cat.first_valid_by_time(np.arange(cat.n))
    st0 = (np.arange(cat.n), None, T0_.tolist(), b0_.tolist(), 0)
    g = S.Guard(cat)
    assert g.emit("r1", 20.0, ["999", "1", "3", "2"], 0, st0) == 2       # 999 not in catalogue, 1 expired, 3 not yet
    assert g.emit("r1", 20.0, ["2"], 1, st0) is None                      # duplicate rowid refused
    assert g.emit(1, 20.0, ["2"], 1, st0) == 2                            # 1 (int) is another yielded value than "r1"
    assert g.emit("r2", 5.0, None, 2, st0) == 1                           # fallback 3 not valid at 5 -> rescan -> 1
    assert g.emit("r3", 250.0, ["2"], -1, st0) == 2                       # second window of item 2
    assert not cat.valid1(cat.index["2"], 100.0) and cat.valid1(cat.index["4"], -1e12)   # gap; NA/null = always
    assert g.n["dup_skipped"] == 1 and g.n["next_best"] == 1 and g.n["rescan"] == 1, g.n
    x = S.to_seconds(["2025-01-20T00:00:00Z", "2025-01-20 00:00:01", "1737331200000", 1737331200, "NA", None,
                      "253402300799", "9999-12-31T23:59:59Z", "null", "", "garbage"])
    assert x[0] == 1737331200 and x[1] == 1737331201 and x[2] == 1737331200 and x[3] == 1737331200, x
    assert np.isnan(x[4]) and np.isnan(x[5]) and x[6] == np.inf and x[7] == np.inf and np.isnan(x[8:]).all(), x
    y = S.to_seconds(["253402300799"] * 50 + ["1737331200"])         # placeholders do not turn seconds into ms
    assert y[-1] == 1737331200 and np.isinf(y[:50]).all()
    assert S.id_key("007") == "7" and S.id_key(7) == "7" and S.id_key("it_7") == "it_7" and S.id_key("NA") is None
    assert S.column_kind(["1", "2"], "auto") == "int" and S.column_kind(["a1", "2"], "auto") == "str"
    assert S.column_kind(["1"], "auto", parquet_kind="str") == "str" and S.column_kind(["1"], "str") == "str"
    rng = np.random.default_rng(0)                                   # sweep line == brute force, repeated rows
    m = 400
    items = [str(i) for i in rng.integers(0, 60, m)]
    f = rng.integers(0, 1000, m).astype(float)
    e = f + rng.integers(1, 300, m)
    c = S.Catalog({"itemID": items, "valid_from": [str(int(v)) for v in f], "valid_to": [str(int(v)) for v in e]})
    rank = rng.permutation(c.n)
    T, best = c.first_valid_by_time(rank)
    for t in rng.uniform(-10, 1400, 300):
        v = np.flatnonzero(c.valid(np.arange(c.n), t))
        want = v[np.argmin(rank[v])] if len(v) else -1
        k = np.searchsorted(T, t, "right") - 1
        got = best[k] if k >= 0 else -1
        assert want == got, (t, want, got)
        assert all(c.valid1(i, t) == (i in set(v.tolist())) for i in range(c.n))
        assert all(any(a <= t < b for a, b, it in zip(f, e, items) if it == c.keys[i]) == (i in set(v.tolist()))
                   for i in range(c.n))
    # ids typed the way pandas.read_csv types them (emulation == pandas on these columns)
    cols = [["1", "007", "+3", " 4"], ["1", "1.0"], ["1", "NA"], ["1", "x"], [" 1", "2 "], ["\u0665", "1"],
            ["1e3", "2"], ["-5", "6"], ["1", ""], ["a b", " c"]]
    try:
        import io
        import pandas as pd
        for c in cols:
            k = pd.read_csv(io.StringIO("a\n" + "\n".join(c) + "\n"), skip_blank_lines=False)["a"].dtype.kind
            want = "int" if k in "iu" else "float" if k == "f" else "str"
            assert S.emulate_pandas_kind(c) == want, (c, S.emulate_pandas_kind(c), want)
    except ImportError:
        pass
    c2 = S.Catalog({"itemID": ["1", "2", "\u0665"]})
    assert c2.kind == "str" and c2.out == ["1", "2", "\u0665"], (c2.kind, c2.out)
    assert S.out_values(["007", "1", " 5", "+6"], "int") == ("int", [7, 1, 5, 6])
    assert S.out_values(["10.0", "11"], "float") == ("float", [10, 11])
    assert S.out_values(["1.5", "x"], "float")[0] == "str"           # a cell that does not convert: exact text
    assert S.out_values([" a", "b"], "str") == ("str", [" a", "b"])  # object columns keep the exact text
    # N1: a time with no valid item: O(1) per row through the sweep's interval cache
    import time as _t
    c3 = S.Catalog({"itemID": [str(i % 300) for i in range(30000)],
                    "valid_from": [str(i % 100) for i in range(30000)], "valid_to": [str(i % 100 + 1) for i in range(30000)]})
    T3, b3 = c3.first_valid_by_time(np.arange(c3.n))
    st = (np.arange(c3.n), None, T3.tolist(), b3.tolist(), 0)
    g3 = S.Guard(c3)
    t0 = _t.time()
    for k in range(20000):
        g3.emit(k, 150.5, None, -1, st)                              # nobody is valid at 150.5
    assert g3.n["none_valid"] == 20000 and _t.time() - t0 < 1.0, (g3.n, _t.time() - t0)
    assert g3.emit("x", 5.5, None, -1, st) is not None and g3.n["rescan"] == 1
    # feedback.jsonl: stdlib json (no pandas read_json), int timestamps stay int seconds (never datetimes)
    import json as _j
    import tempfile as _tf
    td = _tf.mkdtemp()
    with open(os.path.join(td, "feedback.jsonl"), "w") as fh:
        for k, t in enumerate([1737331200, 1737331260, 1737417600]):
            fh.write(_j.dumps({"event_id": f"e{k}", "user_id": "usr_1", "timestamp": t,
                               "displayed_items": ["itm_1", "itm_2"], "clicked_item": None if k == 1 else "itm_2"})
                     + "\n")
    ev, info = S.read_events([td])
    assert ev["t"].tolist() == [1737331200.0, 1737331260.0, 1737417600.0] and ev["clicked"][1] is None, ev
    assert "pandas" not in open(S.__file__).read().split("def read_events")[1].split("def ")[0]
    for cfg in ({"files": [1, {"canonical": 5}, "x"]}, {"files": None}, [], {"files": {"x_pred": {"canonical":
                 "x_pred.csv", "canonical_sha": True}}}, "garbage"):
        _j.dump(cfg, open(os.path.join(td, "round_config.json"), "w"))
        S.canonical_files(td)                                         # never raises
    open(os.path.join(td, "round_config.json"), "w").write("{not json")
    assert S.canonical_files(td) == []
    shutil.rmtree(td)
    print("PASS guard_unit  (catalogue windows / duplicate / fallback order; per-value timestamps; ids; sweep line)")
    RESULTS.append(("guard_unit", True, {}, {}))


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
    unit()
    print("building rounds + zips (--fast)")
    r_int, z_int = os.path.join(w, "r_int"), os.path.join(w, "int.zip")
    make_round(r_int, "--parquet")
    build(r_int, z_int)

    def model_rows(res, p):
        return None if p.get("model", 0) > 0 else "no model picks"
    def strs(res, p):
        return model_rows(res, p) or (None if res["item_types"] == ["str"] and res["rowid_types"] == ["str"] and
                                      res["n_writes_outside_tmp"] == 0 else
                                      f"types {res['item_types']} {res['rowid_types']} writes {res['writes_outside_tmp']}")
    check("basic", z_int, r_int, expect=lambda res, p: strs(res, p) or (
        None if " 0 bad lines" in res["log_tail"] else "events reader read a non-JSONL file"))
    r_pad = os.path.join(w, "r_padded")
    make_round(r_pad, "--rowid-style", "padded", "--parquet")
    check("numeric_rowids", z_int, r_pad, expect=strs)            # '001', '2', '0003' come back as identical str
    check("writes_detected", z_int, r_int, must_pass=False,       # a write outside /tmp must FAIL the check
          hook="import os\nopen(os.path.join(os.path.dirname(__file__), 'oops.txt'), 'w').write('x')\n",
          expect=lambda res, p: None if not res["ok"] and res["n_writes_outside_tmp"] >= 1 else "write not caught")
    check("guard", z_int, r_int, hook=HOOK_GUARD,
          expect=lambda res, p: None if p.get("model", 0) == 0 and p.get("next_best", 0) > 0 else
          "the hook's bad picks were not all replaced")
    r_dup = os.path.join(w, "r_dup")
    make_round(r_dup, "--dup-rows")
    check("duplicates", z_int, r_dup, expect=lambda res, p: None if p.get("dup_skipped") == 3 and
          res["rows_x_pred"] == res["unique_rowids"] + 3 else "expected 3 duplicate rowids skipped")
    r_q = os.path.join(w, "r_quirks")
    make_round(r_q, "--quirks", "--snapshots")
    check("quirks", z_int, r_q, expect=lambda res, p: None if res["null_rowids_in_x_pred"] == 2 and
          "duplicate event_ids dropped" in res["log_tail"] and
          res["rows_yielded"] == res["unique_rowids"] and p.get("model", 0) > 0 else "quirks")
    r_win = os.path.join(w, "r_windows")
    make_round(r_win, "--repeat-windows", "12000")
    check("windows", z_int, r_win, expect=lambda res, p: None if res["first_batch_s"] < 10 else "slow first batch")
    check("slow_events", z_int, r_int, timeout=90, hook="EVENTS_DELAY_S = 12.0\n",
          env=["SOLUTION_EARLY_S=5", "SOLUTION_BUDGET_S=60", "SOLUTION_MARGIN_S=5"],
          expect=lambda res, p: None if res["first_batch_s"] < 8 and p.get("fallback", 0) > 0 and p.get("model", 0) > 0 else
          f"first batch at {res['first_batch_s']}s")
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
    stub = os.path.join(w, "stubs")
    for mod in ("lightgbm", "polars", "pyarrow", "pandas"):
        os.makedirs(os.path.join(stub, mod))
        open(os.path.join(stub, mod, "__init__.py"), "w").write(f"raise ImportError('{mod} stubbed out')\n")
    os.makedirs(os.path.join(stub + "_pd", "pandas"))             # pandas alone missing: the emulation decides
    open(os.path.join(stub + "_pd", "pandas", "__init__.py"), "w").write("raise ImportError('pandas stubbed')\n")
    check("no_libs", z_int, r_int, env=[f"PYTHONPATH={stub}"],
          expect=lambda res, p: None if p.get("model", 0) == 0 and "MODEL UNAVAILABLE" in res["log_tail"] else
          "stubs not effective?")
    check("nested", z_int, r_int, extra=["--nest"], expect=model_rows)
    r_cold = os.path.join(w, "r_cold")
    shutil.copytree(r_int, r_cold)
    for f in os.listdir(r_cold):
        if f.endswith(".jsonl"):
            os.remove(os.path.join(r_cold, f))
    check("cold", z_int, r_cold)
    r_str, z_str = os.path.join(w, "r_str"), os.path.join(w, "str.zip")
    make_round(r_str, "--string-ids", "--ts", "iso", "--seed", "3")
    build(r_str, z_str)
    check("string_ids", z_str, r_str, expect=strs)
    r_dz = os.path.join(w, "r_dead")
    make_round(r_dz, "--dead-zone", "0.28", "--split-windows", "50")
    check("dead_zone", z_int, r_dz, expect=lambda res, p: None if p.get("none_valid", 0) > 500 and
          res["invalid_no_item_valid"] == p.get("none_valid") else "dead zone not exercised")

    def variant(name, edit):
        d = os.path.join(w, "r_" + name)
        shutil.copytree(r_int, d)
        edit(d)
        return d

    def add_unicode(d):
        open(os.path.join(d, "catalog.csv"), "a").write("\u0665,0,\n")
    check("unicode_id", z_int, variant("unicode", add_unicode), expect=strs)

    def float_ids(d):
        f = os.path.join(d, "catalog.csv")
        lines = open(f).read().splitlines()
        open(f, "w").write("\n".join([lines[0]] + [ln.replace(",", ".0,", 1) for ln in lines[1:]]) + "\n")
    check("float_ids", z_int, variant("float", float_ids), expect=strs)   # '1000.0' yielded as that exact text
    check("float_ids_auto", z_int, variant("float2", float_ids), extra=["--typed"],   # auto: pandas float64 -> int
          env=["SOLUTION_ID_OUTPUT=auto", "SOLUTION_ROWID_OUTPUT=auto"],
          expect=lambda res, p: None if res["item_types"] == ["int"] and p.get("model", 0) > 0 and
          res["not_in_pandas_typed"] == 0 else "types")

    def bad_manifest(d):
        json.dump({"files": [1, {"canonical": 5}, "x", {"x_pred": None}]}, open(os.path.join(d, "round_config.json"),
                                                                                  "w"))
    check("bad_manifest", z_int, variant("manifest", bad_manifest), expect=strs)

    def empty_cat(d):
        open(os.path.join(d, "catalog.csv"), "w").write("itemID,valid_from,valid_to\n")
        os.remove(os.path.join(d, "catalog.parquet"))
    check("empty_cat", z_int, variant("empty", empty_cat), must_pass=False,
          expect=lambda res, p: None if res["finished"] and not res["crashed"] and res["rows_yielded"] == 0 and
          "CANNOT START" in res["log_tail"] else "empty catalogue mishandled")
    check("parquet_cat", z_int, variant("pqonly", lambda d: os.remove(os.path.join(d, "catalog.csv"))),
          expect=model_rows)
    check("emit_fail", z_int, r_int, hook="def emit_fail(n):\n    return n >= 1000\n",
          expect=lambda res, p: None if "fallback for the rest" in res["log_tail"] and
          "rescue done" in res["log_tail"] else "no rescue")
    r_idq = os.path.join(w, "r_idq")
    make_round(r_idq, "--id-quirks", "--parquet")

    def idq(res, p):
        return model_rows(res, p) or (None if res["item_types"] == ["int"] and res["rowid_types"] == ["int"] and
                                      p.get("dup_skipped") == 3 and res["x_pred_rows_repeating_a_rowid_value"] == 3
                                      and res["not_in_pandas_typed"] == 0 else
                                      f"types {res['item_types']} {res['rowid_types']} dup {p.get('dup_skipped')}")
    auto = ["SOLUTION_ID_OUTPUT=auto", "SOLUTION_ROWID_OUTPUT=auto"]
    check("id_quirks", z_int, r_idq, expect=idq, env=auto, extra=["--typed"])
    check("id_quirks_nopd", z_int, r_idq, env=[f"PYTHONPATH={stub}_pd"] + auto, expect=idq, extra=["--typed"])
    check("id_quirks_str", z_int, r_idq, expect=lambda res, p: model_rows(res, p) or (     # str default: exact
        None if res["item_types"] == ["str"] and res["rowid_types"] == ["str"] and p.get("dup_skipped") == 0 else
        f"types {res['item_types']} dup {p.get('dup_skipped')}"))
    r_ms = os.path.join(w, "r_ms")
    def dict_slates(d):                # #93: slates as [{itemID, team}] must stop the build at prepare, loudly
        f = os.path.join(d, "feedback.jsonl")
        rows = [json.loads(ln) for ln in open(f) if ln.strip()]
        for r in rows:
            r["displayed_items"] = [{"itemID": x, "team": "t1"} for x in r["displayed_items"]]
        open(f, "w").write("\n".join(json.dumps(r) for r in rows) + "\n")

    def prep(name, d, want_fail):
        o = os.path.join(w, "prep_" + name)
        r = subprocess.run([PY, os.path.join(HERE, "prepare.py"), d, o + "/market", o + "/extras"],
                           capture_output=True, text=True)
        out = r.stdout + r.stderr
        ok = (r.returncode != 0 and "!!" in out and "not in" in out) if want_fail else \
            (r.returncode == 0 and "displayed_not_in_catalog" in out)
        RESULTS.append((name, ok, {}, {}))
        print(f"{'PASS' if ok else 'FAIL'} {name:11s} prepare exit {r.returncode}: {out.strip()[-300:]}")
    prep("prep_shape", variant("dictslate", dict_slates), True)
    prep("prep_ok", r_int, False)
    make_round(r_ms, "--ts", "ms", "--seed", "4")
    check("ms", z_int, r_ms)       # another world's catalogue with the int zip: unknown items go through fallback
    n_ok = sum(ok for _, ok, _, _ in RESULTS)
    print(f"SOLUTION TESTS {'PASS' if n_ok == len(RESULTS) else 'FAIL'} {n_ok}/{len(RESULTS)}")
    if not a.keep:
        shutil.rmtree(w, ignore_errors=True)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
