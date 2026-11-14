"""#95 L1 stage 2 tests on synthetic data only (< 60 s). No pytest needed (pytest also collects the test_ functions):

    python phase2/pooled_choice/test_pooled_choice.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_choice2 as E  # noqa: E402
import make_pooled as MP  # noqa: E402
import synth_pooled as SP  # noqa: E402
import train_choice as TC  # noqa: E402

SMALL = dict(users=1500, items=300, hist_days=2, pool_days=5, epd=3000)
_TMP = tempfile.mkdtemp(prefix="pooled_choice_test_")
_CACHE = {}


def _world(null):
    key = "null" if null else "planted"
    if key not in _CACHE:
        d = os.path.join(_TMP, key)
        SP.make(d, null=null, seed=4 if null else 3, gamma=1.2, **SMALL)
        h, p = os.path.join(d, "hist.jsonl"), os.path.join(d, "pooled.jsonl")
        MP.convert(os.path.join(d, "history.jsonl"), h)
        MP.convert(os.path.join(d, "labels.csv"), p, ours=os.path.join(d, "ours.csv"))
        _CACHE[key] = (h, p)
    return _CACHE[key]


def test_converter_long_and_events_agree():
    t = tempfile.mkdtemp(dir=_TMP)
    rows = [{"event_id": "e1", "user_id": "u1", "timestamp": 1736121600, "displayed_items": ["a", "b", "a"],
             "clicked_item": "b"},
            {"event_id": "e2", "user_id": "u2", "timestamp": 1736121601, "displayed_items": ["c"],
             "clicked_item": None}]
    ev = os.path.join(t, "ev.jsonl")
    with open(ev, "w") as f:                                         # + an identical repeat (cumulative snapshot)
        f.write("\n".join(json.dumps(r) for r in rows + rows[:1]) + "\n")
    lg = os.path.join(t, "lg.csv")
    with open(lg, "w") as f:
        f.write("event_id,user_id,timestamp,itemID,clicked\ne1,u1,1736121600,a,0\ne1,u1,1736121600,b,1\n"
                "e1,u1,1736121600,a,0\ne2,u2,1736121601,c,0\n")
    a = MP.convert(ev, os.path.join(t, "a.jsonl"))
    b = MP.convert(lg, os.path.join(t, "b.jsonl"))
    key = lambda rs: [(r["event_id"], r["items"], r["mult"], r["chosen"], r["n_entries"]) for r in rs]  # noqa: E731
    assert key(a) == key(b) == [("e1", ["a", "b"], [2, 1], "b", 3), ("e2", ["c"], [1], None, 1)], (key(a), key(b))


BAD = [
    ("no clicked column", "event_id,user_id,timestamp,itemID\ne1,u1,1736121600,a\n", ".csv"),
    ("two picks", "event_id,user_id,timestamp,itemID,clicked\ne1,u1,1736121600,a,1\ne1,u1,1736121600,b,1\n", ".csv"),
    ("ms timestamps", "event_id,user_id,timestamp,itemID,clicked\ne1,u1,1736121600000,a,1\n", ".csv"),
    ("two users", "event_id,user_id,timestamp,itemID,clicked\ne1,u1,1736121600,a,1\ne1,u2,1736121600,b,0\n", ".csv"),
    ("pick not on slate", json.dumps({"event_id": "e1", "user_id": "u", "timestamp": 1736121600,
                                      "displayed_items": ["a"], "clicked_item": "z"}) + "\n", ".jsonl"),
    ("empty slate", json.dumps({"event_id": "e1", "user_id": "u", "timestamp": 1736121600, "displayed_items": [],
                                "clicked_item": None}) + "\n", ".jsonl"),
    ("conflicting repeat", "\n".join(json.dumps({"event_id": "e1", "user_id": "u", "timestamp": 1736121600,
                                                 "displayed_items": [x], "clicked_item": None}) for x in "ab") + "\n",
     ".jsonl"),
    ("unknown extension", "a\tb\n", ".tsv"),
]


def test_converter_fails_loudly():
    t = tempfile.mkdtemp(dir=_TMP)
    for name, content, ext in BAD:
        f = os.path.join(t, f"bad{ext}")
        with open(f, "w") as fh:
            fh.write(content)
        r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "make_pooled.py"), f, os.path.join(t, "o.jsonl")],
                           capture_output=True, text=True)
        assert r.returncode == 2 and r.stderr.startswith("!!"), (name, r.returncode, r.stderr)


def test_ours_mismatch_fails():
    h, p = _world(False)
    d = os.path.dirname(p)
    wrong = os.path.join(d, "ours_wrong.csv")
    pd.read_csv(os.path.join(d, "ours.csv")).assign(itemID="itm_9999").to_csv(wrong, index=False)
    try:
        MP.convert(os.path.join(d, "labels.csv"), os.path.join(d, "x.jsonl"), ours=wrong)
        raise AssertionError("an --ours file whose items are never on the slate must fail")
    except MP.Bad:
        pass


def test_no_leak_and_asof():
    h, p = _world(False)
    pool, hist = TC.load_events([p]), TC.load_events([h])
    tr, te = E.split_days(pool, 0.4)
    assert max(tr) < min(te)
    X = TC.build(hist, pool, te[:1])
    assert (TC.day_of(X["timestamp"]) == te[0]).all()
    stats = TC.explode(pd.concat([hist, pool], ignore_index=True))
    try:
        TC.features(stats, X, te[0])
        raise RuntimeError("features() accepted stats rows at/after the cut")
    except AssertionError:
        pass


def test_planted_recovered():
    h, p = _world(False)
    r = E.run(p, [h], seeds=(0, 1), n_boot=200, log=lambda s: None)
    assert r["blend_dctr"]["delta"] > 2 * r["blend_dctr"]["se_total"], r["blend_dctr"]
    assert abs(r["control_dctr"]["delta"]) < 3 * max(r["control_dctr"]["se_total"], 1e-3), r["control_dctr"]


def test_null_about_zero():
    h, p = _world(True)
    r = E.run(p, [h], seeds=(0, 1), n_boot=200, log=lambda s: None)
    assert abs(r["blend_dctr"]["delta"]) < 3 * r["blend_dctr"]["se_total"], r["blend_dctr"]
    assert not r["verdict"].startswith("PASS"), r["verdict"]


if __name__ == "__main__":
    t0 = time.time()
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        t1 = time.time()
        fn()
        print(f"ok  {fn.__name__} ({time.time() - t1:.1f}s)", flush=True)
    print(f"{len(tests)} passed in {time.time() - t0:.1f}s")
