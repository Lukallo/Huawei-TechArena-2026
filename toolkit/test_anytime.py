"""Self-tests for toolkit/anytime.py. Run: python -m pytest -q toolkit/test_anytime.py  (or python toolkit/test_anytime.py)"""
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from toolkit.anytime import Stage, run_anytime, profile_stages  # noqa: E402

N = 60_000


def _X():
    return np.random.default_rng(1).normal(size=(N, 4))


def _slow(per_row, val):
    def f(x):
        time.sleep(per_row * len(x))
        return np.full(len(x), val)
    return f


def _read(path):
    rows = open(path).read().splitlines()
    assert rows[0] == "id,pred"
    ids = [int(r.split(",")[0]) for r in rows[1:]]
    vals = np.array([float(r.split(",")[1]) for r in rows[1:]])
    return ids, vals


def test_replace_all_stages_fit():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "o.csv")
        rep = run_anytime(_X(), [Stage("a", _slow(0, 0.0)), Stage("b", _slow(0, 1.0))], p,
                          budget_s=30, safety_s=1, chunk_rows=10_000, t0=time.monotonic(), verbose=False)
        ids, v = _read(p)
        assert ids == list(range(N)) and (v == 1.0).all()
        assert rep["rows_by_stage"] == {"a": 0, "b": N} or rep["rows_by_stage"]["b"] == N


def test_replace_deadline_partial_upgrade():
    # stage b needs ~3 s for all rows; budget 1.5 s -> some rows upgraded, rest stay stage a, all rows present
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "o.csv")
        rep = run_anytime(_X(), [Stage("a", _slow(0, 0.0)), Stage("b", _slow(5e-5, 1.0))], p,
                          budget_s=1.5, safety_s=0.1, chunk_rows=5_000, t0=time.monotonic(), verbose=False)
        ids, v = _read(p)
        assert ids == list(range(N))
        assert 0 < (v == 1.0).sum() < N, rep
        assert rep["elapsed_s"] < 1.6, rep["elapsed_s"]


def test_replace_nonfinite_kept_previous():
    def bad(x):
        out = np.ones(len(x))
        out[::2] = np.nan
        return out
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "o.csv")
        run_anytime(_X(), [Stage("a", _slow(0, 0.5)), Stage("b", bad)], p, budget_s=30, safety_s=1,
                    t0=time.monotonic(), verbose=False)
        _, v = _read(p)
        assert np.isfinite(v).all() and set(np.unique(v)) == {0.5, 1.0}


def test_append_picks_stage_that_fits():
    # big stage would take ~6 s; budget 2 s -> must choose the mid stage and finish all rows
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "o.csv")
        rep = run_anytime(_X(), [Stage("a", _slow(0, 0.0)), Stage("mid", _slow(5e-6, 1.0)),
                                 Stage("big", _slow(1e-4, 2.0))], p, budget_s=2.0, safety_s=0.2,
                          mode="append", chunk_rows=5_000, t0=time.monotonic(), verbose=False)
        ids, v = _read(p)
        assert ids == list(range(N)), "append mode must write every row in order"
        # never stage 0, never "big" on the head (it could not finish); tail may upgrade once remaining rows fit
        assert (v >= 1.0).all() and (v[:30_000] == 1.0).all(), rep["rows_by_stage"]
        assert rep["elapsed_s"] < 2.0


def test_profile():
    prof = profile_stages(_X(), [Stage("a", _slow(1e-5, 0.0))], rows=2000, repeats=1)
    assert 0.005 < prof["a"]["s_per_1k_rows"] < 0.05


_CHILD = r"""
import sys, time, numpy as np
sys.path.insert(0, sys.argv[2])
from toolkit.anytime import Stage, run_anytime
def slow(x):
    time.sleep(1e-4 * len(x)); return np.ones(len(x))
run_anytime(np.zeros((60000, 2)), [Stage("a", lambda x: np.zeros(len(x))), Stage("b", slow)], sys.argv[1],
            budget_s=100, safety_s=1, chunk_rows=2000, snapshot_every_s=0.05, verbose=False)
"""


def _kill_test(sig):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "o.csv")
        pr = subprocess.Popen([sys.executable, "-c", _CHILD, p, root])
        time.sleep(2.0)  # import + stage a + some of stage b
        pr.send_signal(sig)
        pr.wait(timeout=10)
        ids, v = _read(p)
        assert ids == list(range(60000)), "file must hold every row after a kill"
        assert 0 < (v == 1.0).sum() < 60000
        assert not [f for f in os.listdir(d) if ".tmp" in f and sig == signal.SIGTERM]


def test_sigkill_leaves_valid_file():
    _kill_test(signal.SIGKILL)


def test_sigterm_flushes():
    _kill_test(signal.SIGTERM)



# ---- regressions from the independent review (2026-11-08) -------------------------------------------

def _run(stages, budget, safety=0.3, mode="replace", n=N, chunk=5_000, **kw):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "o.csv")
    t0 = time.monotonic()
    rep = run_anytime(np.zeros((n, 2)), stages, p, budget_s=budget, safety_s=safety, mode=mode, chunk_rows=chunk,
                      t0=t0, verbose=False, **kw)
    return rep, p, time.monotonic() - t0, d


def test_slow_setup_does_not_overrun():
    st = [Stage("a", _slow(0, 0.0)), Stage("b", _slow(0, 1.0), setup=lambda: time.sleep(4))]
    rep, p, el, _ = _run(st, 2.0)
    assert el < 2.0, el
    ids, v = _read(p)
    assert ids == list(range(N)) and (v == 0.0).all()
    assert rep["errors"]


def test_unknown_speed_large_chunk_does_not_overrun():
    st = [Stage("a", _slow(0, 0.0)), Stage("b", _slow(3e-4, 1.0))]
    rep, p, el, _ = _run(st, 2.0, chunk=20_000)
    assert el < 2.0, el
    assert _read(p)[0] == list(range(N))


def test_append_budget_exhausted_still_writes_every_row():
    st = [Stage("a", _slow(0, 0.0)), Stage("b", _slow(1e-4, 1.0))]
    rep, p, el, _ = _run(st, budget=0.0, safety=0.0, mode="append")
    ids, v = _read(p)
    assert ids == list(range(N)), len(ids)


def test_append_behind_schedule_no_rows_lost():
    st = [Stage("a", _slow(0, 0.0)), Stage("b", _slow(4e-5, 1.0), sec_per_row=1e-6)]  # lies: claims 40x faster
    rep, p, el, _ = _run(st, 1.0, safety=0.1, mode="append", n=30_000, chunk=2_000)
    ids, v = _read(p)
    assert ids == list(range(30_000))


def test_append_fast_stage_with_setup_is_used():
    st = [Stage("a", _slow(0, 0.0)), Stage("b", _slow(0, 1.0), setup=lambda: time.sleep(1.0))]
    rep, p, el, _ = _run(st, 6.0, mode="append", n=200_000, chunk=20_000)
    _, v = _read(p)
    assert (v == 1.0).mean() > 0.9, rep["rows_by_stage"]


def _boom(x):
    raise RuntimeError("boom")


def test_stage_exception_keeps_rows_and_continues():
    calls = {"n": 0}

    def flaky(x):
        calls["n"] += 1
        if calls["n"] > 3:
            raise RuntimeError("flaky")
        return np.full(len(x), 1.0)
    st = [Stage("a", _slow(0, 0.0)), Stage("b", flaky), Stage("c", _slow(0, 2.0))]
    rep, p, el, _ = _run(st, 10.0, chunk=2_000)
    _, v = _read(p)
    assert (v == 2.0).all() and rep["errors"]
    rep, p, el, _ = _run([Stage("a", _slow(0, 0.0)), Stage("b", _boom)], 10.0, mode="append", n=10_000, chunk=2_000)
    ids, v = _read(p)
    assert ids == list(range(10_000)) and (v == 0.0).all()


def test_stage0_failure_writes_fill():
    rep, p, el, _ = _run([Stage("a", _boom)], 5.0, fill_value=0.5)
    ids, v = _read(p)
    assert ids == list(range(N)) and (v == 0.5).all()
    rep, p, el, _ = _run([Stage("a", _boom)], 5.0, mode="append", fill_value=0.5, n=1000)
    ids, v = _read(p)
    assert ids == list(range(1000)) and (v == 0.5).all()


def test_no_tmp_files_left_and_stale_ones_removed():
    st = [Stage("a", _slow(0, 0.0)), Stage("b", _slow(0, 1.0))]
    d = tempfile.mkdtemp()
    open(os.path.join(d, ".o.csv.tmp999"), "w").write("junk")
    run_anytime(np.zeros((N, 2)), st, os.path.join(d, "o.csv"), budget_s=10, safety_s=1, t0=time.monotonic(), verbose=False)
    assert os.listdir(d) == ["o.csv"], os.listdir(d)


def test_t0_defaults_to_process_start():
    from toolkit import anytime
    age = time.monotonic() - anytime._PROCESS_T0
    assert age >= 0


def test_order_value_first_partial_upgrade():
    # value-ordered anytime: under a deadline the rows listed FIRST in `order` get the better stage; the file keeps
    # the original row order and every row is present
    X = _X()
    order = np.argsort(-X[:, 0])                         # "most valuable" = largest first column
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "o.csv")
        seen = []

        def b(x):
            seen.append(x[:, 0].copy())
            time.sleep(5e-5 * len(x))
            return np.ones(len(x))
        rep = run_anytime(X, [Stage("a", _slow(0, 0.0)), Stage("b", b)], p, budget_s=1.5, safety_s=0.1,
                          chunk_rows=5_000, t0=time.monotonic(), verbose=False, order=order)
        ids, v = _read(p)
        assert ids == list(range(N))
        up = v == 1.0
        assert 0 < up.sum() < N, rep
        # every upgraded row is more valuable than every row left at stage a
        assert X[up, 0].min() >= X[~up, 0].max()
        # stage b saw rows in the given order (the pilot slice re-runs the first rows, so check per call)
        assert all(np.all(np.diff(s) <= 0) for s in seen) and seen[0][0] == X[:, 0].max()


def test_order_full_run_matches_unordered_and_rejects_bad_order():
    X = _X()
    f = lambda x: x[:, 1] * 2  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        p1, p2 = os.path.join(d, "a.csv"), os.path.join(d, "b.csv")
        run_anytime(X, [Stage("a", _slow(0, 0.0)), Stage("b", f)], p1, budget_s=30, safety_s=1,
                    t0=time.monotonic(), verbose=False)
        run_anytime(X, [Stage("a", _slow(0, 0.0)), Stage("b", f)], p2, budget_s=30, safety_s=1,
                    t0=time.monotonic(), verbose=False, order=np.random.default_rng(0).permutation(N))
        assert open(p1).read() == open(p2).read()
        try:
            run_anytime(X, [Stage("a", f)], p1, budget_s=5, order=np.zeros(N, int), verbose=False)
            raise AssertionError("bad order accepted")
        except ValueError:
            pass


def test_csv_int_format():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "o.csv")
        run_anytime(np.arange(10), [Stage("a", lambda x: x * 1000 + 7.0)], p, budget_s=10, safety_s=1,
                    ids=np.arange(10) + 5, header=("user_id", "item_id"), fmt="csv_int", verbose=False,
                    t0=time.monotonic())
        rows = open(p).read().splitlines()
        assert rows[0] == "user_id,item_id" and rows[1] == "5,7" and rows[-1] == "14,9007"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.monotonic()
            fn()
            print(f"PASS {name} ({time.monotonic() - t:.1f}s)")
