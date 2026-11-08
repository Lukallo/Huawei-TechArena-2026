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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.monotonic()
            fn()
            print(f"PASS {name} ({time.monotonic() - t:.1f}s)")
