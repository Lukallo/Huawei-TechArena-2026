"""Anytime inference wrapper for time-limited, partially scored submissions.

Phase 2 rule (organisers' email, 2026-11-06): inference runs on NEW data in an isolated VM with a
time limit; past it, execution is cut off and ONLY THE PREDICTIONS RETURNED SO FAR ARE SCORED.

So the output must be valid at every instant. This module does that, two ways:

  mode="replace"  (the output is one file read after the run)
      1. Stage 0 (cheapest model, e.g. popularity) predicts EVERY row; the whole file is written
         atomically (hidden tmp file + os.replace). If stage 0 fails, every row gets `fill_value`.
      2. Better stages then upgrade the rows chunk by chunk, with atomic re-writes of the full file
         (snapshots). A kill at any moment leaves the last complete snapshot.

  mode="append"   (rows are scored as they stream out, e.g. stdout or an appended file)
      Rows can't be revised once written, so per chunk we pick the BEST stage whose measured
      throughput still finishes all remaining rows inside the budget. At the deadline, all remaining
      rows are written with stage 0 (or `fill_value`): no row is ever left out by our own clock.

Deadline = t0 + budget_s - safety_s. t0 defaults to the PROCESS start time (from /proc on Linux), so
time spent importing and loading before run_anytime() counts. Before each piece of work we check that its
estimated cost (setup, per-row speed, snapshot write) fits the time left. Things we can't interrupt
(one chunk of a stage, one setup()) are estimated from `Stage.sec_per_row` / `Stage.setup_s` (fill them
from profile_stages()) or from a small pilot slice. A stage that raises is logged and skipped.

Unknown at the venue: the real limit, the output format and whether SIGTERM is sent before a kill.
Set `budget_s` BELOW the announced limit.

    from toolkit.anytime import Stage, run_anytime
    stages = [Stage("pop", pop_predict), Stage("gbdt", gbdt_predict, setup=load_gbdt), Stage("blend", blend_predict)]
    report = run_anytime(X, stages, out_path="preds.csv", ids=ids, budget_s=600, safety_s=60)

Each stage's `fn(X_chunk) -> 1-D float array` must be pure (no state between chunks) and order-preserving.
Stages are listed cheapest → best. Only numpy is required.
"""
from __future__ import annotations

import glob
import json
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np


def _process_start_monotonic() -> float:
    """Monotonic time at which this process started (Linux /proc); falls back to import time."""
    now = time.monotonic()
    try:
        with open("/proc/self/stat") as f:
            start_ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/uptime") as f:
            uptime = float(f.read().split()[0])
        age = uptime - start_ticks / os.sysconf("SC_CLK_TCK")
        if 0 <= age < 86400:
            return now - age
    except Exception:
        pass
    return now


_PROCESS_T0 = _process_start_monotonic()


@dataclass
class Stage:
    name: str
    fn: Callable[[object], np.ndarray]
    # seconds per row (from profile_stages or a previous run); refined online. None = unknown -> pilot first
    sec_per_row: Optional[float] = None
    # one-off setup (model load), run lazily; its time counts against the budget. setup_s = its estimated cost
    setup: Optional[Callable[[], None]] = None
    setup_s: Optional[float] = None
    _ready: bool = field(default=False, repr=False)
    _failed: bool = field(default=False, repr=False)

    def ensure_ready(self, timeout: Optional[float] = None):
        """Run setup() once. With a timeout, setup runs in a daemon thread; if it doesn't finish in time the
        stage is marked failed (the thread is abandoned) so the deadline holds. Raises on setup errors."""
        if self._ready:
            return
        t = time.monotonic()
        if self.setup is not None:
            if timeout is None:
                self.setup()
            else:
                box = {}

                def run():
                    try:
                        self.setup()
                    except BaseException as e:  # noqa: BLE001
                        box["err"] = e

                th = threading.Thread(target=run, daemon=True)
                th.start()
                th.join(max(0.0, timeout))
                if th.is_alive():
                    self._failed = True
                    raise TimeoutError(f"setup did not finish within {timeout:.1f}s")
                if "err" in box:
                    raise box["err"]
        self.setup_s = time.monotonic() - t
        self._ready = True

    def setup_cost(self) -> float:
        if self._ready or self.setup is None:
            return 0.0
        return self.setup_s if self.setup_s is not None else 0.0


class _OutOfTime(Exception):
    pass


def _take(X, sl: slice):
    """Row-slice numpy arrays, pandas / polars frames, lists or dicts of arrays."""
    if isinstance(X, dict):
        return {k: v[sl] for k, v in X.items()}
    if hasattr(X, "iloc"):
        return X.iloc[sl]
    return X[sl]


def _reorder(X, perm: np.ndarray):
    """Rows of X in the order perm (numpy arrays, pandas / polars frames, lists, dicts of those)."""
    if isinstance(X, dict):
        return {k: _reorder(v, perm) for k, v in X.items()}
    if hasattr(X, "iloc"):
        return X.iloc[perm]
    if isinstance(X, (list, tuple)):
        return [X[i] for i in perm]
    return X[perm]


def _nrows(X) -> int:
    if isinstance(X, dict):
        return len(next(iter(X.values())))
    if hasattr(X, "shape"):
        return int(X.shape[0])
    return len(X)


def _fmt(v, as_int: bool = False) -> str:
    if isinstance(v, str):
        return v                                     # strings pass through (e.g. ranked item lists)
    return str(int(v)) if as_int else repr(float(v))


def _sep(fmt: str) -> str:
    """fmt: "csv" / "tsv" (float values) or "csv_int" / "tsv_int" (integer values, e.g. offered item ids)."""
    return "," if fmt.startswith("csv") else "\t"


class _Deadline:
    def __init__(self, budget_s: float, safety_s: float, t0: Optional[float]):
        self.t0 = _PROCESS_T0 if t0 is None else t0
        self.end = self.t0 + budget_s - safety_s

    def left(self) -> float:
        return self.end - time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.t0


def _tmp_name(path: str) -> str:
    d, b = os.path.split(path)
    return os.path.join(d, f".{b}.tmp{os.getpid()}")


def _clean_tmp(path: str):
    d, b = os.path.split(path)
    for f in glob.glob(os.path.join(d or ".", f".{glob.escape(b)}.tmp*")):
        try:
            os.remove(f)
        except OSError:
            pass


def write_atomic(path: str, ids, preds: np.ndarray, header=("id", "pred"), fmt: str = "csv"):
    """Write the full prediction file via a hidden tmp file + os.replace (atomic on POSIX, same filesystem)."""
    tmp = _tmp_name(path)
    try:
        if fmt == "npy":
            with open(tmp, "wb") as f:
                np.save(f, preds)
                f.flush()
                os.fsync(f.fileno())
        else:
            sep, as_int = _sep(fmt), fmt.endswith("_int")
            with open(tmp, "w") as f:
                if header:
                    f.write(sep.join(header) + "\n")
                f.writelines(f"{i}{sep}{_fmt(p, as_int)}\n" for i, p in zip(ids, preds))
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def run_anytime(
    X,
    stages: Sequence[Stage],
    out_path: str,
    ids=None,
    budget_s: float = 600.0,
    safety_s: float = 30.0,
    mode: str = "replace",
    chunk_rows: int = 50_000,
    snapshot_every_s: float = 20.0,
    t0: Optional[float] = None,
    header=("id", "pred"),
    fmt: str = "csv",
    fill_value: float = 0.0,
    pilot_rows: int = 1000,
    log_path: Optional[str] = None,
    verbose: bool = True,
    order=None,
) -> dict:
    """Run stages cheapest → best under a wall-clock budget. Returns a report dict (also logged as JSON).
    fill_value: written for any row no stage could predict (stage-0 failure, non-finite stage-0 output).
    order: optional permutation of 0..n-1 = the order in which rows are upgraded (value-ordered anytime: put the
    rows with the largest expected gain from the better stages first, so a deadline cuts off the least valuable
    rows). Stage fns see rows in this order. mode="replace" still writes the file in the ORIGINAL row order;
    mode="append" streams rows in processing order (each line carries its id)."""
    assert mode in ("replace", "append")
    assert len(stages) >= 1
    n = _nrows(X)
    ids = np.arange(n) if ids is None else np.asarray(ids)
    assert len(ids) == n, "ids / X length mismatch"
    perm = None
    if order is not None:
        perm = np.asarray(order, dtype=np.int64)
        if perm.shape != (n,) or not np.array_equal(np.sort(perm), np.arange(n)):
            raise ValueError("order must be a permutation of 0..n-1")
        X = _reorder(X, perm)
    ids_proc = ids if perm is None else ids[perm]     # ids in processing order
    dl = _Deadline(budget_s, safety_s, t0)
    report = {"n_rows": n, "mode": mode, "budget_s": budget_s, "safety_s": safety_s, "stages": {}, "events": [],
              "errors": []}
    if mode == "replace":
        _clean_tmp(out_path)

    def log(msg):
        report["events"].append(f"{dl.elapsed():8.2f}s {msg}")
        if verbose:
            print(f"[anytime {dl.elapsed():7.2f}s] {msg}", file=sys.stderr, flush=True)

    best = np.full(n, np.nan)
    level = np.full(n, -1, dtype=np.int16)       # which stage produced each row (-1 = none / fill)
    state = {"dirty": False, "last_snap": time.monotonic(), "fh": None, "snap_s": 0.0, "written": 0,
             "file_ok": False}

    def snapshot(reason: str, force: bool = False):
        """Atomic full rewrite. Skipped (unless forced) when it would not finish before the deadline."""
        if mode != "replace":
            return
        if not force and dl.left() < 1.2 * state["snap_s"]:
            log(f"snapshot skipped ({reason}): {dl.left():.2f}s left < write cost {state['snap_s']:.2f}s")
            return
        out = np.where(np.isfinite(best), best, fill_value)
        if perm is not None:                     # back to the original row order
            o = np.empty_like(out)
            o[perm] = out
            out = o
        t = time.monotonic()
        write_atomic(out_path, ids, out, header, fmt)
        state["snap_s"] = max(state["snap_s"], time.monotonic() - t)
        state["dirty"] = False
        state["file_ok"] = True
        state["last_snap"] = time.monotonic()
        log(f"snapshot ({reason}, {state['snap_s']:.2f}s); rows by stage: "
            f"{np.bincount(level + 1, minlength=len(stages) + 1)[1:].tolist()}")

    def _write_rows(sl: slice, p: np.ndarray):
        fh = state["fh"]
        sep = _sep(fmt)
        fh.writelines(f"{i}{sep}{_fmt(v, fmt.endswith('_int'))}\n" for i, v in zip(ids_proc[sl], p))
        fh.flush()
        if fh is not sys.stdout:
            os.fsync(fh.fileno())
        state["written"] = sl.stop

    def _finish():
        report["elapsed_s"] = round(dl.elapsed(), 3)
        report["rows_by_stage"] = {st.name: int((level == k).sum()) for k, st in enumerate(stages)}
        report["rows_fill"] = int((level < 0).sum()) if mode == "replace" else max(0, state["written"] - int((level >= 0).sum()))
        report["rows_written"] = n if (mode == "replace" and state["file_ok"]) else state["written"]
        report["rows_unpredicted"] = n - report["rows_written"]
        if log_path:
            with open(log_path, "w") as f:
                json.dump(report, f, indent=1)

    # SIGTERM / SIGINT: make sure a complete file exists, then exit. (SIGKILL can't be caught: snapshots cover it.)
    def _on_signal(signum, _frame):
        log(f"signal {signum}: final flush")
        try:
            if mode == "replace" and (state["dirty"] or not state["file_ok"]):
                snapshot("signal", force=True)
            elif mode == "append" and state["fh"] is not None:
                rest = slice(state["written"], n)
                _write_rows(rest, np.full(rest.stop - rest.start, fill_value))
        finally:
            _finish()
            os._exit(0)

    old_handlers = {}
    for s in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[s] = signal.signal(s, _on_signal)
        except ValueError:  # not in main thread
            pass

    def need_s(k: int, rows: int) -> Optional[float]:
        st = stages[k]
        if st.sec_per_row is None:
            return None
        return st.setup_cost() + st.sec_per_row * rows

    def timed(k: int, sl: slice):
        """Run stage k on rows sl. Returns (preds, bad_mask) or None if the stage raised (it is then disabled)."""
        st = stages[k]
        try:
            st.ensure_ready(timeout=max(0.0, dl.left() - 1.5 * state["snap_s"]) if k > 0 else None)
            t = time.monotonic()
            p = np.asarray(st.fn(_take(X, sl)), dtype=np.float64).reshape(-1)
            dt = time.monotonic() - t
            rows = sl.stop - sl.start
            if len(p) != rows:
                raise ValueError(f"returned {len(p)} preds for {rows} rows")
        except Exception as e:  # a failing stage must never cost us the rows we already have
            st._failed = True
            msg = f"stage {st.name} FAILED: {type(e).__name__}: {str(e)[:200]}"
            report["errors"].append(msg)
            log(msg)
            return None
        s = report["stages"].setdefault(st.name, {"rows": 0, "sec": 0.0})
        s["rows"] += rows
        s["sec"] += dt
        s["setup_s"] = round(st.setup_s or 0.0, 3)
        st.sec_per_row = s["sec"] / s["rows"]
        bad = ~np.isfinite(p)
        if bad.any():
            log(f"stage {st.name}: {int(bad.sum())} non-finite preds")
        return p, bad

    def pilot(k: int) -> bool:
        """Measure an unknown stage on a small slice, if its setup estimate fits. Returns False if it can't run."""
        st = stages[k]
        if st._failed:
            return False
        if st.setup_cost() > dl.left():
            log(f"stage {st.name}: setup estimate {st.setup_cost():.1f}s > {dl.left():.1f}s left; skipped")
            return False
        if st.sec_per_row is None:
            r = timed(k, slice(0, min(n, pilot_rows)))
            if r is None:
                return False
        return True

    chunks = [slice(i, min(i + chunk_rows, n)) for i in range(0, n, chunk_rows)]

    try:
        if mode == "replace":
            # stage 0 on everything, as fast as possible; on failure every row gets fill_value
            for sl in chunks:
                r = timed(0, sl)
                if r is None:
                    break
                p, bad = r
                best[sl] = np.where(bad, np.nan, p)
                level[sl] = np.where(bad, -1, 0)
            snapshot("stage0 complete", force=True)
            for k in range(1, len(stages)):
                st = stages[k]
                if not pilot(k):
                    continue
                for sl in chunks:
                    rows = sl.stop - sl.start
                    need = need_s(k, rows) or 0.0
                    if dl.left() <= need + 1.5 * state["snap_s"]:
                        log(f"stage {st.name}: stop at row {sl.start}, left {dl.left():.1f}s < need {need:.1f}s + write")
                        raise _OutOfTime
                    r = timed(k, sl)
                    if r is None:
                        break
                    p, bad = r
                    upd = ~bad
                    best[sl] = np.where(upd, p, best[sl])
                    level[sl] = np.where(upd, k, level[sl])
                    state["dirty"] = True
                    if (time.monotonic() - state["last_snap"] >= snapshot_every_s
                            or dl.left() <= 3 * state["snap_s"] + need):
                        snapshot(f"{st.name} @ row {sl.stop}")
                if state["dirty"]:
                    snapshot(f"{st.name} done")
        else:
            fh = sys.stdout if out_path == "-" else open(out_path, "w")
            state["fh"] = fh
            sep = _sep(fmt)
            if header:
                fh.write(sep.join(header) + "\n")
                fh.flush()
            # pilot unknown stages cheapest-first, each only while the time left still allows it
            for k in range(len(stages)):
                if dl.left() <= 0:
                    break
                pilot(k)
            for sl in chunks:
                remaining = n - sl.start
                rows = sl.stop - sl.start
                # best stage that can finish ALL remaining rows in time (setup counted once)
                k = None
                for j in range(len(stages) - 1, -1, -1):
                    nd = need_s(j, remaining)
                    if not stages[j]._failed and nd is not None and nd * 1.15 <= dl.left():
                        k = j
                        break
                p = None
                if k is not None:
                    r = timed(k, sl)
                    if r is not None:
                        p, bad = r
                        if bad.any() and k > 0 and not stages[0]._failed:
                            r0 = timed(0, sl)
                            if r0 is not None:
                                p = np.where(bad, r0[0], p)
                if p is None:  # nothing fits or stage failed: stage 0 if it is usable at all, else fill
                    r0 = None if (k == 0 or stages[0]._failed) else timed(0, sl)
                    p = r0[0] if r0 is not None else np.full(rows, fill_value)
                    k = 0 if r0 is not None else -1
                p = np.where(np.isfinite(p), p, fill_value)
                best[sl] = p
                level[sl] = k
                _write_rows(sl, p)
    except _OutOfTime:
        if mode == "replace" and state["dirty"]:
            snapshot("deadline")
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)
        if state["fh"] is not None and state["fh"] is not sys.stdout:
            state["fh"].close()
        _finish()
    log(f"done: rows by stage {report['rows_by_stage']}, fill {report['rows_fill']}, "
        f"unwritten {report['rows_unpredicted']}, errors {len(report['errors'])}")
    return report


def profile_stages(X, stages: Sequence[Stage], rows: int = 20_000, repeats: int = 2) -> dict:
    """Seconds per 1k rows and setup seconds for each stage, on the first `rows` rows.
    Run this on the VM EARLY each round: it decides which models can ship under the limit.
    The measured speeds are stored on the Stage objects, so run_anytime() can use them without a pilot."""
    sl = slice(0, min(rows, _nrows(X)))
    out = {}
    for st in stages:
        st.ensure_ready()
        best = float("inf")
        for _ in range(repeats):
            t = time.monotonic()
            st.fn(_take(X, sl))
            best = min(best, time.monotonic() - t)
        out[st.name] = {"setup_s": round(st.setup_s or 0.0, 3), "s_per_1k_rows": round(1000 * best / (sl.stop - sl.start), 5)}
        st.sec_per_row = best / (sl.stop - sl.start)
    return out


def budget_table(profile: dict, n_rows: int, budget_s: float) -> str:
    """Human-readable: projected runtime of each stage on n_rows vs the budget."""
    lines = [f"{'stage':<16}{'setup s':>9}{'s/1k':>10}{'total s':>10}  fits {budget_s:.0f}s?"]
    for name, p in profile.items():
        tot = p["setup_s"] + p["s_per_1k_rows"] * n_rows / 1000
        lines.append(f"{name:<16}{p['setup_s']:>9.2f}{p['s_per_1k_rows']:>10.4f}{tot:>10.1f}  {'yes' if tot < budget_s else 'NO'}")
    return "\n".join(lines)


if __name__ == "__main__":
    # demo: python -m toolkit.anytime [budget_s] [mode]
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
    mode = sys.argv[2] if len(sys.argv) > 2 else "replace"
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200_000, 8))

    def slow(per_row):
        def f(x):
            time.sleep(per_row * len(x))
            return x[:, 0] * 0.5
        return f

    stages = [Stage("pop", lambda x: np.zeros(len(x))), Stage("gbdt", slow(2e-6)), Stage("big", slow(4e-5))]
    print(budget_table(profile_stages(X, stages, rows=5000, repeats=1), len(X), budget))
    rep = run_anytime(X, stages, out_path=f"anytime_demo_{mode}.csv", budget_s=budget, safety_s=0.5,
                      mode=mode, chunk_rows=10_000, snapshot_every_s=0.5, t0=time.monotonic())
    print(json.dumps({k: rep[k] for k in ("elapsed_s", "rows_by_stage", "rows_fill", "rows_unpredicted")}))
