"""Anytime inference wrapper for time-limited, partially scored submissions.

Phase 2 rule (organisers' email, 2026-11-06): inference runs on NEW data in an isolated VM with a
time limit; past it, execution is cut off and ONLY THE PREDICTIONS RETURNED SO FAR ARE SCORED.

So the output must be valid at every instant. This module guarantees that, two ways:

  mode="replace"  (the output is one file read after the run)
      1. Stage 0 (cheapest model, e.g. popularity) predicts EVERY row; the whole file is written
         atomically (tmp file + os.replace), so a valid complete file exists within seconds.
      2. Better stages then upgrade the rows chunk by chunk; after each chunk (or every
         `snapshot_every_s`) the full file is atomically re-written. A kill at any moment
         leaves the last complete snapshot: every row predicted, the best model available so far.

  mode="append"   (rows are scored as they stream out, e.g. stdout or an appended file)
      Rows can't be revised once written, so per chunk we pick the BEST stage whose measured
      throughput still finishes all remaining rows inside the budget, falling back to cheaper
      stages if we fall behind. Every chunk is flushed (and fsynced) before the next starts.

Both modes keep their own deadline (`budget_s` minus `safety_s`), measured from process start
or from `t0`, and flush on SIGTERM / SIGINT. Unknown at the venue: the real limit, the output
format and whether SIGTERM is sent before a kill. Set `budget_s` BELOW the announced limit.

Usage (see __main__ for a runnable demo, and toolkit/README.md):

    from toolkit.anytime import Stage, run_anytime
    stages = [Stage("pop", pop_predict), Stage("gbdt", gbdt_predict), Stage("blend", blend_predict)]
    report = run_anytime(X, stages, out_path="preds.csv", ids=ids, budget_s=600, safety_s=60)

Each stage's `fn(X_chunk) -> 1-D float array` must be pure (no state between chunks) and order-preserving.
Stages are listed cheapest → best. Only numpy is required.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

_PROCESS_T0 = time.monotonic()


@dataclass
class Stage:
    name: str
    fn: Callable[[object], np.ndarray]
    # optional prior estimate of seconds per row (e.g. from a profile run); refined online
    sec_per_row: Optional[float] = None
    # optional one-off setup (model load) run lazily; its time counts against the budget
    setup: Optional[Callable[[], None]] = None
    _ready: bool = field(default=False, repr=False)

    def ensure_ready(self):
        if not self._ready:
            if self.setup is not None:
                self.setup()
            self._ready = True


def _take(X, sl: slice):
    """Row-slice numpy arrays, pandas / polars frames, lists or dicts of arrays."""
    if isinstance(X, dict):
        return {k: v[sl] for k, v in X.items()}
    if hasattr(X, "iloc"):
        return X.iloc[sl]
    return X[sl]


def _nrows(X) -> int:
    if isinstance(X, dict):
        return len(next(iter(X.values())))
    if hasattr(X, "shape"):
        return int(X.shape[0])
    return len(X)


def _fmt(v: float) -> str:
    return repr(float(v)) if np.isfinite(v) else "0.0"


class _Deadline:
    def __init__(self, budget_s: float, safety_s: float, t0: Optional[float]):
        self.t0 = _PROCESS_T0 if t0 is None else t0
        self.end = self.t0 + budget_s - safety_s

    def left(self) -> float:
        return self.end - time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.t0


def write_atomic(path: str, ids, preds: np.ndarray, header=("id", "pred"), fmt: str = "csv"):
    """Write the full prediction file via tmp + os.replace (atomic on POSIX, same filesystem)."""
    tmp = f"{path}.tmp{os.getpid()}"
    if fmt == "npy":
        with open(tmp, "wb") as f:
            np.save(f, preds)
            f.flush()
            os.fsync(f.fileno())
    else:
        sep = "," if fmt == "csv" else "\t"
        with open(tmp, "w") as f:
            if header:
                f.write(sep.join(header) + "\n")
            f.writelines(f"{i}{sep}{_fmt(p)}\n" for i, p in zip(ids, preds))
            f.flush()
            os.fsync(f.fileno())
    os.replace(tmp, path)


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
    log_path: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    """Run stages cheapest → best under a wall-clock budget. Returns a report dict (also logged as JSON)."""
    assert mode in ("replace", "append")
    assert len(stages) >= 1
    n = _nrows(X)
    ids = np.arange(n) if ids is None else np.asarray(ids)
    assert len(ids) == n, "ids / X length mismatch"
    dl = _Deadline(budget_s, safety_s, t0)
    report = {"n_rows": n, "mode": mode, "budget_s": budget_s, "safety_s": safety_s, "stages": {}, "events": []}

    def log(msg):
        report["events"].append(f"{dl.elapsed():8.2f}s {msg}")
        if verbose:
            print(f"[anytime {dl.elapsed():7.2f}s] {msg}", file=sys.stderr, flush=True)

    best = np.full(n, np.nan)
    level = np.full(n, -1, dtype=np.int16)       # which stage produced each row
    state = {"dirty": False, "last_snap": time.monotonic(), "fh": None, "snap_s": 0.0}

    def snapshot(reason: str):
        if mode == "replace" and np.isfinite(best).all():
            t = time.monotonic()
            write_atomic(out_path, ids, best, header, fmt)
            state["snap_s"] = max(state["snap_s"], time.monotonic() - t)  # reserve this for the final flush
            state["dirty"] = False
            state["last_snap"] = time.monotonic()
            log(f"snapshot ({reason}); rows by stage: {np.bincount(level + 1, minlength=len(stages) + 1)[1:].tolist()}")

    # flush on SIGTERM / SIGINT, then exit. (SIGKILL can't be caught: atomic snapshots cover it.)
    def _on_signal(signum, _frame):
        log(f"signal {signum}: final flush")
        if mode == "replace" and state["dirty"]:
            snapshot("signal")
        if state["fh"] is not None:
            state["fh"].flush()
        _finish()
        os._exit(0)

    old_handlers = {}
    for s in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[s] = signal.signal(s, _on_signal)
        except ValueError:  # not in main thread
            pass

    def _finish():
        report["elapsed_s"] = round(dl.elapsed(), 3)
        report["rows_by_stage"] = {st.name: int((level == k).sum()) for k, st in enumerate(stages)}
        report["rows_unpredicted"] = int((level < 0).sum())
        if log_path:
            with open(log_path, "w") as f:
                json.dump(report, f, indent=1)

    def timed(k: int, sl: slice) -> np.ndarray:
        st = stages[k]
        t = time.monotonic()
        st.ensure_ready()
        p = np.asarray(st.fn(_take(X, sl)), dtype=np.float64).reshape(-1)
        dt = time.monotonic() - t
        rows = sl.stop - sl.start
        if len(p) != rows:
            raise ValueError(f"stage {st.name} returned {len(p)} preds for {rows} rows")
        s = report["stages"].setdefault(st.name, {"rows": 0, "sec": 0.0})
        s["rows"] += rows
        s["sec"] += dt
        st.sec_per_row = s["sec"] / s["rows"]
        bad = ~np.isfinite(p)
        if bad.any():
            log(f"stage {st.name}: {int(bad.sum())} non-finite preds; kept previous value")
        return p, bad

    chunks = [slice(i, min(i + chunk_rows, n)) for i in range(0, n, chunk_rows)]

    try:
        if mode == "replace":
            # stage 0 on everything, as fast as possible
            for sl in chunks:
                p, bad = timed(0, sl)
                p[bad] = 0.0
                best[sl] = p
                level[sl] = 0
            state["dirty"] = True
            snapshot("stage0 complete")
            for k in range(1, len(stages)):
                st = stages[k]
                for sl in chunks:
                    rows = sl.stop - sl.start
                    need = (st.sec_per_row or 0.0) * rows
                    if dl.left() <= need + 1.5 * state["snap_s"]:
                        log(f"stage {st.name}: stop at row {sl.start}, left {dl.left():.1f}s < need {need:.1f}s")
                        raise _OutOfTime
                    p, bad = timed(k, sl)
                    upd = np.zeros(rows, bool)
                    upd[~bad] = True
                    best[sl] = np.where(upd, p, best[sl])
                    level[sl] = np.where(upd, k, level[sl])
                    state["dirty"] = True
                    # snapshot on schedule, and always before the time left drops below one snapshot's cost
                    if (time.monotonic() - state["last_snap"] >= snapshot_every_s
                            or dl.left() <= 3 * state["snap_s"] + need):
                        snapshot(f"{st.name} @ row {sl.stop}")
                if state["dirty"]:
                    snapshot(f"{st.name} complete")
        else:
            fh = sys.stdout if out_path == "-" else open(out_path, "w")
            state["fh"] = fh
            sep = "," if fmt == "csv" else "\t"
            if header:
                fh.write(sep.join(header) + "\n")
            # pilot: measure each stage's speed on a small slice (counts against budget, not written twice)
            pilot = slice(0, min(n, max(1000, chunk_rows // 20)))
            pilot_preds = {}
            for k in range(len(stages)):
                if stages[k].sec_per_row is None and dl.left() > 0:
                    pilot_preds[k] = timed(k, pilot)
            for sl in chunks:
                remaining = n - sl.start
                # best stage that can finish all remaining rows in time
                k = 0
                for j in range(len(stages) - 1, -1, -1):
                    spr = stages[j].sec_per_row
                    if spr is not None and spr * remaining * 1.15 <= dl.left():
                        k = j
                        break
                if dl.left() <= 0:
                    log(f"deadline reached at row {sl.start}")
                    raise _OutOfTime
                if k in pilot_preds and sl.start == 0 and pilot.stop >= sl.stop:
                    p, bad = pilot_preds[k]
                    p = p[: sl.stop]
                    bad = bad[: sl.stop]
                else:
                    p, bad = timed(k, sl)
                if bad.any() and k > 0:  # patch non-finite with stage 0
                    p0, _ = timed(0, sl)
                    p = np.where(bad, p0, p)
                p = np.where(np.isfinite(p), p, 0.0)
                best[sl] = p
                level[sl] = k
                fh.writelines(f"{i}{sep}{_fmt(v)}\n" for i, v in zip(ids[sl], p))
                fh.flush()
                if fh is not sys.stdout:
                    os.fsync(fh.fileno())
            if fh is not sys.stdout:
                fh.close()
            state["fh"] = None
    except _OutOfTime:
        if mode == "replace" and state["dirty"]:
            snapshot("deadline")
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)
        _finish()
    log(f"done: rows by stage {report['rows_by_stage']}, unpredicted {report['rows_unpredicted']}")
    return report


class _OutOfTime(Exception):
    pass


def profile_stages(X, stages: Sequence[Stage], rows: int = 20_000, repeats: int = 2) -> dict:
    """Seconds per 1k rows for each stage, on the first `rows` rows (setup timed separately).
    Use this on the VM EARLY each round: it decides which models can ship under the limit."""
    sl = slice(0, min(rows, _nrows(X)))
    out = {}
    for st in stages:
        t = time.monotonic()
        st.ensure_ready()
        setup = time.monotonic() - t
        best = float("inf")
        for _ in range(repeats):
            t = time.monotonic()
            st.fn(_take(X, sl))
            best = min(best, time.monotonic() - t)
        out[st.name] = {"setup_s": round(setup, 3), "s_per_1k_rows": round(1000 * best / (sl.stop - sl.start), 5)}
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
    rep = run_anytime(X, stages, out_path=f"/tmp/anytime_demo_{mode}.csv", budget_s=budget, safety_s=0.5,
                      mode=mode, chunk_rows=10_000, snapshot_every_s=0.5, t0=time.monotonic())
    print(json.dumps({k: rep[k] for k in ("elapsed_s", "rows_by_stage", "rows_unpredicted")}))
