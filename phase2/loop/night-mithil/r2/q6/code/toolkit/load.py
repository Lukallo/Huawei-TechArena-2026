"""Generic data loader for unknown on-site data: `python -m toolkit.load DATA_DIR` prints a profile of every file.

First 10 minutes of each round: run this, read the profile, decide the id / group / time / target columns.
Reads csv / tsv / parquet / feather / json(l) / npz / npy with polars if present, else pandas. Caches each table
to parquet (or npz) under DATA_DIR/.cache so later loads take seconds.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None
import pandas as pd

EXTS = (".csv", ".tsv", ".txt", ".parquet", ".pq", ".feather", ".arrow", ".json", ".jsonl", ".ndjson", ".npz", ".npy")


def read(path: str, lazy: bool = False, n_rows: int | None = None):
    """Read one file into a polars DataFrame (pandas if polars is missing). npz/npy return numpy objects."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        return dict(np.load(path, allow_pickle=False))
    if ext == ".npy":
        return np.load(path, mmap_mode="r")
    if pl is not None:
        if ext in (".csv", ".tsv", ".txt"):
            sep = "\t" if ext == ".tsv" or _sniff_tab(path) else ","
            f = pl.scan_csv(path, separator=sep, infer_schema_length=50_000, try_parse_dates=True, n_rows=n_rows)
            return f if lazy else f.collect()
        if ext in (".parquet", ".pq"):
            f = pl.scan_parquet(path, n_rows=n_rows)
            return f if lazy else f.collect()
        if ext in (".feather", ".arrow"):
            return pl.read_ipc(path, n_rows=n_rows)
        if ext in (".jsonl", ".ndjson"):
            return pl.read_ndjson(path, n_rows=n_rows)
        if ext == ".json":
            return pl.read_json(path)
    if ext in (".csv", ".tsv", ".txt"):
        return pd.read_csv(path, sep=None, engine="python", nrows=n_rows)
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext in (".feather", ".arrow"):
        return pd.read_feather(path)
    return pd.read_json(path, lines=ext != ".json")


def _sniff_tab(path):
    with open(path, "rb") as f:
        head = f.read(4096)
    return head.count(b"\t") > head.count(b",")


def cached(path: str):
    """read() with a parquet cache next to the data (polars only); falls back to plain read."""
    if pl is None or os.path.splitext(path)[1].lower() in (".parquet", ".pq", ".npz", ".npy"):
        return read(path)
    cdir = os.path.join(os.path.dirname(path) or ".", ".cache")
    cpath = os.path.join(cdir, os.path.basename(path) + ".parquet")
    if os.path.exists(cpath) and os.path.getmtime(cpath) >= os.path.getmtime(path):
        return pl.read_parquet(cpath)
    df = read(path)
    if isinstance(df, pl.DataFrame):
        os.makedirs(cdir, exist_ok=True)
        df.write_parquet(cpath)
    return df


def profile(df, name: str = "", max_cols: int = 60) -> str:
    """Per column: dtype, null %, n_unique, min / max or top values, and a role guess (id / time / target / list / cat / num)."""
    if isinstance(df, dict):
        return "\n".join(f"{name}[{k}]: shape {v.shape} dtype {v.dtype}" for k, v in df.items())
    if isinstance(df, np.ndarray):
        return f"{name}: ndarray shape {df.shape} dtype {df.dtype}"
    if pl is not None and not isinstance(df, pl.DataFrame):
        df = pl.from_pandas(df)
    n = df.height
    lines = [f"== {name}: {n:,} rows x {df.width} cols, ~{df.estimated_size('mb'):.0f} MB"]
    for c in df.columns[:max_cols]:
        s = df[c]
        dt = str(s.dtype)
        nulls = s.null_count() / max(n, 1)
        try:
            nu = s.n_unique()
        except Exception:
            nu = -1
        role = _role(c, s, nu, n)
        if s.dtype.is_numeric() or "Date" in dt or "Time" in dt:
            rng = f"[{s.min()} .. {s.max()}]"
        elif dt.startswith("List"):
            lens = s.list.len()
            rng = f"len mean {lens.mean():.1f} max {lens.max()}"
        else:
            top = s.value_counts(sort=True).head(3)
            rng = "top " + ", ".join(f"{r[0]!s:.20}({r[1]})" for r in top.iter_rows())
        lines.append(f"  {c:<28}{dt:<16}null {nulls:6.1%}  uniq {nu:>10,}  {role:<7} {rng}")
    if df.width > max_cols:
        lines.append(f"  ... {df.width - max_cols} more columns")
    return "\n".join(lines)


def _role(c, s, nu, n):
    lc = c.lower()
    tok = set(lc.replace("-", "_").split("_"))  # whole-word match: "counts" is not "ts", "category" is not "y"
    dt = str(s.dtype)
    if dt.startswith("List"):
        return "list"
    if tok & {"label", "target", "click", "clicked", "y", "is"} and 0 < nu <= 3:
        return "TARGET?"
    if tok & {"time", "ts", "date", "timestamp", "t"} or "Date" in dt or "Time" in dt:
        return "time"
    if lc.endswith("id") or lc.endswith("_id") or lc in ("user", "item", "session", "event"):
        return "id"
    if not s.dtype.is_numeric():
        return "cat"
    return "num" if nu > 50 else "cat/num"


def scan(data_dir: str) -> dict:
    """Load every supported file under data_dir (non-recursive into .cache) and print profiles."""
    out = {}
    for root, dirs, files in os.walk(data_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in sorted(files):
            if f.lower().endswith(EXTS):
                p = os.path.join(root, f)
                t = time.monotonic()
                try:
                    df = cached(p)
                except Exception as e:  # keep going: one bad file must not block the round
                    print(f"!! {p}: {type(e).__name__}: {e}")
                    continue
                print(profile(df, os.path.relpath(p, data_dir)) + f"\n  (loaded in {time.monotonic() - t:.1f}s)")
                out[os.path.relpath(p, data_dir)] = df
    return out


if __name__ == "__main__":
    scan(sys.argv[1] if len(sys.argv) > 1 else "data")
