#!/usr/bin/env python3
"""Reproducible rank blending, driven by a JSON recipe (see blends/).

  python blend.py val   blends/example_lag.json   # score the recipe on a validation cache
  python blend.py final blends/v68_nn25.json      # write the submission and <out>.manifest.json

Every component is turned into normalised ranks (rankdata / n); a glob that matches several files (e.g. SlateNet
seeds) is rank-averaged and re-ranked first. The blend is the weighted mean of the component ranks, so it lies in
(0, 1]. One component may carry a lag-dependent weight: {"lag": {"hours": [...], "weight": [...]}} interpolates its
weight on hours since the cutoff (the v21/v22 SlateNet schedule) and the other components share the rest in
proportion to their static weights.

Sources: "final" is a submission CSV (joined by rowid) or a .npy aligned with $DATA_DIR/final_Rev.npy (what
pipeline.py / slatenet.py write with CACHE_X=1); "val" is a .npy aligned with the validation cache
$DATA_DIR/{val_prefix}yva.npy. Paths may use $DATA_DIR (default data) and, in "val" sources, {pre} for the
recipe's val_prefix.

final also writes <out>.manifest.json with the recipe, the sha256 of every input file and of the output, and the git
commit, so any uploaded file can be traced back to exactly what produced it.
"""
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

CUT = 1737331200 + 7 * 86400  # 2025-01-27 00:00 UTC
os.environ.setdefault("DATA_DIR", "data")
DATA = os.environ["DATA_DIR"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files_of(pattern):
    fs = sorted(glob.glob(os.path.expandvars(pattern)))
    if not fs:
        sys.exit(f"no file matches {pattern!r}")
    return fs


def read_csv_scores(path, rowids):
    import polars as pl
    s = pl.read_csv(path, schema_overrides={"rowid": pl.Utf8})
    m = dict(zip(s["rowid"].to_list(), s["predicted_probability"].to_list()))
    miss = [r for r in rowids[:1000] if r not in m]
    if len(m) != len(rowids) or miss:
        sys.exit(f"{path}: {len(m):,} rowids, evaluation has {len(rowids):,}; not a full submission")
    return np.array([m[r] for r in rowids], np.float64)


def component_ranks(pattern, ctx, used):
    """Normalised ranks of one component in ctx's row order; a multi-file glob is rank-averaged."""
    rks = []
    for f in files_of(pattern):
        used.append(f)
        if f.endswith(".csv"):
            if ctx["mode"] != "final":
                sys.exit(f"{f}: validation sources must be .npy arrays aligned with the validation cache")
            v = read_csv_scores(f, ctx["rowids"])
        else:
            v = np.load(f).astype(np.float64).ravel()  # recent scipy ranks float32 in float32, merging near-ties
            if ctx["mode"] == "final":
                rev = ctx["rev"]()
                if len(v) != len(rev):
                    sys.exit(f"{f}: {len(v):,} values, final_Rev.npy has {len(rev):,}")
                out = np.empty(len(v)); out[rev] = v; v = out   # cache order -> evaluation-file order
            elif len(v) != ctx["n"]:
                sys.exit(f"{f}: {len(v):,} values, validation cache has {ctx['n']:,} rows")
        rks.append(rankdata(v) / len(v))
    r = np.mean(rks, 0)
    return rankdata(r) / len(r) if len(rks) > 1 else r


def blend_weights(comps, hrs):
    """(n_rows x n_components) weights: static, except one optional lag-dependent component."""
    w = np.array([float(c["weight"]) for c in comps])
    W = np.tile(w / w.sum(), (len(hrs), 1))
    lag = [k for k, c in enumerate(comps) if "lag" in c]
    if len(lag) > 1:
        sys.exit("at most one component can have a lag-dependent weight")
    if lag:
        k = lag[0]; sched = comps[k]["lag"]
        wl = np.interp(hrs, sched["hours"], sched["weight"])
        rest = np.arange(len(comps)) != k
        W[:, rest] = (w[rest] / w[rest].sum())[None, :] * (1 - wl)[:, None]
        W[:, k] = wl
    return W


def paired_ci(y, a, b, n_boot=200, seed=0):
    """Event-level paired bootstrap of AUC(b) - AUC(a); rows are grouped 10 per event."""
    ne = len(y) // 10; Y, A, B = y.reshape(ne, 10), a.reshape(ne, 10), b.reshape(ne, 10)
    rng = np.random.default_rng(seed); d = []
    for _ in range(n_boot):
        i = rng.integers(0, ne, ne)
        d.append(roc_auc_score(Y[i].ravel(), B[i].ravel()) - roc_auc_score(Y[i].ravel(), A[i].ravel()))
    return np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5)


def git_state():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                                    capture_output=True, text=True).stdout.strip())
        return commit or None, dirty
    except OSError:
        return None, None


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("val", "final"):
        sys.exit(__doc__)
    mode, recipe_path = sys.argv[1], sys.argv[2]
    with open(recipe_path) as f:
        R = json.load(f)
    comps = R["components"]
    used = []
    if mode == "val":
        pre = R.get("val_prefix", "")
        y = np.load(f"{DATA}/{pre}yva.npy")
        ctx = dict(mode="val", n=len(y))
        hrs = np.zeros(len(y))
        if any("lag" in c for c in comps):
            cols = open(f"{DATA}/{pre}cols.txt").read().split("\n")
            hrs = np.asarray(np.load(f"{DATA}/{pre}Xva.npy", mmap_mode="r")[:, cols.index("hrs_since_cut")], np.float64)
        missing = [c["name"] for c in comps if "val" not in c]
        if missing:
            sys.exit(f"components without a 'val' source: {missing}")
        Rk = np.column_stack([component_ranks(c["val"].replace("{pre}", pre), ctx, used) for c in comps])
        b = (blend_weights(comps, hrs) * Rk).sum(1)
        ref = next((k for k, c in enumerate(comps) if c["name"] == R.get("reference")), 0)
        print(f"recipe {R.get('name', recipe_path)}: {len(y):,} validation rows, {int(y.sum()):,} clicks")
        for k, c in enumerate(comps):
            print(f"  {c['name']:20s} AUC {roc_auc_score(y, Rk[:, k]):.5f}")
        print(f"  {'blend':20s} AUC {roc_auc_score(y, b):.5f}")
        m, lo, hi = paired_ci(y, Rk[:, ref], b)
        print(f"  blend vs {comps[ref]['name']}: {m:+.5f} (95% CI {lo:+.5f} .. {hi:+.5f}, event bootstrap)")
        if any("lag" in c for c in comps):
            for a_, b_ in ((0, 24), (24, 48), (48, np.inf)):
                s = (hrs >= a_) & (hrs < b_)
                if s.any() and y[s].min() < y[s].max():
                    print(f"  lag {a_:>2}-{b_:<4}h  {s.mean():6.1%} of rows  {comps[ref]['name']} "
                          f"{roc_auc_score(y[s], Rk[s, ref]):.5f}  blend {roc_auc_score(y[s], b[s]):.5f}")
        return

    E = np.load(f"{DATA}/eval.npz")
    rowids = E["r_rowid"]
    hrs = (E["e_ts"][E["r_ev"]] - CUT) / 3600
    rev_cache = []
    def rev():
        if not rev_cache:
            p = f"{DATA}/final_Rev.npy"
            rev_cache.append(np.load(p)); used.append(p)
        return rev_cache[0]
    ctx = dict(mode="final", rowids=rowids, rev=rev)
    missing = [c["name"] for c in comps if "final" not in c]
    if missing:
        sys.exit(f"components without a 'final' source: {missing}")
    Rk = np.column_stack([component_ranks(c["final"], ctx, used) for c in comps])
    b = (blend_weights(comps, hrs) * Rk).sum(1)
    assert np.isfinite(b).all() and b.min() >= 0 and b.max() <= 1
    out = R.get("out", f"submission_{R.get('name', 'blend')}.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write("rowid,predicted_probability\n")
        for r, v in zip(rowids, b):
            f.write(f"{r},{v:.8g}\n")
    commit, dirty = git_state()
    man = dict(recipe=R, recipe_path=recipe_path, created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               git_commit=commit, git_dirty=dirty, data_dir=DATA,
               inputs={p: sha256(p) for p in dict.fromkeys(used + [f"{DATA}/eval.npz"])},
               output=out, output_sha256=sha256(out))
    with open(out + ".manifest.json", "w") as f:
        json.dump(man, f, indent=1)
    corr = {c["name"]: round(float(np.corrcoef(Rk[:, k], b)[0, 1]), 5) for k, c in enumerate(comps)}
    print(f"wrote {out} ({len(b):,} rows) and {out}.manifest.json; rank corr of blend with components {corr}")


if __name__ == "__main__":
    main()
