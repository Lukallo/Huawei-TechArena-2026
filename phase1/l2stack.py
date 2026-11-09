#!/usr/bin/env python3
"""Level-2 stacking of level-1 model families, driven by a JSON recipe (see stacks/).

  python l2stack.py val   stacks/s4_gbdt_mnl.json   # diagnostics + CV of every stacker on the validation split
  python l2stack.py final stacks/s4_gbdt_mnl.json   # fit the recipe's stacker on the whole split, write the submission

Each family has two prediction sources, produced by the same recipe at two cutoffs:
  "val"   a .npy aligned with the validation cache $DATA_DIR/{val_prefix}yva.npy (model trained before the split's cutoff)
  "final" a .npy aligned with $DATA_DIR/final_Rev.npy (model trained on all 7 days, predicting evaluation.csv)
A glob that matches several files (seeds) is rank-averaged first. Every family enters as within-set normalised rank,
so the val-trained and final-trained models' different scales do not matter; the stacker learns how to combine ranks.

Stackers, all scored with 5-fold CV over events (one event per user on the first-event splits, so folds are user
groups) and compared with the equal-weight rank average by a paired event bootstrap:
  rankavg  equal-weight mean of ranks (the blend.py baseline)
  logit    logistic regression on logit(rank) of each family: learned weights
  meta     small LightGBM on the ranks + the recipe's context features: weights that vary by lag, history, activity
"""
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

os.environ.setdefault("DATA_DIR", "data")
DATA = os.environ["DATA_DIR"]
NB = int(os.environ.get("NBOOT", 200))
META = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
            num_threads=int(os.environ.get("N_THREADS", min(12, os.cpu_count() or 1))))
META_ROUNDS = int(os.environ.get("META_ROUNDS", 300))


def nrank(p):
    return rankdata(p) / len(p)


def load_family(pattern, n):
    fs = sorted(glob.glob(os.path.expandvars(pattern)))
    if not fs:
        sys.exit(f"no file matches {pattern!r}")
    ps = [np.load(f).ravel() for f in fs]
    for f, p in zip(fs, ps):
        if len(p) != n:
            sys.exit(f"{f}: {len(p):,} rows, expected {n:,}")
    return nrank(np.mean([nrank(p) for p in ps], 0)), fs


def logit(r):
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r))


def context(X, cols, names):
    return np.column_stack([X[:, cols.index(c)] for c in names]) if names else np.zeros((len(X), 0))


def design(R, C, method):
    if method == "logit":
        return logit(R)
    return np.column_stack([R, C])


def fit_predict(method, Atr, ytr, Ate):
    if method == "logit":
        return LogisticRegression(C=1.0, max_iter=1000).fit(Atr, ytr).decision_function(Ate)
    return lgb.train(META, lgb.Dataset(Atr, ytr), META_ROUNDS).predict(Ate, raw_score=True)


def within_auc(y, p):
    """Mean AUC over clicked events (ranking of the 10 candidates), the part of global AUC set by taste."""
    Y, P = y.reshape(-1, 10), p.reshape(-1, 10)
    m = Y.sum(1) > 0
    Y, P = Y[m], P[m]
    pos = (P * Y).sum(1, keepdims=True)
    return float(((P < pos).sum(1) + 0.5 * ((P == pos).sum(1) - 1)).mean() / 9)


def boot_diff(y, a, b, seed=0):
    """Paired event bootstrap of AUC(a) - AUC(b): mean and 95% interval."""
    rng = np.random.default_rng(seed); ne = len(y) // 10; d = []
    for _ in range(NB):
        w = np.repeat(np.bincount(rng.integers(0, ne, ne), minlength=ne), 10)
        d.append(roc_auc_score(y, a, sample_weight=w) - roc_auc_score(y, b, sample_weight=w))
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def load_val(rec):
    pre = rec.get("val_prefix", "")
    y = np.load(f"{DATA}/{pre}yva.npy")
    names = [f["name"] for f in rec["families"]]
    R = np.column_stack([load_family(f["val"].replace("{pre}", pre), len(y))[0] for f in rec["families"]])
    ctx = rec.get("context", [])
    C = np.zeros((len(y), 0))
    if ctx:
        cols = open(f"{DATA}/{pre}cols.txt").read().split("\n")
        C = context(np.load(f"{DATA}/{pre}Xva.npy", mmap_mode="r"), cols, ctx)
    return y, names, R, C


def run_val(rec):
    y, names, R, C = load_val(rec)
    log = []
    say = lambda s: (print(s, flush=True), log.append(s))
    say(f"split {rec.get('val_prefix', '')!r}: {len(y):,} rows, {len(y)//10:,} events, ctr {y.mean():.4f}")
    for j, n in enumerate(names):
        say(f"  {n:14s} AUC {roc_auc_score(y, R[:, j]):.5f}   within {within_auc(y, R[:, j]):.5f}")
    if len(names) > 1:
        rho = np.corrcoef(R.T)  # R holds ranks, so this is the Spearman correlation
        say("  spearman: " + "  ".join(f"{names[i]}~{names[j]} {rho[i, j]:.4f}"
                                       for i in range(len(names)) for j in range(i + 1, len(names))))
    base = R.mean(1)
    say(f"rankavg        AUC {roc_auc_score(y, base):.5f}   within {within_auc(y, base):.5f}")
    ne = len(y) // 10
    fold = np.repeat(np.random.default_rng(0).integers(0, 5, ne), 10)
    for method in ("logit", "meta"):
        A = design(R, C, method)
        oof = np.zeros(len(y))
        for k in range(5):
            tr, te = fold != k, fold == k
            oof[te] = fit_predict(method, A[tr], y[tr], A[te])
        m, lo, hi = boot_diff(y, oof, base)
        say(f"{method:14s} AUC {roc_auc_score(y, oof):.5f}   within {within_auc(y, oof):.5f}   "
            f"vs rankavg {m:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        if method == "logit":
            co = LogisticRegression(C=1.0, max_iter=1000).fit(A, y).coef_.ravel()
            say("  weights: " + "  ".join(f"{n} {c:.3f}" for n, c in zip(names, co / co.sum())))
    best = R[:, 0]
    if len(names) > 1:
        m, lo, hi = boot_diff(y, base, best)
        say(f"rankavg vs {names[0]} alone: {m:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    return log


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_final(rec):
    method = rec.get("method", "logit")
    rows = np.load(f"{DATA}/final_Rev.npy")
    E = np.load(f"{DATA}/eval.npz")
    rowid = E["r_rowid"][rows]
    n = len(rows)
    Rev, inputs = [], []
    for f in rec["families"]:
        r, fs = load_family(f["final"], n)
        Rev.append(r); inputs += fs
    Rev = np.column_stack(Rev)
    if method == "rankavg":
        p = Rev.mean(1)
    else:
        y, names, R, C = load_val(rec)
        Cev = np.zeros((n, 0))
        if rec.get("context"):
            cols = open(f"{DATA}/final_cols.txt").read().split("\n")
            Cev = context(np.load(f"{DATA}/final_Xev.npy", mmap_mode="r"), cols, rec["context"])
        p = fit_predict(method, design(R, C, method), y, design(Rev, Cev, method))
    p = nrank(p)  # AUC only needs the order; ranks keep every value in (0, 1]
    assert len(np.unique(rowid)) == n == len(E["r_rowid"]) and np.isfinite(p).all()
    out = rec["out"]
    with open(out, "w", encoding="utf-8", newline="") as fo:
        fo.write("rowid,predicted_probability\n")
        for r, v in zip(rowid, p):
            fo.write(f"{r},{v:.6g}\n")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    man = dict(recipe=rec, method=method, inputs={f: sha256(f) for f in inputs}, output=sha256(out), commit=commit,
               written=datetime.datetime.now().isoformat(timespec="seconds"))
    with open(out + ".manifest.json", "w", encoding="utf-8") as fo:
        json.dump(man, fo, indent=1)
    print(f"wrote {out} ({n:,} rows, method {method}) and its manifest")


if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    rec = json.load(open(path, encoding="utf-8"))
    run_val(rec) if mode == "val" else run_final(rec)
