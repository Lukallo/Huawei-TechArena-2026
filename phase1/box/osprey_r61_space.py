#!/usr/bin/env python3
"""osprey R61(a): does combo13 lose between-event ordering by blending in RANK space?

The leaderboard AUC is ~100% between-event pairs. combo13 = probit(rank(Caruana-48 blend of rank-normalised members)) + R + 0.105 J
(box2_combo_va.py). Rank-normalising each member is a monotone map, so it keeps each member's own ordering; what it changes is the
GEOMETRY of the average: a weighted mean of uniforms vs a weighted mean of log-odds. In log-odds space a member that is confident
about the has-click level of an event (a large logit gap between events) carries that into the blend; in rank space every member's
gaps are flattened to the same uniform spacing.

Arms (same members, same house halves as box/gate.py: default_rng(0), 2 reps x 2 event halves; Caruana-48 refit on the train half in
EACH space, scored on the other half after the same post-processing probit(rank(.)) + R + 0.105 J, and without R / J):
  rank   uniform rank / n (the shipped space)
  probit probit(rank / (n+1)): Gaussian geometry, no calibration
  isot   logit(isotonic calibration of each member's raw score, fitted on the train half only, applied to the test half)
Sanity: the shipped bag-16 weights (meta.json) in rank space reproduce box2's combo13_va.npy.
  python box/osprey_r61_space.py   (members in ../box6_dl/c13/m, md5-checked against the repro zip's md5.tsv)
"""
import hashlib
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm, rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
D = "../box6_dl/c13"; M = f"{D}/m"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); W = json.load(open("adx/pool_rg/pool_r6_rg.json"))["weights"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev_of = np.load("data/train.npz")["r_ev"][vri]
REN = {"l15_l14hg6xm_va.npy": "box2_l15_l14hg6xm_va.npy", "l15_l14hg6_Rva.npy": "box2_l15_l14hg6_Rva.npy"}
md5 = pd.read_csv(f"{D}/z/md5.tsv", sep="\t", header=None, names=["name", "kind", "path", "md5"])
K = json.load(open(f"{D}/z/kept.json")); meta = json.load(open(f"{D}/z/meta.json"))["combo13"]["weights"]


def local(p):
    b = os.path.basename(p); return f"{M}/{REN.get(b, b)}"


def raw_va(f):
    v = np.load(local(f["val"])).ravel(); r = np.load(local(f["val_rows"]))
    pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    assert not np.isnan(pos).any(), f["name"]; return v[pos.astype(int)]


bad = []
for f in K:
    for kind in ("val", "val_rows"):
        m = md5[(md5.name == f["name"]) & (md5.kind == kind)]
        if len(m) and hashlib.md5(open(local(f[kind]), "rb").read()).hexdigest() != m.md5.iloc[0]:
            bad.append((f["name"], kind))
say(f"md5 vs repro md5.tsv: {len(K)} kept members, mismatches {bad or 'none'}")
names = list(W) + [f["name"] for f in K]
RAW = np.column_stack([Z[f"va_{k}"].astype(np.float64) for k in W] + [raw_va(f) for f in K])
n = len(y); RK = np.column_stack([rankdata(c) / n for c in RAW.T])
R = np.load(f"{D}/z/a2parts/a1terms_va.npy"); J = np.load(f"{D}/z/a2parts/j14cen_va.npy")


def wblend(X, w):
    acc = np.zeros(len(X))
    for j in range(X.shape[1]):
        if w[j]:
            acc = acc + float(w[j]) * X[:, j]
    return acc / float(np.sum(w))


post = lambda b, idx: norm.ppf(rankdata(b) / (len(b) + 1)) + R[idx] + 0.105 * J[idx]
w13 = np.array([meta.get(k, 0.0) for k in names])
rep = post(wblend(RK, w13), np.arange(n)); ref = np.load(f"{D}/z/combo13_va.npy")
say(f"sanity: shipped weights in rank space vs combo13_va.npy: max |d| {np.abs(rep - ref).max():.1e}, AUC {roc_auc_score(y, rep):.5f} vs {roc_auc_score(y, ref):.5f}")


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt


def space(arm, tr):
    if arm == "rank":
        return RK
    if arm == "probit":
        return norm.ppf(RK * n / (n + 1))
    X = np.empty_like(RAW)
    for j in range(RAW.shape[1]):                                       # isotonic on the train half only
        ir = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(RAW[tr, j], y[tr])
        X[:, j] = logit(ir.predict(RAW[:, j]))
    return X


rng = np.random.default_rng(0); HALVES = []
for r_ in range(2):
    half = np.repeat(rng.random(n // 10) < 0.5, 10); HALVES += [half, ~half]
assert (ev_of.reshape(-1, 10) == ev_of.reshape(-1, 10)[:, :1]).all()


def job(args):
    arm, h = args; tr = HALVES[h]; te = ~tr; X = space(arm, tr); w = caruana(X[tr], y[tr]); b = wblend(X, w)
    idx = np.flatnonzero(te)
    return arm, h, roc_auc_score(y[te], post(b[te], idx)), roc_auc_score(y[te], b[te]), {names[j]: int(w[j]) for j in np.flatnonzero(w)}


ARMS = ["rank", "probit", "isot"]
with mp.get_context("fork").Pool(12) as P:
    out = P.map(job, [(a, h) for a in ARMS for h in range(4)])
res = {(a, h): (s, s0, w) for a, h, s, s0, w in out}
for a in ARMS:
    s = np.array([res[(a, h)][0] for h in range(4)]); s0 = np.array([res[(a, h)][1] for h in range(4)])
    print(f"  {a:6s} test-half AUC (post R/J) {np.round(s, 5)} mean {s.mean():.5f} | blend only {s0.mean():.5f}")
for a in ARMS[1:]:
    d = np.array([res[(a, h)][0] - res[("rank", h)][0] for h in range(4)]); d0 = np.array([res[(a, h)][1] - res[("rank", h)][1] for h in range(4)])
    print(f"R61a {a} - rank: post {d.mean():+.5f} ({int((d > 0).sum())}/4) {np.round(d, 5)} | blend only {d0.mean():+.5f} ({int((d0 > 0).sum())}/4)")
    print(f"     {a} weights half0: {res[(a, 0)][2]}")
print(f"     rank weights half0: {res[('rank', 0)][2]}")
print("R61A_DONE")
