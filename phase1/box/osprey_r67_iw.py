#!/usr/bin/env python3
"""osprey R67 step 2 (shares the R61 loader): importance-weighted blend refit for the val -> eval composition shift.
(R61 header follows)
osprey R61(a): does combo13 lose between-event ordering by blending in RANK space?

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
D = os.environ.get("ZD", "../box6_dl/c13s"); M = "../box6_dl/c13/m"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); W = json.load(open("adx/pool_rg/pool_r6_rg.json"))["weights"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev_of = np.load("data/train.npz")["r_ev"][vri]
REN = {"l15_l14hg6xm_va.npy": "box2_l15_l14hg6xm_va.npy", "l15_l14hg6_Rva.npy": "box2_l15_l14hg6_Rva.npy"}
md5 = pd.read_csv(f"{D}/z/md5.tsv", sep="\t", header=None, names=["name", "kind", "path", "md5"])
K = json.load(open(f"{D}/z/kept.json")); meta = list(json.load(open(f"{D}/z/meta.json")).values())[0]["weights"]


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
rep = post(wblend(RK, w13), np.arange(n)); ref = np.load([f"{D}/z/{x}" for x in os.listdir(f"{D}/z") if x.endswith("_va.npy")][0])
say(f"sanity: shipped weights in rank space vs combo13_va.npy: max |d| {np.abs(rep - ref).max():.1e}, AUC {roc_auc_score(y, rep):.5f} vs {roc_auc_score(y, ref):.5f}")



# ---- R67: row weights w = p_eval(cell) / p_val(cell), cells = user pre-cut impressions {0, 1-30, 31+} x item clicks < cut {0-5, 6-20, 21-50, 51+}
C4, C7 = 1737676800, 1737936000
T = np.load("data/train.npz"); Ev = np.load("data/eval.npz")
def cells(S, rows, cut):
    u = S["r_user"][rows].astype(np.int64); it = S["r_item"][rows].astype(np.int64); pre = T["e_ts"][T["r_ev"]] < cut
    ui = np.bincount(T["r_user"][pre].astype(np.int64), minlength=54456)[u]
    hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(Ev["e_user"], np.diff(Ev["h_off"]))].astype(np.int64)
    hi = np.r_[T["h_item"], Ev["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], Ev["h_ts"]]; ck = pre & (T["r_click"] == 1)
    key = np.unique(np.r_[hu[ht < cut] * 50000 + hi[ht < cut], T["r_user"][ck].astype(np.int64) * 50000 + T["r_item"][ck]])
    ic = np.bincount(key % 50000, minlength=50000)[it]
    return np.digitize(ui, [1, 31]) * 4 + np.digitize(ic, [6, 21, 51])
cv, ce = cells(T, vri, C4), cells(Ev, np.arange(len(Ev["r_ev"])), C7)
pv = np.bincount(cv, minlength=12) / len(cv); pe = np.bincount(ce, minlength=12) / len(ce)
W = (pe / np.maximum(pv, 1e-12))[cv]; W /= W.mean()
say(f"importance weights: cells p_val {np.round(pv, 3)} p_eval {np.round(pe, 3)}; w range {W.min():.2f}-{W.max():.2f}, ESS {W.sum() ** 2 / (W ** 2).sum() / n:.3f} n")


def wauc(s, w, yy):
    o = np.argsort(s, kind="mergesort"); ss = s[o]; ww = w[o]; y_ = yy[o]
    grp = np.r_[0, np.cumsum(ss[1:] != ss[:-1])]; wn = ww * (1 - y_); wp = ww * y_
    gn = np.bincount(grp, wn); gp = np.bincount(grp, wp); below = np.cumsum(gn) - gn
    return float((gp * (below + 0.5 * gn)).sum() / (wp.sum() * wn.sum()))


def caruana(X, yy, w, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: wauc((cur * t + X[:, j]) / (t + 1), w, yy))
        cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt


rng = np.random.default_rng(0); HALVES = []
for r_ in range(2):
    half = np.repeat(rng.random(n // 10) < 0.5, 10); HALVES += [half, ~half]


def job(args):
    arm, h = args; tr = HALVES[h]; te = ~tr
    w = caruana(RK[tr], y[tr], W[tr] if arm == "weighted" else np.ones(tr.sum()))
    idx = np.flatnonzero(te); p = post(wblend(RK, w)[te], idx)
    return arm, h, wauc(p, W[te], y[te]), wauc(p, np.ones(te.sum()), y[te]), {names[j]: int(w[j]) for j in np.flatnonzero(w)}


with mp.get_context("fork").Pool(8) as P:
    out = P.map(job, [(a, h) for a in ("unweighted", "weighted") for h in range(4)])
res = {(a, h): r for a, h, *r in out}
for a in ("unweighted", "weighted"):
    ew = np.array([res[(a, h)][0] for h in range(4)]); uw = np.array([res[(a, h)][1] for h in range(4)])
    print(f"  {a:10s} test-half AUC eval-weighted {np.round(ew, 5)} mean {ew.mean():.5f} | unweighted {uw.mean():.5f}")
d = np.array([res[("weighted", h)][0] - res[("unweighted", h)][0] for h in range(4)])
d0 = np.array([res[("weighted", h)][1] - res[("unweighted", h)][1] for h in range(4)])
print(f"R67 weighted - unweighted fit: eval-weighted AUC {d.mean():+.5f} ({int((d > 0).sum())}/4) {np.round(d, 5)} | plain AUC {d0.mean():+.5f} ({int((d0 > 0).sum())}/4)")
for h in (0, 1):
    print(f"  half{h} weights unweighted: {res[('unweighted', h)][2]}\n  half{h} weights weighted:   {res[('weighted', h)][2]}")
print("R67_STEP2_DONE")
