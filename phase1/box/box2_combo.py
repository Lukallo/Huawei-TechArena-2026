#!/usr/bin/env python3
"""box2: ONE combined candidate on top of the a2 set (laptop 2 Nov 17:40).

a2 (board 0.832010) = probit(rank(Caruana-48 refit blend of the r7joint refit set)) + R + 0.105 J  (feinmaster A1 terms R, joint MAP J).
combo                = probit(rank(blend of pool + COMBO kept list)) + R + 0.105 J, blend weights by refit (Caruana 48) or L33 bag
                       (mean step counts over NB random event halves of the fitting rows).

  python box/box2_combo.py --kept-combo <json> [--out box2_a2_combo.csv] [--nb 16] [--jobs 32]

Honest nested val: box/gate.py's house halves (default_rng(0), 2 reps x 2 event halves). On each train half, weights are fitted for
the a2 set (box/final/kept_r7joint_refit.json) and for the combo set (refit and bag); both a2-forms are scored on the test half
(probit of within-half ranks). Reported: test-half AUC deltas combo - a2, per half, for refit and bag. Then the full-val weights of
the better recipe are written to the eval CSV (rowid order of box_r7joint_refit.csv). Nothing touches box/kept.json.
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--kept-combo", required=True); ap.add_argument("--kept-a2", default="box/final/kept_r7joint_refit.json")
ap.add_argument("--a2parts", default="../fm2/a2parts"); ap.add_argument("--g", type=float, default=0.105)
ap.add_argument("--nb", type=int, default=16); ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--jobs", type=int, default=32); ap.add_argument("--out", default="box2_a2_combo.csv")
A = ap.parse_args()

sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
y = G.y


def matrix(kept_path, which):
    G.kept = json.load(open(kept_path)); S = G.pool(which); return list(S), np.column_stack([S[n][0] for n in S])


na2, Xa2 = matrix(A.kept_a2, "va"); _, Ea2 = matrix(A.kept_a2, "ev")
nco, Xco = matrix(A.kept_combo, "va"); _, Eco = matrix(A.kept_combo, "ev")
R = {m: np.load(f"{A.a2parts}/a1terms_{m}.npy") for m in ("va", "ev")}
J = {m: np.load(f"{A.a2parts}/j14cen_{m}.npy") for m in ("va", "ev")}
assert np.array_equal(np.load(f"{A.a2parts}/va_rowidx.npy"), G.vri)
print(f"a2 set {len(na2)} cols; combo set {len(nco)} cols: {nco}", flush=True)


def load_offset():
    """OFF='<va.npy>:<ev.npy>:<g>' (box2 3 Nov, Nihal's F24): a fixed probit-scale offset g * col added to the COMBO's a2 form only.
    va.npy in the pool's va_rowidx order; ev.npy in data/eval.npz r_rowid order, reordered here to the pool's ev_rowid (G.erid) order."""
    spec_ = os.environ.get("OFF")
    if not spec_:
        return {"va": 0.0, "ev": 0.0}, ""
    rid = np.load("data/eval.npz")["r_rowid"].astype(str); pos = pd.Series(np.arange(len(rid)), index=rid)
    tot, tag = {"va": 0.0, "ev": 0.0}, ""
    for one in spec_.split(","):   # several offsets: OFF='va1:ev1:g1,va2:ev2:g2', summed in this order
        pv, pe, g = one.split(":"); g = float(g)
        ov = np.load(pv).astype(np.float64).ravel(); oe = np.load(pe).astype(np.float64).ravel()
        oe = oe[pos.loc[G.erid.astype(str)].values]
        assert len(ov) == len(G.vri) and len(oe) == len(G.erid) and np.isfinite(ov).all() and np.isfinite(oe).all()
        tot = {"va": tot["va"] + g * ov, "ev": tot["ev"] + g * oe}; tag += f" + {g:g} * {os.path.basename(pv)}"
    return tot, tag


OFF, OFFTAG = load_offset()
if OFFTAG:
    print(f"OFFSET on the combo side:{OFFTAG}", flush=True)
sel = lambda o, m: o if np.isscalar(o) else o[m]


def caruana(X, yy, steps):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt


def task(t):  # (set, rows mask key, bag seed or -1) -> step counts
    which, key, seed = t
    X = Xa2 if which == "a2" else Xco
    rows = MASKS[key]
    if seed >= 0:
        ev = np.flatnonzero(rows)[::10]; r = np.random.default_rng(1000 + seed).random(len(ev)) < 0.5
        sub = np.zeros(len(y), bool); sub[np.repeat(ev[r], 10) + np.tile(np.arange(10), r.sum())] = True; rows = sub
    return t, caruana(X[rows], y[rows], A.steps)


rng = np.random.default_rng(0); MASKS = {"full": np.ones(len(y), bool)}; halves = []
for rep in range(2):
    half = np.repeat(rng.random(len(y) // 10) < 0.5, 10)
    for h, tr in enumerate((half, ~half)):
        MASKS[f"r{rep}h{h}"] = tr; halves.append(f"r{rep}h{h}")
tasks = [(s, k, b) for k in list(MASKS) for s in ("a2", "co") for b in [-1] + list(range(A.nb))]
with mp.get_context("fork").Pool(A.jobs) as pool:
    W = dict(pool.map(task, tasks))


def wts(s, k, recipe):
    if recipe == "refit":
        return W[(s, k, -1)]
    return np.mean([W[(s, k, b)] for b in range(A.nb)], 0)


def wblend(X, w):
    """Fixed-order elementwise weighted mean (box3 J11b): X @ w goes through BLAS, whose summation order depends on the CPU
    kernel, so the CSV md5 changed across hosts. Elementwise adds in column order are identical on every machine."""
    acc = np.zeros(len(X), np.float64)
    for j in range(X.shape[1]):
        if w[j]:
            acc = acc + float(w[j]) * X[:, j].astype(np.float64)
    return acc / float(np.sum(w))


def a2form(X, w, Rm, Jm):
    b = wblend(X, w); return norm.ppf(rankdata(b) / (len(b) + 1)) + Rm + A.g * Jm


res = {}
for recipe in ("refit", "bag"):
    d = []
    for k in halves:
        te = ~MASKS[k]
        base = a2form(Xa2[te], wts("a2", k, "refit"), R["va"][te], J["va"][te])   # the shipped a2 recipe = single refit
        cand = a2form(Xco[te], wts("co", k, recipe), R["va"][te], J["va"][te]) + sel(OFF["va"], te)
        d.append(roc_auc_score(y[te], cand) - roc_auc_score(y[te], base))
    d = np.array(d); res[recipe] = d
    print(f"HONEST combo[{recipe}] - a2[refit] on test halves: {d.mean():+.5f} folds {np.round(d, 5).tolist()} ({int((d > 0).sum())}/4)",
          flush=True)
for recipe in ("refit", "bag"):
    w = wts("co", "full", recipe)
    print(f"full-val {recipe} weights: { {n: round(float(x), 2) for n, x in zip(nco, w) if x} }; in-sample a2-form "
          f"{roc_auc_score(y, a2form(Xco, w, R['va'], J['va']) + OFF['va']):.5f} (a2 {roc_auc_score(y, a2form(Xa2, wts('a2', 'full', 'refit'), R['va'], J['va'])):.5f})")
pick = os.environ.get("PICK") or max(res, key=lambda r: res[r].mean())   # PICK=refit: deterministic, reproducible by box2_combo_va.py
w = wts("co", "full", pick); ev = a2form(Eco, w, R["ev"], J["ev"]) + OFF["ev"]
p = rankdata(ev) / (len(ev) + 1)
sub = pd.read_csv("box_r7joint_refit.csv")
out = pd.DataFrame({"rowid": G.erid.astype(str), "predicted_probability": p}).set_index("rowid").loc[sub.rowid].reset_index()
assert out.rowid.equals(sub.rowid) and np.isfinite(out.predicted_probability).all()
out.to_csv(A.out, index=False, float_format="%.7f")
a2csv = "box2_r7joint_a2.csv"
rc = np.corrcoef(rankdata(out.predicted_probability), rankdata(pd.read_csv(a2csv).predicted_probability))[0, 1] if os.path.exists(a2csv) else float("nan")
print(f"PICK {pick}: honest {res[pick].mean():+.5f} ({int((res[pick] > 0).sum())}/4); wrote {A.out}; rank corr vs {a2csv} {rc:.5f}")
