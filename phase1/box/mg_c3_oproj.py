#!/usr/bin/env python3
"""magpie CYCLE3 (loop-magpie@15191c3, docs/LOOP_magpie/CYCLE3_FABLE.md S2/S4), box1 implementation.
ORDER-ONLY identity: keep the base blend's 10 values per event and re-rank them by another within-event order
(oproj); no-click events are untouched in AUC terms only through the values' between-event placement, which is frozen.
  (1) within-swap table: per member f, global AUC of oproj(order of f) and within-all AUC of f, minus the base.
  (2) S2 order blend: order = sum_f w_f c_f (c_f = member's within-event centred probit rank), w by a conditional logit
      (L2 1e-3) on the CLICKED events of each house train half (gate.py halves: rng 0, 2 reps x 2), applied to the test
      half -> per-fold honest global deltas; oproj_blend_va.npy = rep-0 test halves stitched (each row once, honest).
  python box/mg_c3_oproj.py --base box/work/combo9/combo9_va.npy --members name=va[:rows] ... --out box/work/c3/
Rows default: the pool va_rowidx order when len == 479,090; else --rows (e.g. box/work/k24/v_Rva.npy, 479,280).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="box/work/combo9/combo9_va.npy"); ap.add_argument("--members", nargs="+", required=True)
ap.add_argument("--rows", default="box/work/k24/v_Rva.npy"); ap.add_argument("--out", default="box/work/c3/")
ap.add_argument("--l2", type=float, default=1e-3)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
ev = np.load("data/train.npz")["r_ev"][vri]; n = len(y)
assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "pool val rows are not in events of 10"
p0 = np.load(a.base).ravel(); assert len(p0) == n
Y = y.reshape(-1, 10); clicked = Y.max(1) == 1


def to_pool(path, rows):
    v = np.load(path).ravel()
    if len(v) == n and rows is None:
        return v
    r = np.load(rows or a.rows); assert len(r) == len(v), path
    pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values; assert not np.isnan(pos).any(), path
    return v[pos.astype(int)]


def oproj(z, pb=p0):
    Pb = pb.reshape(-1, 10); Zr = np.asarray(z).reshape(-1, 10)
    srt = -np.sort(-Pb, axis=1); rk = np.argsort(np.argsort(-Zr, axis=1, kind="stable"), axis=1)
    return np.take_along_axis(srt, rk, axis=1).ravel()


assert np.allclose(oproj(p0), p0)


def within(z):                                   # within-all AUC on clicked events (mean over events)
    Zr = np.asarray(z).reshape(-1, 10)[clicked]; Yc = Y[clicked]; s1 = (Zr * Yc).sum(1)[:, None]
    return float((((Zr < s1).sum(1) + 0.5 * ((Zr == s1).sum(1) - 1)) / 9).mean())


def cprobit(v):                                  # within-event centred probit of the global rank
    q = ndtri(rankdata(v) / (len(v) + 1)).reshape(-1, 10); return (q - q.mean(1, keepdims=True))


M = {}
for spec in a.members:
    name, rest = spec.split("=", 1); path, rows = (rest.split(":") + [None])[:2]
    M[name] = to_pool(path, rows)
names = list(M); C = np.stack([cprobit(M[k]) for k in names], 2)          # [events, 10, F]
g0 = roc_auc_score(y, p0); w0 = within(p0)
lines = [f"base {a.base}: global {g0:.5f}, within {w0:.5f}", "", "| member | alone | within | oproj global d | within d |", "|---|---|---|---|---|"]
for j, k in enumerate(names):
    op = oproj(M[k]); lines.append(f"| {k} | {roc_auc_score(y, M[k]):.5f} | {within(M[k]):.5f} | {roc_auc_score(y, op) - g0:+.5f} | {within(M[k]) - w0:+.5f} |")
print("\n".join(lines), flush=True)
Cb = cprobit(p0)                                   # the base's own order as a member too
C = np.concatenate([Cb[:, :, None], C], 2); names = ["BASE"] + names


def fit_cl(idx):
    Xc = C[idx]; Yc = Y[idx]; pos = Yc.argmax(1)
    def f(w):
        u = Xc @ w; u = u - u.max(1, keepdims=True); lse = np.log(np.exp(u).sum(1))
        ll = u[np.arange(len(u)), pos] - lse; p = np.exp(u - lse[:, None])
        g = (Xc[np.arange(len(u)), pos] - (p[:, :, None] * Xc).sum(1)).sum(0)
        return -ll.sum() + a.l2 * len(u) * (w @ w), -g + 2 * a.l2 * len(u) * w
    w = np.zeros(C.shape[2]); w[0] = 1.0
    return minimize(f, w, jac=True, method="L-BFGS-B").x


rng = np.random.default_rng(0); res = []; out = np.zeros(n); nev = len(Y)
for rep in range(2):
    half = rng.random(nev) < 0.5
    for tr in (half, ~half):
        te = ~tr; w = fit_cl(np.flatnonzero(tr & clicked))
        order = (C @ w).ravel(); op = oproj(order); rows = np.repeat(te, 10)
        d = roc_auc_score(y[rows], op[rows]) - roc_auc_score(y[rows], p0[rows])
        res.append(d)
        if rep == 0:
            out[rows] = op[rows]
        print(f"fold rep{rep}: global d {d:+.5f}; weights " + ", ".join(f"{k} {v:+.2f}" for k, v in zip(names, w)), flush=True)
res = np.array(res)
summary = f"S2 order blend (honest, house halves): {res.mean():+.5f} ({int((res > 0).sum())}/4) folds {np.round(res, 5)}; within(rep0 stitched) {within(out):.5f} vs base {w0:.5f}"
print(summary, flush=True)
np.save(os.path.join(a.out, "oproj_blend_va.npy"), out)
open(os.path.join(a.out, "c3_oproj.md"), "w").write("\n".join(lines + ["", summary]) + "\n")
print(f"wrote {a.out}oproj_blend_va.npy and c3_oproj.md")
