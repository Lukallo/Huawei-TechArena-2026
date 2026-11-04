#!/usr/bin/env python3
"""R115cal judge: event-mean m of a candidate column (FORM=z: std probit(rank) as the house offset; FORM=logp: event-normalised
log p with the outside option, f/T) -> partial corr with event has-click, both residualised (OLS, cross-fitted on 4 event folds)
on [P4 val side event mean, fm_f24 event mean, R102 event value]. Prints the 4 fold partial corrs + mean.
  python pcorr.py <raw_va.npy> [FORM=z|logp] [T=1.0]"""
import sys, numpy as np
from scipy.stats import norm, rankdata
raw = np.load(sys.argv[1]).astype(np.float64).ravel(); FORM = sys.argv[2] if len(sys.argv) > 2 else "z"; T = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].reshape(-1, 10).max(1).astype(float)
if FORM == "z":
    q = norm.ppf(rankdata(raw) / (len(raw) + 1)); x = (q - q.mean()) / q.std()
else:                                   # log p_j with the outside option at temperature T, per event
    F = raw.reshape(-1, 10) / T; mx = np.maximum(F.max(1, keepdims=True), 0); lse = mx + np.log(np.exp(-mx) + np.exp(F - mx).sum(1, keepdims=True))
    x = (F - lse).ravel()
m = x.reshape(-1, 10).mean(1)
ev = lambda p: np.load(p).astype(np.float64).ravel().reshape(-1, 10).mean(1)
C = np.c_[np.ones(len(m)), ev("box/work/box3/probe_p4/out/P4_va.npy"), ev("box/work/box3/c13in/fm_f24_va.npy"), ev("box/work/r102/r102_va.npy")]
fold = np.random.default_rng(0).integers(0, 4, len(m)); out = []
for f in range(4):
    tr, te = fold != f, fold == f
    rm = m[te] - C[te] @ np.linalg.lstsq(C[tr], m[tr], rcond=None)[0]; ry = y[te] - C[te] @ np.linalg.lstsq(C[tr], y[tr], rcond=None)[0]
    out.append(np.corrcoef(rm, ry)[0, 1])
print(f"{sys.argv[1].split('/')[-1]} FORM {FORM} T {T}: partial corr folds {np.round(out, 4)} mean {np.mean(out):+.4f}")
