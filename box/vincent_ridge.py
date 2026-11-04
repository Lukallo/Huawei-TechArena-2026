#!/usr/bin/env python3
"""vincent: L2-penalised PAIRWISE (RankNet / AUC-surrogate) ENSEMBLE of many within-slate interaction offsets on the P5 base.
Per house split: on the train half sample pos-neg pairs (all positives x NNEG random negatives, global pairs = the metric),
minimise mean log(1 + exp(-(b_i - b_j + (x_i - x_j) w))) + lam ||w||^2 with the base fixed (weights in base-probit units);
then a shrink s in {0..1.5} picked on the train half (AUC); scored on the test half vs base.
lam selected on splits {0,1}, confirmed on {2,3} + confirm bootstrap. SET=all|nopop|pop|user (column families).
  BASE=... SET=all python box/vincent_ridge.py"""
import os, sys, itertools; sys.path.insert(0, "box")
import numpy as np
from scipy.optimize import minimize
from vincent_gate import base_of, within, boot, fmt, SPL, y, AUC, N

F = dict(np.load("vin/feat_va.npz")); b = base_of(os.environ.get("BASE", "vin/dl/box2_PROBE_P5_va.npy"))
TS = ["t_svd24", "t_svd8", "t_ppmi16"]; US = ["uev", "uclk", "ukeys", "hlen", "unc", "udays", "urec"]
IS = ["pop", "shows", "ctr", "iage", "irec", "rep"]
pairs = [(t, z) for t in TS for z in US + IS] + [(i, u) for i in IS for u in US] + list(itertools.combinations(IS, 2))
SET = os.environ.get("SET", "all"); popish = lambda p: p[0].startswith("t_") and p[1] in ("pop", "shows", "ctr")
if SET == "nopop": pairs = [p for p in pairs if not popish(p)]
if SET == "pop": pairs = [p for p in pairs if popish(p)]
if SET == "user": pairs = [p for p in pairs if p[1] in US]
cols = []; names = []
for a, c in pairs:
    x = (F[a].astype(float) - F[a].mean()) * (F[c].astype(float) - F[c].mean()); cols.append(within(x)); names.append(f"{a}x{c}")
for f in os.environ.get("EXTRA", "").split(","):
    if f: cols.append(within(np.load(f).astype(float).ravel())); names.append(os.path.basename(f))
X = np.column_stack(cols).astype(np.float32); K = X.shape[1]; print(f"SET {SET}: {K} columns", flush=True)
S = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]); NNEG = int(os.environ.get("NNEG", 50))

def fit(tr, lam, seed):
    r = np.random.default_rng(seed); pi = np.where(tr & (y == 1))[0]; ni = np.where(tr & (y == 0))[0]
    P = np.repeat(pi, NNEG); Q = r.choice(ni, len(P))
    db = (b[P] - b[Q]).astype(np.float64); D = (X[P] - X[Q])
    def f(t):                                   # t = [a, w]: free base scale a (logistic calibration), offset = w / a
        a, w = t[0], t[1:]; z = a * db + D @ w; l = np.logaddexp(0, -z); s = -1 / (1 + np.exp(z))
        return l.mean() + lam * w @ w, np.concatenate([[s @ db / len(z)], (D.T @ s) / len(z) + 2 * lam * w])
    t = minimize(f, np.r_[1.0, np.zeros(K)], jac=True, method="L-BFGS-B", options={"maxiter": 150}).x
    return t[1:] / t[0]

res = {}
for lam in [float(c) for c in os.environ.get("LAMS", "1e-2,3e-3,1e-3,3e-4,1e-4").split(",")]:
    ds, ss, out1, W = [], [], np.zeros(N), []
    for k, tr in enumerate(SPL):
        te = ~tr; w = fit(tr, lam, k); o = X @ w
        aa = [AUC(y[tr], b[tr] + s * o[tr]) for s in S]; s = float(S[int(np.argmax(aa))])
        ds.append(AUC(y[te], b[te] + s * o[te]) - AUC(y[te], b[te])); ss.append(s); W.append(w * s)
        if k >= 2: out1[te] = (b + s * o)[te]
    ds = np.array(ds); P, q = boot(out1, b, B=500); res[lam] = (ds, W)
    print(fmt(f"pair-ridge lam={lam:g}", ds, ss) + f" confP {P:.3f} p10 {q:+.6f} | |w|1 {np.abs(np.mean(W, 0)).sum():.4f}", flush=True)
best = max(res, key=lambda c: res[c][0][:2].mean()); W = np.mean(res[best][1], 0); o = np.argsort(-np.abs(W))
print(f"selected lam={best:g} (on splits 0,1); top weights:", ", ".join(f"{names[i]} {W[i]:+.4f}" for i in o[:15]), flush=True)
np.save(f"vin/ridge_{SET}_w.npy", W); open(f"vin/ridge_{SET}_names.txt", "w").write("\n".join(names))
