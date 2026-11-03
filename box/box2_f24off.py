#!/usr/bin/env python3
"""box2: honest nested test of Nihal's F24 as a PROBIT-OFFSET term (agent-exchange/2026-11-03_nihal-to-box2-adarsh_f24-column.md).

score = probit(rank(Caruana-48 blend of pool + kept)) + R + 0.105 J + g * f24      (the combos' a2 form + one offset)
House halves (gate.py: default_rng(0), 2 reps x 2 event halves); per split the Caruana weights are refit on the TRAIN half; g is either
fixed (0.07, Nihal's value) or picked on the train half from a grid; scored on the test half. Reported against the same split's
offset-free score of the SAME kept set, and against combo13s (refit, offset-free) as the shipped reference.
usage: python box/box2_f24off.py kept.json [kept.json ...]
"""
import importlib.util, json, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

kepts = sys.argv[1:]
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "../fm2/a2parts"; R = np.load(f"{A2}/a1terms_va.npy"); J = np.load(f"{A2}/j14cen_va.npy")
F = np.load("/home/dcvetkovic/work/perftest/combo_in/fm_f24_va.npy").astype(np.float64).ravel()
y = G.y.astype(int); N = len(y); E = N // 10


def wblend(X, w):
    acc = np.zeros(len(X), np.float64)
    for j in range(X.shape[1]):
        if w[j]:
            acc = acc + float(w[j]) * X[:, j]
    return acc / float(np.sum(w))


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: AUC(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt


rng = np.random.default_rng(0); splits = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
GRID = (0.0, 0.03, 0.05, 0.07, 0.09, 0.11, 0.14)
ref = None
for kp in kepts:
    G.kept = json.load(open(kp)); Sv = G.pool("va"); names = list(Sv)
    assert (G.vri == np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]).all()
    X = np.column_stack([Sv[n][0] for n in names]).astype(np.float64)
    a0, a7, ag, gs = [], [], [], []
    for tr in splits:
        te = ~tr
        b = norm.ppf(rankdata(wblend(X, caruana(X[tr], y[tr]))) / (N + 1)) + R + 0.105 * J
        g = max(GRID, key=lambda g: AUC(y[tr], b[tr] + g * F[tr])); gs.append(g)
        a0.append(AUC(y[te], b[te])); a7.append(AUC(y[te], b[te] + 0.07 * F[te])); ag.append(AUC(y[te], b[te] + g * F[te]))
    a0, a7, ag = map(np.array, (a0, a7, ag))
    if ref is None:
        ref = a0
    tag = kp.split("/")[-1]
    f = lambda d: f"{d.mean():+.5f} folds {np.round(d * 1e5).astype(int).tolist()}e-5 ({int((d > 0).sum())}/4)"
    print(f"{tag}: offset-free vs combo13s {f(a0 - ref)} | +0.07 f24 vs own {f(a7 - a0)}, vs combo13s {f(a7 - ref)}"
          f" | +g f24 (g {gs}) vs combo13s {f(ag - ref)}", flush=True)
