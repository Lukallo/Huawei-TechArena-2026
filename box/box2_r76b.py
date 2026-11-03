#!/usr/bin/env python3
"""box2 R76b: LINEAR context-gated blend (member weights = linear functions of context). Same features/splits as box2_r76.py.
L2 logistic on [BASE, members' probit ranks, R, J] + members x z(context) for context in {log u_imp, h_len, msd, log i_clk};
C picked on an inner 20 % event split of the train half; scored on the test half vs BASE (combo13s refit)."""
import runpy, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
src = open("box/box2_r76.py").read().split("rng = np.random.default_rng(0); splits = []")[0]
g = {"__name__": "r76b"}; sys.argv = ["x"]; exec(compile(src, "box2_r76.py", "exec"), g)
y, N, E, X, Pr, R, J, CTX, wblend, caruana = (g[k] for k in ("y", "N", "E", "X", "Pr", "R", "J", "CTX", "wblend", "caruana"))
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
C4 = np.column_stack([z(CTX[:, 1]), z(CTX[:, 0]), z(CTX[:, 9]), z(CTX[:, 4])])        # u_imp, h_len, msd, i_clk
rng = np.random.default_rng(0); splits = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
for arm in ("gated", "gated_noBASE"):
    d = []
    for tr in splits:
        te = ~tr
        w = caruana(X[tr], y[tr]); base = norm.ppf(rankdata(wblend(X, w)) / (N + 1)) + R + 0.105 * J
        cols = [Pr, R[:, None], J[:, None], C4] + [Pr * C4[:, k:k + 1] for k in range(4)]
        if arm == "gated": cols = [base[:, None]] + cols
        F = np.column_stack(cols); mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9; F = (F - mu) / sd
        evs = np.flatnonzero(tr)[::10]; inn = np.zeros(N, bool); pk = np.random.default_rng(7).random(len(evs)) < 0.2
        inn[(evs[pk][:, None] + np.arange(10)).ravel()] = True; fi = tr & ~inn
        Cb = max((0.0003, 0.001, 0.003, 0.01, 0.1), key=lambda C: AUC(y[inn], LogisticRegression(C=C, max_iter=300).fit(F[fi], y[fi]).decision_function(F[inn])))
        p = LogisticRegression(C=Cb, max_iter=400).fit(F[tr], y[tr]).decision_function(F)
        d.append(AUC(y[te], p[te]) - AUC(y[te], base[te])); print(f"  {arm} split C={Cb}: {d[-1]:+.5f}", flush=True)
    d = np.array(d); print(f"R76b {arm}: {d.mean():+.5f} folds {np.round(d, 5).tolist()} ({int((d > 0).sum())}/4)", flush=True)
