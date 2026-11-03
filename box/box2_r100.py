#!/usr/bin/env python3
"""box2 R100: gated g for the F24 probit offset (Marsellus 3 Nov 21:36). Not for combo14a/14b; a combo15 candidate only.

score = a2 form of the Caruana-48 refit blend (pool + kept) + g_b * f24, b = the row's USER pre-cut click bucket {0, 1-5, 6-20, >20}
(clicks with ts < C4 on the user's pre-cut labelled rows). Per house split (gate.py halves), on the TRAIN half: the blend is refit, then
g_b by coordinate ascent over a grid (3 sweeps, the other buckets fixed, start 0.07), shrunk g_b = 0.07 + n_b/(n_b+2000) * (g_b_hat - 0.07)
(n_b = train events in the bucket). Scored on the test half vs the scalar 0.07 on the same base. Bar +0.00002 over scalar, 4/4.
usage: python box/box2_r100.py kept.json
"""
import importlib.util, json, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

kp = sys.argv[1]
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "../fm2/a2parts"; R = np.load(f"{A2}/a1terms_va.npy"); J = np.load(f"{A2}/j14cen_va.npy")
F = np.load("/home/dcvetkovic/work/perftest/combo_in/fm_f24_va.npy").astype(np.float64).ravel()
y = G.y.astype(int); N = len(y); E = N // 10; vri = G.vri.astype(np.int64)
T = np.load("data/train.npz"); C4 = 1737331200 + 4 * 86400
r_ev, r_user, r_click, e_ts = T["r_ev"], T["r_user"].astype(np.int64), T["r_click"], T["e_ts"]
pre = e_ts[r_ev] < C4
uclk = np.bincount(r_user[pre & (r_click == 1)], minlength=int(r_user.max()) + 1)[r_user[vri]]
B = np.digitize(uclk, [1, 6, 21])                                  # 0: 0, 1: 1-5, 2: 6-20, 3: >20
print("bucket rows share:", np.round(np.bincount(B, minlength=4) / N, 3).tolist(), flush=True)
G.kept = json.load(open(kp)); Sv = G.pool("va"); X = np.column_stack([Sv[n][0] for n in Sv]).astype(np.float64)


def wblend(Xm, w):
    acc = np.zeros(len(Xm), np.float64)
    for j in range(Xm.shape[1]):
        if w[j]:
            acc = acc + float(w[j]) * Xm[:, j]
    return acc / float(np.sum(w))


def caruana(Xm, yy, steps=48):
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(Xm))
    for t in range(steps):
        j = max(range(Xm.shape[1]), key=lambda j: AUC(yy, (cur * t + Xm[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + Xm[:, j]) / (t + 1)
    return cnt


rng = np.random.default_rng(0); splits = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
GRID = (0.0, 0.02, 0.04, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.20)
d, gl = [], []
for tr in splits:
    te = ~tr
    b = norm.ppf(rankdata(wblend(X, caruana(X[tr], y[tr]))) / (N + 1)) + R + 0.105 * J
    g = np.full(4, 0.07)
    for sweep in range(3):
        for k in range(4):
            def s(v):
                gg = g.copy(); gg[k] = v; return AUC(y[tr], b[tr] + gg[B[tr]] * F[tr])
            g[k] = max(GRID, key=s)
    n = np.bincount(B[tr], minlength=4) / 10
    gs = 0.07 + n / (n + 2000) * (g - 0.07); gl.append(np.round(gs, 3).tolist())
    d.append(AUC(y[te], b[te] + gs[B[te]] * F[te]) - AUC(y[te], b[te] + 0.07 * F[te]))
d = np.array(d)
print(f"R100 gated g (per split {gl}) vs scalar 0.07: {d.mean():+.5f} folds {np.round(d * 1e5).astype(int).tolist()}e-5 "
      f"({int((d > 0).sum())}/4){'  PASS (bar +0.00002 4/4)' if d.mean() >= 2e-5 and (d > 0).all() else ''}", flush=True)
