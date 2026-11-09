#!/usr/bin/env python3
"""box2 GRID E base (4 Nov): the P5 base on the house halves, cached for the event-level offset grid.
P5 = combo14a's 19 members (box2_kept_combo13r84.json: combo13s + box6_r84s4), a2 form probit(rank(Caruana blend)) + R + 0.105 J,
+ fixed offsets 0.07 fm_f24 + 0.02 R102 + 0.147 m95 + 0.059 (z95 - m95) + 0.034 W6b (all val columns in pool va_rowidx order).
Per house split k (gate.py rng: default_rng(0), 2 reps x 2 event halves; k = 0..3), the Caruana-48 weights are refit on the train half
(single refit, as the offsets harness). Also the full-val L33 bag-16 weights, to check against box3's shipped P5 val side.
Writes box/work/gridE/base.npz: y, ev (event id per row), tr (4 x N bool), base (4 x N), full_bag (N), off (N, the fixed offset column).
"""
import importlib.util, json, multiprocessing as mp, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

C = "/home/dcvetkovic/work/perftest/combo_in"; OUT = "box/work/gridE"; os.makedirs(OUT, exist_ok=True)
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
G.kept = json.load(open("box/work/box2_kept_combo13r84.json")); Sv = G.pool("va"); names = list(Sv)
X = np.column_stack([Sv[n][0] for n in names]).astype(np.float64); y = G.y.astype(int); N = len(y); E = N // 10
A2 = "../fm2/a2parts"; R = np.load(f"{A2}/a1terms_va.npy"); J = np.load(f"{A2}/j14cen_va.npy")
L = lambda p: np.load(p).astype(np.float64).ravel()
OFF = (0.07 * L(f"{C}/fm_f24_va.npy") + 0.02 * L("box/work/r102/r102_va.npy") + 0.147 * L("box/work/r95m_va.npy")
       + 0.059 * L("box/work/r95d_va.npy") + 0.034 * L(f"{C}/wolf_w6b_va.npy"))


def wblend(Xm, w):
    acc = np.zeros(len(Xm))
    for j in range(Xm.shape[1]):
        if w[j]:
            acc = acc + float(w[j]) * Xm[:, j]
    return acc / float(np.sum(w))


def caruana(Xm, yy, steps=48):
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(Xm))
    for t in range(steps):
        j = max(range(Xm.shape[1]), key=lambda j: AUC(yy, (cur * t + Xm[:, j]) / (t + 1))); cnt[j] += 1; cur = (cur * t + Xm[:, j]) / (t + 1)
    return cnt


rng = np.random.default_rng(0); TR = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); TR += [h, ~h]
evr = np.arange(N)[::10]


def job(t):
    kind, k = t
    if kind == "split":
        return t, caruana(X[TR[k]], y[TR[k]])
    r = np.random.default_rng(1000 + k).random(len(evr)) < 0.5            # L33 bag half k (box2_combo_va.py BAG convention)
    half = np.zeros(N, bool); half[np.repeat(evr[r], 10) + np.tile(np.arange(10), r.sum())] = True
    return t, caruana(X[half], y[half])


with mp.get_context("fork").Pool(20) as pool:
    W = dict(pool.map(job, [("split", k) for k in range(4)] + [("bag", b) for b in range(16)]))
form = lambda w: norm.ppf(rankdata(wblend(X, w)) / (N + 1)) + R + 0.105 * J
base = np.stack([form(W[("split", k)]) + OFF for k in range(4)])
full = form(np.mean([W[("bag", b)] for b in range(16)], 0)) + OFF
p5 = L(f"{C}/box2_PROBE_P5_va.npy")
print(f"full-val bag-16 + offsets vs shipped P5 va: max |d| {np.abs(full - p5).max():.2e}; AUC {AUC(y, full):.5f} vs {AUC(y, p5):.5f}", flush=True)
for k in range(4):
    print(f"split {k}: test-half base AUC {AUC(y[~TR[k]], base[k][~TR[k]]):.5f}", flush=True)
np.savez(f"{OUT}/base.npz", y=y, tr=np.stack(TR), base=base, full_bag=full, off=OFF, ev=np.repeat(np.arange(E), 10))
print("BASE_OK", flush=True)
