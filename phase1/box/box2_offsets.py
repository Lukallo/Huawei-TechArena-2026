#!/usr/bin/env python3
"""box2: honest offset arms + the 21:41 safety gate (Marsellus 3 Nov). Arms over one base kept set:
  REF   = base + 0.07 * fm_f24                         (combo14a/14b form)
  SWAP  = base + g * NEW            (NEW replaces f24; g train-picked, clipped to [0, 2 x 0.07])
  BOTH  = base + 0.07 * fm_f24 + g * NEW               (g train-picked, clipped)
  SHARE = base + g * (fm_f24 + NEW)                    (one shared g, rule 3)
Honest: house halves (gate.py rng), Caruana-48 refit per train half, g picked on the train half; scored on the test half vs REF.
Safety gate (rule 1): 1000 event bootstrap resamples of val with the full-val refit blend and the median fold g (rule 4):
keep only if P(delta > 0) >= 0.85 and the 10th percentile > 0. Rule 2 cap: g * NEW clipped to +-3 sd of the base probit.
usage: python box/box2_offsets.py kept.json NEW_va.npy
"""
import importlib.util, json, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

kp, newp = sys.argv[1], sys.argv[2]
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "../fm2/a2parts"; R = np.load(f"{A2}/a1terms_va.npy"); J = np.load(f"{A2}/j14cen_va.npy")
F = np.load("/home/dcvetkovic/work/perftest/combo_in/fm_f24_va.npy").astype(np.float64).ravel()
Nw = np.load(newp).astype(np.float64).ravel(); Nw = (Nw - Nw.mean()) / Nw.std()
y = G.y.astype(int); N = len(y); E = N // 10
G.kept = json.load(open(kp)); Sv = G.pool("va"); X = np.column_stack([Sv[n][0] for n in Sv]).astype(np.float64)
print(f"base {kp} ({len(Sv)} cols); NEW {newp} (std); corr(NEW, f24) {np.corrcoef(Nw, F)[0, 1]:.3f}", flush=True)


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


base_of = lambda w: norm.ppf(rankdata(wblend(X, w)) / (N + 1)) + R + 0.105 * J
GRID = np.round(np.arange(0, 0.141, 0.01), 3)                    # rule 2: [0, 2 x 0.07]
cap = lambda b, v: np.clip(v, -3 * b.std(), 3 * b.std())
ARMS = {"SWAP": lambda b, g: b + cap(b, g * Nw), "BOTH": lambda b, g: b + 0.07 * F + cap(b, g * Nw),
        "SHARE": lambda b, g: b + cap(b, g * (F + Nw))}
rng = np.random.default_rng(0); splits = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
res = {a: [] for a in ARMS}; gs = {a: [] for a in ARMS}
for tr in splits:
    te = ~tr; b = base_of(caruana(X[tr], y[tr])); ref_te = AUC(y[te], (b + 0.07 * F)[te])
    for a, fn in ARMS.items():
        g = max(GRID, key=lambda g: AUC(y[tr], fn(b, g)[tr])); gs[a].append(float(g))
        res[a].append(AUC(y[te], fn(b, g)[te]) - ref_te)
bf = base_of(caruana(X, y)); ref = bf + 0.07 * F
ev = np.arange(E); rb = np.random.default_rng(1)
for a, fn in ARMS.items():
    d = np.array(res[a]); gm = float(np.median(gs[a])); s = fn(bf, gm)
    bs = []
    for _ in range(1000):
        e = rb.choice(ev, E); i = (e[:, None] * 10 + np.arange(10)).ravel()
        bs.append(AUC(y[i], s[i]) - AUC(y[i], ref[i]))
    bs = np.array(bs); p, q10 = (bs > 0).mean(), np.percentile(bs, 10)
    ok = d.mean() > 0 and (d > 0).all() and p >= 0.85 and q10 > 0
    print(f"{a:5s} vs REF(0.07 f24): honest {d.mean():+.5f} folds {np.round(d * 1e5).astype(int).tolist()}e-5 ({int((d > 0).sum())}/4), "
          f"g {gs[a]} -> median {gm}; bootstrap P(>0) {p:.2f}, p10 {q10:+.5f}{'  KEEP' if ok else ''}", flush=True)
