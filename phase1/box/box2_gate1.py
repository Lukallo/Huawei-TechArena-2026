#!/usr/bin/env python3
"""box2: lean one-arm offset gate for P4 (time-boxed): REF = a2 form of the Caruana-48 refit blend + 0.07 fm_f24 + EXTRA offsets;
ADD arm = REF + g * NEW (NEW constant per event = MEAN arm). Honest: house halves (gate.py rng), refit + g on the train half
(grid [0, 0.20]), scored on the test half. Bootstrap: 1000 event resamples, full-val refit, median fold g; P(>0), p10.
Shrunk g per the 22:31 rule: g x min(1, sqrt((P - 0.5) / 0.5)).  usage: EXTRA=va:g python box/box2_gate1.py kept.json NEW_va.npy"""
import importlib.util, json, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
kp, newp = sys.argv[1], sys.argv[2]
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "../fm2/a2parts"; R = np.load(f"{A2}/a1terms_va.npy"); J = np.load(f"{A2}/j14cen_va.npy")
F = np.load("/home/dcvetkovic/work/perftest/combo_in/fm_f24_va.npy").astype(np.float64).ravel()
X0 = 0.0
for one in [x for x in os.environ.get("EXTRA", "").split(",") if x]:
    p, g = one.rsplit(":", 1); X0 = X0 + float(g) * np.load(p).astype(np.float64).ravel()
z = np.load(newp).astype(np.float64).ravel()
y = G.y.astype(int); N = len(y); E = N // 10
G.kept = json.load(open(kp)); Sv = G.pool("va"); X = np.column_stack([Sv[n][0] for n in Sv]).astype(np.float64)
def wblend(Xm, w):
    acc = np.zeros(len(Xm))
    for j in range(Xm.shape[1]):
        if w[j]: acc = acc + float(w[j]) * Xm[:, j]
    return acc / float(np.sum(w))
def caruana(Xm, yy, steps=48):
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(Xm))
    for t in range(steps):
        j = max(range(Xm.shape[1]), key=lambda j: AUC(yy, (cur * t + Xm[:, j]) / (t + 1))); cnt[j] += 1; cur = (cur * t + Xm[:, j]) / (t + 1)
    return cnt
ref_of = lambda w: norm.ppf(rankdata(wblend(X, w)) / (N + 1)) + R + 0.105 * J + 0.07 * F + X0
GR = np.round(np.arange(0, 0.201, 0.01), 3)
rng = np.random.default_rng(0); sp = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); sp += [h, ~h]
d, gs = [], []
for tr in sp:
    te = ~tr; r = ref_of(caruana(X[tr], y[tr]))
    g = max(GR, key=lambda g: AUC(y[tr], (r + g * z)[tr])); gs.append(float(g)); d.append(AUC(y[te], (r + g * z)[te]) - AUC(y[te], r[te]))
    print(f"  split: g {g} test delta {d[-1]:+.6f}", flush=True)
d = np.array(d); gm = float(np.median(gs)); rf = ref_of(caruana(X, y)); s = rf + gm * z
rb = np.random.default_rng(1); bs = []
for _ in range(1000):
    e = rb.choice(E, E); i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y[i], s[i]) - AUC(y[i], rf[i]))
bs = np.array(bs); P = (bs > 0).mean(); q = np.percentile(bs, 10); gsh = gm * min(1.0, np.sqrt(max(P - 0.5, 0) / 0.5))
ok = (d > 0).all() and d.mean() > 0 and P >= 0.85 and q > 0
print(f"GATE1 {os.path.basename(newp)} on REF(+0.07 f24 + EXTRA): honest {d.mean():+.6f} folds {np.round(d * 1e5).astype(int).tolist()}e-5 "
      f"({int((d > 0).sum())}/4), g {gs} median {gm}; bootstrap P {P:.3f} p10 {q:+.6f}; shrunk g {gsh:.4f}{'  PASS' if ok else '  FAIL'}", flush=True)
