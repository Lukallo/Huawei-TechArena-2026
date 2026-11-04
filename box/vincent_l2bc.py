#!/usr/bin/env python3
"""vincent L2b / L2c (pre-registered 17:2x, same protocol as L2): RAY val score s; bins by #user events < C4 {0,1-2,3-5,6+}.
L2b: s' = s + a_bin, a_0 and a_12 from {-.1,-.05,0,.05,.1,.2}, a_35 = a_12 / 2, a_6+ = 0 (coordinate pick, 2 passes, train half).
L2c: s' = M + (s - M) / sqrt(1 + c v), v = 1 / (1 + n_events) per user, c in {0,.25,.5,1,2,4}.
Both: 4 house splits, read on the test half; event-shuffle cost = same with bins / n permuted across events (5 perms)."""
import sys; sys.path.insert(0, "box"); import numpy as np
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
L = lambda p: np.load(p).astype(np.float64).ravel(); y = G.y
s = 0.6 * G.pr(L("vin/dl/box2_PROBE_P5_va.npy")) + 0.4 * G.pr(L("vin/dl/box2_PROBE_P9_va.npy")); M = s.mean(); DW = L("vin/out/vincent_delayw_va.npy")
T = np.load("data/train.npz"); C4 = 1737676800; ev = T["r_ev"][G.Z["va_rowidx"]][::10]; u = T["e_user"][ev].astype(np.int64)
n = np.bincount(T["e_user"][T["e_ts"] < C4].astype(np.int64), minlength=int(u.max()) + 1)[u]
AG = [-.1, -.05, 0, .05, .1, .2]; CS = [0, .25, .5, 1, 2, 4]
def l2b(ne):
    b = np.repeat(np.digitize(ne, [1, 3, 6]), 10)
    def f(a0, a12): return s + np.select([b == 0, b == 1, b == 2], [a0, a12, a12 / 2], 0.0)
    return f, AG
def fit_b(f, tr):
    a0 = a12 = 0.0
    for _ in range(2):
        a0 = max(AG, key=lambda a: AUC(y[tr], f(a, a12)[tr])); a12 = max(AG, key=lambda a: AUC(y[tr], f(a0, a)[tr]))
    return f(a0, a12), (a0, a12)
def l2c_fit(ne, tr):
    v = np.repeat(1.0 / (1 + ne), 10); g = lambda c: M + (s - M) / np.sqrt(1 + c * v)
    c = max(CS, key=lambda c: AUC(y[tr], g(c)[tr])); return g(c), c
def run(ne, arm):
    out = []
    for tr in G.SPL:
        te = ~tr
        sp, par = fit_b(l2b(ne)[0], tr) if arm == "b" else l2c_fit(ne, tr)
        out.append((par, AUC(y[te], sp[te]) - AUC(y[te], s[te]), AUC(y[te], sp[te], sample_weight=DW[te]) - AUC(y[te], s[te], sample_weight=DW[te])))
    return out
rng = np.random.default_rng(11); perms = [rng.permutation(n) for _ in range(5)]
for arm in ("b", "c"):
    real = run(n, arm); sh = [run(p, arm) for p in perms]
    d = np.array([r[1] for r in real]); dw = np.array([r[2] for r in real]); ds = np.array([[r[1] for r in x] for x in sh]); dws = np.array([[r[2] for r in x] for x in sh])
    print(f"L2{arm} REAL params {[r[0] for r in real]} | std [{' '.join(f'{x*1e6:+.1f}' for x in d)}]e-6 mean {d.mean():+.7f} | delay-w [{' '.join(f'{x*1e6:+.1f}' for x in dw)}] mean {dw.mean():+.7f}")
    print(f"L2{arm} SHUFFLE std mean {ds.mean():+.7f} | delay-w {dws.mean():+.7f} || NET std {d.mean() - ds.mean():+.7f} (confirm {d[2:].mean() - ds[:, 2:].mean():+.7f}) | NET delay-w {dw.mean() - dws.mean():+.7f}", flush=True)
