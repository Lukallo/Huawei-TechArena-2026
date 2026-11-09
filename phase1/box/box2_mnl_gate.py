#!/usr/bin/env python3
"""box2 11-way softmax offset gate on P5 (Marsellus 08:06 lane). Candidate column c (val, pool va_rowidx order; a seed rank-average
of the model's slate probability p, as box5_r95clogit) enters in R95's SPLIT form: z = std probit(rank(c)), m = event mean of z,
d = z - m. Base per house split k = box/work/gridE/base.npz (P5 refit on train half k: 14a members + P5's offsets incl. the current
r95 term 0.147 m95 + 0.059 d95).
  ADD  : base + g1 m + g2 d
  SWAP : (base - 0.147 m95 - 0.059 d95) + g1 m + g2 d     vs the same base with r95's own split refit (g1, g2 per half) = REF
g1, g2 by coordinate ascent on the train half (grid [-0.05 .. 0.30]); delta on the test half; select {0,1} / confirm {2,3};
confirm-half 1000-event bootstrap (P >= 0.85, p10 > 0).
usage: python box/box2_mnl_gate.py NAME VA.npy
"""
import sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
NAME, VA = sys.argv[1], sys.argv[2]; W = "box/work/gridE"
B = np.load(f"{W}/base.npz"); y, TR, BASE = B["y"], B["tr"], B["base"]; N = len(y); E = N // 10
L = lambda p: np.load(p).astype(np.float64).ravel()
m95, d95 = L("box/work/r95m_va.npy"), L("box/work/r95d_va.npy")
zs = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))
z = zs(L(VA)); m = np.repeat(z.reshape(E, 10).mean(1), 10); d = z - m
print(f"{NAME}: AUC alone {AUC(y, L(VA)):.5f}; corr(z, r95 z) {np.corrcoef(z, m95 + d95)[0, 1]:.4f}; corr(m, m95) {np.corrcoef(m, m95)[0, 1]:.4f}", flush=True)
GR = np.round(np.arange(-0.05, 0.301, 0.01), 3)


def fit2(b, M, D, tr):
    g1, g2 = 0.0, 0.0
    for _ in range(2):
        g1 = max(GR, key=lambda v: AUC(y[tr], (b + v * M + g2 * D)[tr]))
        g2 = max(GR, key=lambda v: AUC(y[tr], (b + g1 * M + v * D)[tr]))
    return g1, g2


def arm(kind):
    d_, gs, sc = [], [], []
    for k in range(4):
        tr, te = TR[k], ~TR[k]
        if kind == "ADD":
            ref = BASE[k]; g = fit2(ref, m, d, tr); s = ref + g[0] * m + g[1] * d
        else:
            b0 = BASE[k] - 0.147 * m95 - 0.059 * d95
            gr = fit2(b0, m95 / m95.std(), d95 / d95.std(), tr); ref = b0 + gr[0] * m95 / m95.std() + gr[1] * d95 / d95.std()
            g = fit2(b0, m, d, tr); s = b0 + g[0] * m + g[1] * d
        d_.append(AUC(y[te], s[te]) - AUC(y[te], ref[te])); gs.append(g); sc.append((s, ref))
    rb = np.random.default_rng(7); out = []
    for _ in range(1000):
        v = []
        for k in (2, 3):
            ev = np.unique(np.flatnonzero(~TR[k]) // 10); e = rb.choice(ev, len(ev)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            s, ref = sc[k]; v.append(AUC(y[i], s[i]) - AUC(y[i], ref[i]))
        out.append(np.mean(v))
    out = np.array(out); d_ = np.array(d_); P, q = (out > 0).mean(), np.percentile(out, 10)
    ok = d_[0] > 0 and d_[1] > 0 and d_[2] > 0 and d_[3] > 0 and P >= 0.85 and q > 0
    print(f"  {kind:4s}: select [{d_[0]*1e6:+.1f} {d_[1]*1e6:+.1f}] confirm [{d_[2]*1e6:+.1f} {d_[3]*1e6:+.1f}]e-6, 4-half {d_.mean():+.6f}; "
          f"g (m, d) {[tuple(float(x) for x in g) for g in gs]}; confirm-boot P {P:.3f} p10 {q:+.6f}{'  CONFIRMED' if ok else ''}", flush=True)


for kind in ("ADD", "SWAP"):
    arm(kind)
