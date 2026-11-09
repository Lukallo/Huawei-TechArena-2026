#!/usr/bin/env python3
"""marla R191 (pre-registered box/MESSAGES.md 19:1x UTC 4 Nov): MULTI-SOURCE C2 carry. Per source event, fable5_carry.py's residual
r = (clicks in the event) - sum_i iso(probit-rank(score))_i, iso fitted on that source's own labels. Sources: the val pool event
(score P5_va, = C2) and the C3 row (first event per user in [C3, C4); score = P5-count-weighted rank average of the 18 cleared C3 members).
Arms: C2 (pool only), C3 (C3 only, record), M (mean of the user's available residuals). Read on fresh d6 events vs box3_BL22_d6_base,
fixed g -0.015 on each column's own z, 4 random event halves (rng 0), 1000-event bootstrap of M - C2.
  python box/marla_r191.py <dir with train.npz, pool rows, P5_va, c3 rows/y/X, weights json, d6 rows/y, d6 base> [EVAL=1 -> eval columns]"""
import json, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score as AUC

V = sys.argv[1]; DATA = sys.argv[2] if len(sys.argv) > 2 else V
T = np.load(f"{DATA}/train.npz"); r_ev, r_user = T["r_ev"].astype(np.int64), T["r_user"].astype(np.int64); NU = 54456
L = lambda f: np.load(f"{V}/{f}")
pr = lambda v: norm.ppf((rankdata(v) - 0.5) / len(v))


def resid(rows, y, score):
    z = pr(score); p = IsotonicRegression(out_of_bounds="clip").fit(z, y).predict(z)
    ev = r_ev[rows]; ue, inv = np.unique(ev, return_inverse=True); assert (np.bincount(inv) == 10).all()
    res = np.bincount(inv, weights=y - p); usr = np.zeros(len(ue), np.int64); usr[inv] = r_user[rows]
    R = np.zeros(NU); E = np.full(NU, -1, np.int64); H = np.zeros(NU, bool); R[usr] = res; E[usr] = ue; H[usr] = True
    return R, E, H


pool = L("box5_r157_Rva.npy").astype(np.int64); ypool = T["r_click"][pool].astype(int)
Rp, Ep, Hp = resid(pool, ypool, L("box2_PROBE_P5_va.npy").astype(float).ravel())
c3 = L("box3_c3_rows.npy").astype(np.int64); y3 = L("box3_c3_y.npy").astype(int); assert np.array_equal(y3, T["r_click"][c3])
X3 = L("box3_r170_X_c3.npy").astype(float); W = json.load(open(f"{V}/r170_final_weights.json")); w = np.array(W["w_p5_control_all_c4"], float)
ok = ~np.isnan(X3).any(0); w3 = w * ok; s3 = (X3[:, ok] * w3[ok]).sum(1) / w3[ok].sum()
print(f"C3 source: {len(c3) // 10:,} events, {ok.sum()} member columns ({w3.sum() / w.sum():.3f} of P5's weight), score AUC {AUC(y3, s3):.5f}")
R3, E3, H3 = resid(c3, y3, s3)
print(f"users with pool residual {Hp.sum():,}, with C3 residual {H3.sum():,}, both {(Hp & H3).sum():,}; corr of the two residuals over 'both' users "
      f"{np.corrcoef(Rp[Hp & H3], R3[Hp & H3])[0, 1]:+.4f}")
n = Hp.astype(float) + H3; RM = np.where(n > 0, (Rp + R3) / np.maximum(n, 1), 0.0)

d6 = L("box5_d6_rows.npy").astype(np.int64); y6 = L("box5_d6_y.npy").astype(int); u6, e6 = r_user[d6], r_ev[d6]
base = pr(L("box3_BL22_d6_base.npy").astype(float).ravel()); fresh = ~np.isin(e6, np.unique(r_ev[pool]))
col = {"C2": np.where(Ep[u6] == e6, 0.0, Rp[u6]), "C3": R3[u6], "M": np.where(Ep[u6] == e6, R3[u6], RM[u6])}
zs = lambda c: (c - c.mean()) / c.std(); g = -0.015; m = fresh; b0 = AUC(y6[m], base[m])
fe = np.flatnonzero(m[::10]); rng = np.random.default_rng(0); halves = []
for _ in range(2):
    h = rng.random(len(fe)) < 0.5; halves += [fe[h], fe[~h]]
rows_of = lambda evs: (evs[:, None] * 10 + np.arange(10)).ravel()
S = {k: base + g * zs(v) for k, v in col.items()}
for k in col:
    hd = [AUC(y6[rows_of(h)], S[k][rows_of(h)]) - AUC(y6[rows_of(h)], base[rows_of(h)]) for h in halves]
    print(f"{k:3s}: fresh d6 {1e6 * (AUC(y6[m], S[k][m]) - b0):+6.1f}e-6  halves [{' '.join(f'{1e6 * d:+.1f}' for d in hd)}]  nonzero {np.mean(col[k][m] != 0):.3f}")
dh = [(AUC(y6[rows_of(h)], S["M"][rows_of(h)]) - AUC(y6[rows_of(h)], S["C2"][rows_of(h)])) for h in halves]
rb = np.random.default_rng(1); bs = []
for _ in range(1000):
    e = rb.choice(fe, len(fe)); r = rows_of(e); bs.append(AUC(y6[r], S["M"][r]) - AUC(y6[r], S["C2"][r]))
bs = np.array(bs); tot = AUC(y6[m], S["M"][m]) - AUC(y6[m], S["C2"][m])
print(f"R191 M - C2: total {tot * 1e6:+.1f}e-6, halves [{' '.join(f'{1e6 * d:+.1f}' for d in dh)}], boot P {(bs > 0).mean():.3f} p10 {np.percentile(bs, 10) * 1e6:+.1f}e-6"
      f"  -> {'PASS' if tot > 0 and sum(d > 0 for d in dh) >= 3 else 'FAIL'}")
for gg in (-0.010, -0.020, -0.025):
    print(f"  record g {gg}: M {1e6 * (AUC(y6[m], (base + gg * zs(col['M']))[m]) - b0):+.1f}  C2 {1e6 * (AUC(y6[m], (base + gg * zs(col['C2']))[m]) - b0):+.1f}")
