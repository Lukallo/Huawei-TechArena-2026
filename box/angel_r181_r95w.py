#!/usr/bin/env python3
"""angel R181 (pre-registered 16:1x UTC 4 Nov): 'r95 within at a later cut'. Arms: P5 + s * r95_w (extra within weight, s 0.5 / 1.0
on top of P5's 0.059; r95_w = within-event part of P5's r95 offset column), everything else P5. Reads: (a) val full pool, record;
(b) d6 fresh on the R171-blend P5-like base, other offsets at P5 g, paired per half + 300 event bootstraps; (c) same with the other
offsets' scales refit per half (tyler grid) for control AND arm. Env D = download dir. Result 4 Nov 16:2x:
(a) s .5 -6.4e-6, s 1 -25.1e-6; (b) s .5 [+60 +38 +49 +46]e-6 P>=.997, s 1 [+103 +61 +81 +80]; (c) s .5 [+44 +22 +38 +39], s 1 [+83 +42 +62 +70].
"""
import json, os
import numpy as np
from scipy.stats import norm, rankdata
D = os.environ["D"]; ld = lambda p: np.load(p).astype(np.float64).ravel()
def auc(y, s):
    r = rankdata(s); n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
P5 = ld(f"{D}/box-results/box2_PROBE_P5_va.npy"); y = np.load(f"{D}/run/adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int)
r95v = ld(f"{D}/box-results-3/box3_P5_off_va.npy") - 0.07 * ld(f"{D}/box-results/fm_f24_va.npy") - 0.02 * ld(f"{D}/box-results/box3_r102_va.npy") - 0.034 * ld(f"{D}/box-results/wolf_w6b_va.npy")
wv = r95v - em(r95v); a0 = auc(y, P5); print("VAL (a) extra s * r95_w, e-6:", {s: round((auc(y, P5 + s * wv) - a0) * 1e6, 1) for s in (0.25, 0.5, 1.0)})
W = {e["name"]: e["w"] for e in json.load(open("box/final/kept_combo14a_local.json"))}
cols = json.load(open(f"{D}/box-results-3/box3_r171_X_d6_columns.json"))["columns"]; X = np.load(f"{D}/box-results-3/box3_r171_X_d6.npy")
d6r = np.load(f"{D}/box-results-3/box5_d6_rows.npy"); N = len(d6r); y6 = np.load(f"{D}/box-results-3/box5_d6_y.npy").astype(int).ravel()
if len(y6) == N // 10: y6 = np.repeat(y6, 10)
rep = lambda v: np.repeat(v, 10) if len(v) == N // 10 else v
use = [(j, W[c]) for j, c in enumerate(cols) if c in W and not np.isnan(X[:, j]).any()]
base = norm.ppf(rankdata(sum(w * X[:, j] for j, w in use) / sum(w for _, w in use)) / (N + 1))
f24, r102, r95, w6b = (rep(ld(f"{D}/box-results-3/{n}")) for n in ("magpie_d6_f24.npy", "magpie_d6_r102.npy", "box5_r95off_d6.npy", "wolf_w6b_d6.npy"))
m6 = em(r95); w6 = r95 - m6; E = N // 10
fresh = np.repeat((~np.isin(d6r, np.load(f"{D}/run/adx/pool_rg/pool_r6_rg.npz")["va_rowidx"])).reshape(-1, 10).all(1), 10)
p5l = base + 0.07 * f24 + 0.02 * r102 + r95 + 0.034 * w6b; rb = np.random.default_rng(1)
halves = [h for r_ in (0, 1) for hh in [np.repeat(np.random.default_rng(r_).random(E) < 0.5, 10)] for h in (hh, ~hh)]
for s in (0.5, 1.0):
    res = []
    for h in halves:
        te = h & fresh; d = auc(y6[te], p5l[te] + s * w6[te]) - auc(y6[te], p5l[te]); ev = np.flatnonzero(te).reshape(-1, 10); ds = []
        for _ in range(300):
            pick = ev[rb.integers(0, len(ev), len(ev))].ravel(); ds.append(auc(y6[pick], p5l[pick] + s * w6[pick]) - auc(y6[pick], p5l[pick]))
        res.append((round(d * 1e6, 1), round(float(np.mean(np.array(ds) > 0)), 3)))
    print(f"(b) d6 fresh, other offsets at P5 g, extra s={s}: (delta e-6, boot P) per half {res}")
S = [0, .5, .75, 1, 1.25, 1.5, 2]; parts = {"f24": 0.07 * f24, "r102": 0.02 * r102, "r95m": m6, "w6b": 0.034 * w6b}
def refit(tr, extra):
    sc = {k: 1 for k in parts}; score = lambda sc_: base + sum(sc_[k] * parts[k] for k in parts) + w6 + extra
    for _ in range(2):
        for k in sc: sc[k] = max(S, key=lambda v: auc(y6[tr], score({**sc, k: v})[tr]))
    return sc, score(sc)
for s in (0.5, 1.0):
    res = []
    for h in halves:
        tr, te = (~h) & fresh, h & fresh; sc0, c0 = refit(tr, 0 * w6); sc1, c1 = refit(tr, s * w6)
        res.append((round((auc(y6[te], c1[te]) - auc(y6[te], c0[te])) * 1e6, 1), sc1))
    print(f"(c) d6 fresh, other offsets REFIT per half (control and arm), extra s={s}: {[r[0] for r in res]} e-6; arm scales {[r[1] for r in res]}")
