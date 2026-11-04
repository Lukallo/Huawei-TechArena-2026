#!/usr/bin/env python3
"""angel 16:2x: are P5's shipped offset g's right on the d6 leg? Rebuild box3's R171-blend P5-like d6 base (P5 counts from
box/final/kept_combo14a_local.json over the 17/19 members with C6 builds in box3_r171_X_d6, probit(rank) + 0.07 f24 + 0.02 R102 +
r95off + 0.034 W6b at C6), then refit on d6 train halves: (s_m, s_w) of r95off_d6's event-mean / within parts, and the scale of
R102 / f24 / W6b g's; and read r180_r95any as an ADD on it. Env D = download dir (box-results-3 files + run/adx pool).
Result 4 Nov: r95 (s_m, s_w) = (1.0, 2.0 = grid max) both halves, +61..+109e-6 over (1, 1) fresh; R102 scale 0; f24 1.5x; W6b 1-2x;
r95any ADD g -0.025..-0.03, +55..+89e-6 (a spurious d6 pass; it is -12e-6 on val). The fixed-g P5-like d6 base is biased for any
candidate correlated with the offsets: refit the base g's per d6 train half jointly with the candidate, or do not use d6 as decider.
"""
import json, os
import numpy as np
from scipy.stats import norm, rankdata
D = os.environ["D"]; ld = lambda p: np.load(p).astype(np.float64).ravel()
def auc(y, s):
    r = rankdata(s); n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
W = {e["name"]: e["w"] for e in json.load(open("box/final/kept_combo14a_local.json"))}
cols = json.load(open(f"{D}/box-results-3/box3_r171_X_d6_columns.json"))["columns"]; X = np.load(f"{D}/box-results-3/box3_r171_X_d6.npy")
d6r = np.load(f"{D}/box-results-3/box5_d6_rows.npy"); N = len(d6r); y = np.load(f"{D}/box-results-3/box5_d6_y.npy").astype(int).ravel()
if len(y) == N // 10: y = np.repeat(y, 10)
rep = lambda v: np.repeat(v, 10) if len(v) == N // 10 else v
use = [(j, W[c]) for j, c in enumerate(cols) if c in W and not np.isnan(X[:, j]).any()]
print(f"P5 members with C6 builds: {len(use)}/19; dropped weight share {1 - sum(w for _, w in use) / sum(W.values()):.3f}")
base = norm.ppf(rankdata(sum(w * X[:, j] for j, w in use) / sum(w for _, w in use)) / (N + 1))
f24, r102, r95, w6b = (rep(ld(f"{D}/box-results-3/{n}")) for n in ("magpie_d6_f24.npy", "magpie_d6_r102.npy", "box5_r95off_d6.npy", "wolf_w6b_d6.npy"))
p5l = base + 0.07 * f24 + 0.02 * r102 + r95 + 0.034 * w6b
fresh = np.repeat((~np.isin(d6r, np.load(f"{D}/run/adx/pool_rg/pool_r6_rg.npz")["va_rowidx"])).reshape(-1, 10).all(1), 10)
print(f"P5-like d6 base: full {auc(y, p5l):.6f}, fresh {auc(y[fresh], p5l[fresh]):.6f}")
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10); m = em(r95); w = r95 - m; E = N // 10
h = np.repeat(np.random.default_rng(0).random(E) < 0.5, 10); bw = p5l - r95; S = np.arange(0, 2.01, 0.25)
for lab, mask in (("full", np.ones(N, bool)), ("fresh", fresh)):
    res = []
    for tr0 in (h, ~h):
        tr, te = tr0 & mask, (~tr0) & mask
        b = max(((a, c) for a in S for c in S), key=lambda t: auc(y[tr], bw[tr] + t[0] * m[tr] + t[1] * w[tr]))
        res.append((b, round((auc(y[te], bw[te] + b[0] * m[te] + b[1] * w[te]) - auc(y[te], p5l[te])) * 1e6, 1)))
    print(f"  r95 (s_m, s_w) refit on d6 {lab}: {res}")
    for nm, col, g in (("R102", r102, 0.02), ("f24", f24, 0.07), ("W6b", w6b, 0.034)):
        print(f"    scale of {nm} g on d6 {lab}:", [float(max(np.arange(0, 3.01, 0.25), key=lambda t: auc(y[tr0 & mask], (p5l - g * col + t * g * col)[tr0 & mask]))) for tr0 in (h, ~h)])
z = rep(ld(f"{D}/box-results-3/r180_r95any_d6.npy")); z = (z - z.mean()) / z.std(); z = np.clip(z, *np.percentile(z, [0.1, 99.9]))
GRID = np.round(np.arange(-0.04, 0.1201, 0.005), 4)
for lab, mask in (("full", np.ones(N, bool)), ("fresh", fresh)):
    out = []
    for r_ in range(2):
        hh = np.repeat(np.random.default_rng(r_).random(E) < 0.5, 10)
        for tr0 in (hh, ~hh):
            tr, te = tr0 & mask, (~tr0) & mask; g = float(max(GRID, key=lambda v: auc(y[tr], p5l[tr] + v * z[tr])))
            out.append((g, round((auc(y[te], p5l[te] + g * z[te]) - auc(y[te], p5l[te])) * 1e6, 1)))
    print(f"r95any ADD on the P5-like d6 base ({lab}): {out}")
