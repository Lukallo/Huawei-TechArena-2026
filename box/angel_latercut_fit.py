#!/usr/bin/env python3
"""angel 'LATER-CUT P5' recalibration fit (moonshot 18:36; tyler 18:39 names it the >= +100e-6 lever if his LSE probe lands).
Base = box3's R171 d6 blend (18 P5 members at P5 counts, probit(rank)) + P5's four d6 offsets. Parameters, all fit on d6 TRAIN halves
by coordinate ascent (3 passes), READ on the other half (4 reads: rng 0 / 1 x both directions), fresh events (not in the C4 pool):
  scales s_f24, s_r102, s_r95m, s_r95w, s_w6b in {0, .25, ..., 2}  (1 = P5's shipped g)
  g_lse in {-0.03 .. +0.03 step .005} on z(event logsumexp of the current probit score)   (tyler's one-parameter probe generalised)
  lambda in {0.9 .. 1.3 step .05}: s' = m_e + lambda (s - m_e), within / between balance
Outputs: per-read fitted params + test-half gain over the shipped (1,1,1,1,1, 0, 1); the SHRUNK rule (0.5 shipped + 0.5 fit, applied
from the train half to the test half) as the shippable version; mean params to hand to box3 for the C7 build. Env D = download dir.
"""
import json, os
import numpy as np
from scipy.stats import norm, rankdata
D = os.environ["D"]; ld = lambda p: np.load(p).astype(np.float64).ravel()
def auc(y, s):
    r = rankdata(s); n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
def lse(v):
    m = v.reshape(-1, 10); mx = m.max(1, keepdims=True); return np.repeat((mx + np.log(np.exp(m - mx).sum(1, keepdims=True)))[:, 0], 10)
W = {e["name"]: e["w"] for e in json.load(open("box/final/kept_combo14a_local.json"))}
cols = json.load(open(f"{D}/box-results-3/box3_r171_X_d6_columns.json"))["columns"]; X = np.load(f"{D}/box-results-3/box3_r171_X_d6.npy")
d6r = np.load(f"{D}/box-results-3/box5_d6_rows.npy"); N = len(d6r); y = np.load(f"{D}/box-results-3/box5_d6_y.npy").astype(int).ravel()
if len(y) == N // 10: y = np.repeat(y, 10)
rep = lambda v: np.repeat(v, 10) if len(v) == N // 10 else v
use = [(j, W[c]) for j, c in enumerate(cols) if c in W and not np.isnan(X[:, j]).any()]
base = norm.ppf(rankdata(sum(w * X[:, j] for j, w in use) / sum(w for _, w in use)) / (N + 1))
f24, r102, r95, w6b = (rep(ld(f"{D}/box-results-3/{n}")) for n in ("magpie_d6_f24.npy", "magpie_d6_r102.npy", "box5_r95off_d6.npy", "wolf_w6b_d6.npy"))
P = {"f24": 0.07 * f24, "r102": 0.02 * r102, "r95m": em(r95), "r95w": r95 - em(r95), "w6b": 0.034 * w6b}
fresh = np.repeat((~np.isin(d6r, np.load(f"{D}/run/adx/pool_rg/pool_r6_rg.npz")["va_rowidx"])).reshape(-1, 10).all(1), 10); E = N // 10
SHIP = {k: 1.0 for k in P} | {"g_lse": 0.0, "lam": 1.0}
GR = {k: list(np.arange(0, 2.01, 0.25)) for k in P} | {"g_lse": list(np.round(np.arange(-0.03, 0.0301, 0.005), 3)), "lam": list(np.round(np.arange(0.9, 1.301, 0.05), 2))}
def score(th):
    s = base + sum(th[k] * P[k] for k in P)
    if th["g_lse"]: z = lse(s); s = s + th["g_lse"] * (z - z.mean()) / z.std()
    if th["lam"] != 1.0: m = em(s); s = m + th["lam"] * (s - m)
    return s
def fit(tr):
    th = dict(SHIP)
    for _ in range(3):
        for k in GR: th[k] = max(GR[k], key=lambda v: auc(y[tr], score({**th, k: v})[tr]))
    return th
reads = []
for r_ in (0, 1):
    hh = np.repeat(np.random.default_rng(r_).random(E) < 0.5, 10)
    for h in (hh, ~hh):
        tr, te = (~h) & fresh, h & fresh; th = fit(tr); shr = {k: 0.5 * SHIP[k] + 0.5 * th[k] for k in th}
        a0 = auc(y[te], score(SHIP)[te]); g_full = auc(y[te], score(th)[te]) - a0; g_shr = auc(y[te], score(shr)[te]) - a0
        reads.append((th, g_full, g_shr)); print(f"read: fit {th} | test-half gain FULL {g_full*1e6:+.1f}e-6, SHRUNK {g_shr*1e6:+.1f}e-6", flush=True)
mean_th = {k: float(np.mean([r[0][k] for r in reads])) for k in SHIP}
print("MEAN fitted params", {k: round(v, 3) for k, v in mean_th.items()})
print(f"cross-fit gains e-6: FULL {[round(r[1]*1e6,1) for r in reads]} mean {np.mean([r[1] for r in reads])*1e6:+.1f}; SHRUNK {[round(r[2]*1e6,1) for r in reads]} mean {np.mean([r[2] for r in reads])*1e6:+.1f}")
json.dump({"ship": SHIP, "mean_fit": mean_th, "shrunk": {k: 0.5 * SHIP[k] + 0.5 * mean_th[k] for k in SHIP}, "reads": [(r[0], r[1], r[2]) for r in reads]}, open(os.environ.get("OUT", "angel_latercut_fit.json"), "w"), indent=1)
