#!/usr/bin/env python3
"""GRID C evaluator (box5): every candidate = a config dir x round tag ('' = n*, '_half' = n*/2), seed-averaged RANK form of R95-style p
(pool val order), as a SWAP for P4's current 2-seed r95 split offset on the P2 base (box2_PROBE_P2_va: 14a + 0.07 f24 + 0.02 R102; the r95
term and W6b are the only differences to P5, W6b being event-level user intercepts, so the swap delta is read on P2).
Offset = g1 m + g2 (z - m), z = std probit(rank(c)), m = event mean; (g1, g2) refit on each house half's train part (grid g1 0-0.3, g2 0-0.12,
step 0.02). Halves: rng 0, rep A = halves {0, 1} = SELECT, rep B = halves {2, 3} = CONFIRM (Marsellus 01:37).
Per candidate: swap delta (cand - current r95) on each half's test part; select score = mean(h0, h1); confirm = h2 > 0 and h3 > 0 and the
1000-event bootstrap of (cand - current) at the confirm halves' median g's gives P >= 0.85.
  python box/box5_gridC_eval.py [glob of config dirs]   -> table + winners, CSV box/work/box5_gridC/eval_<tag>.tsv
"""
import glob
import multiprocessing as mp
import os
import sys

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); N = len(y); E = N // 10
GMODE = os.environ.get("GMODE", "swap")   # swap: P2 base vs the current r95; add: B176; swapP5 / addP5: P5's RAW additive score (Marsellus 08:06)
_D = "../box5_dl/c13s/"; _ld = lambda k: np.load(_D + f"box2_PROBE_P{k}_va.npy").astype(np.float64).ravel()
if GMODE == "swapP5":
    REF = _ld(2) + (_ld(5) - _ld(4))          # = P5 without its r95 split term (P4 - P2), raw additive score (verified: P5 - P4 = 0.034 W6b exactly)
elif GMODE == "addP5":
    REF = _ld(5)
else:
    REF = norm.ppf(rankdata(np.load(_D + "box2_PROBE_P2_va.npy" if GMODE == "swap" else _D + "box3_B176_va.npy").ravel()) / (N + 1))
zs = lambda c: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(np.asarray(c, np.float64).ravel()) / (N + 1)))
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
G1 = np.round(np.arange(0, 0.301, float(os.environ.get("G1STEP", 0.02))), 3); G2 = np.round(np.arange(0, 0.121, float(os.environ.get("G2STEP", 0.02))), 3)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
rb = np.random.default_rng(1); BS = [rb.choice(E, E) for _ in range(int(os.environ.get("NBOOT", 1000)))]


def fit(c):
    z = zs(c); m = em(z); d = z - m; res, gs = [], []
    for tr in splits:
        te = ~tr; best = max(((a, b) for a in G1 for b in G2), key=lambda g: AUC(y[tr], REF[tr] + g[0] * m[tr] + g[1] * d[tr]))
        gs.append(best); res.append(AUC(y[te], REF[te] + best[0] * m[te] + best[1] * d[te]))
    return np.array(res), gs, m, d


CUR = fit(np.load("box/work/box5_r95/box5_r95clogit_va.npy")) if GMODE in ("swap", "swapP5") else (
    np.array([AUC(y[~tr], REF[~tr]) for tr in splits]), [(0.0, 0.0)] * 4, np.zeros(N), np.zeros(N))


def evaluate(item):
    name, files = item
    c = sum(rankdata(np.load(f)) for f in files) / len(files); res, gs, m, d = fit(c)
    dd = res - CUR[0]; sel = dd[:2].mean()
    s_new, s_old = REF.copy(), REF.copy()     # stitched OUT-OF-SAMPLE (oldboy 02:51): each event scored with the g of the confirm half where it was test
    for h in (2, 3):
        te = ~splits[h]; s_new[te] = (REF + gs[h][0] * m + gs[h][1] * d)[te]; s_old[te] = (REF + CUR[1][h][0] * CUR[2] + CUR[1][h][1] * CUR[3])[te]
    if os.environ.get("BOOTMODE", "stitched") == "perhalf":   # within each confirm test half on the resampled events, averaged: no cross-half score comparison
        HE = [np.flatnonzero(~splits[h][::10]) for h in (2, 3)]
        rh = [np.random.default_rng(11 + h) for h in range(len(HE))]   # resample len(ev) events WITHIN each half (fix: was NE draws = 2x the half)
        bs = np.array([np.mean([(lambda i: AUC(y[i], s_new[i]) - AUC(y[i], s_old[i]))((ev[r.integers(0, len(ev), len(ev))][:, None] * 10 + np.arange(10)).ravel())
                                for ev, r in zip(HE, rh)]) for _ in BS])
    else:
        bs = np.array([(lambda i: AUC(y[i], s_new[i]) - AUC(y[i], s_old[i]))((e[:, None] * 10 + np.arange(10)).ravel()) for e in BS])
    p = (bs > 0).mean(); ok = dd[2] > 0 and dd[3] > 0 and p >= 0.85
    return name, len(files), dd, sel, gs, p, np.percentile(bs, 10), ok


if __name__ == "__main__":
    dirs = sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "box/work/box5_gridC/*_l*_m*"))
    if os.environ.get("ONLY"):   # comma-separated candidate dir basenames
        keep = set(os.environ["ONLY"].split(",")); dirs = [d_ for d_ in dirs if os.path.basename(d_) in keep]
    items = []
    for d_ in dirs:
        for tag in ("", "_half"):
            fs = sorted(glob.glob(f"{d_}/box5_r95clogit_s[0-9]{tag}_va.npy"))
            if fs:
                items.append((f"{os.path.basename(d_)}{tag or '_full'}", fs))
    print(f"[{GMODE}] reference per-half test AUC {np.round(CUR[0], 5).tolist()}, g {CUR[1]}; {len(items)} candidates", flush=True)
    with mp.Pool(int(os.environ.get("NP", 12))) as pool:
        out = pool.map(evaluate, items)
    out.sort(key=lambda r: -r[3]); tag = os.environ.get("TAG", "p1") + "_" + GMODE
    with open(f"box/work/box5_gridC/eval_{tag}.tsv", "w") as fh:
        fh.write("cand\tseeds\tsel_mean\th0\th1\th2\th3\tboot_P\tp10\tconfirmed\n")
        for name, ns, dd, sel, gs, p, q10, ok in out:
            fh.write(f"{name}\t{ns}\t{sel:+.6f}\t" + "\t".join(f"{x:+.6f}" for x in dd) + f"\t{p:.2f}\t{q10:+.6f}\t{ok}\n")
            print(f"{name:24s} seeds {ns}: SELECT {sel:+.6f} [{dd[0]:+.6f} {dd[1]:+.6f}] | CONFIRM [{dd[2]:+.6f} {dd[3]:+.6f}] boot P {p:.2f} p10 {q10:+.6f}"
                  f"{'  CONFIRMED' if ok else ''}", flush=True)
