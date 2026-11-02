#!/usr/bin/env python3
"""F6 (loop-feinmaster, fm-executor): gates, delay and cohort breakdowns of A1 / A2 on the FAR split (C1) vs the STANDARD split (C4).
Reads data/fm_f6_c1.npz and data/fm_f6_c4.npz (fm_f6_scores.py). Per split:
  A1 = base + 0.03 cen(old) + 0.02 cen(B - old);  A2 = A1 + 0.105 cen(j14)   (fixed coefficients from val; nothing refitted)
  (a) A1 fixed over base, (b) A2 fixed over base, (b-a) A2 fixed over A1, per fold of fm_d3_common.Gate (4 user folds, seed 0)
  (c) cen(j14) with g cross-fitted over A1 (Gate.one), (d) Gaussian noise column over A1 (Gate.one)
Far split: within AUC by delay bin of base / A1 / A2 with bootstrap SE (200 event resamples); gain (b) per delay bin (row AUC and within)
with bootstrap SE; cohorts (new user, empty, h 1-4, delay >= 48 h) row / within AUC on both splits.
Labels used only to read AUCs.
"""
import sys, os
R = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, R); sys.path.insert(0, R + "/docs/LOOP_feinmaster/diag")
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, within_auc

G1, G2, GJ = 0.03, 0.02, 0.105
DB = [(0, 12), (12, 24), (24, 48), (48, 72), (72, 96), (96, 120), (120, 145)]
rng = np.random.default_rng(0)


def ev_within(s, y):
    """per-event within AUC (events with exactly one click, as fm_cohorts.within_auc); returns (event index, value)."""
    S = s.reshape(-1, 10); Y = y.reshape(-1, 10); hc = np.flatnonzero(Y.sum(1) == 1)
    S, Y = S[hc], Y[hc]; sp = S[Y == 1]
    return hc, ((S < sp[:, None]).sum(1) + 0.5 * ((S == sp[:, None]).sum(1) - 1)) / 9


def fast_auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    # ties: average ranks
    ss = s[o]; b = np.r_[True, ss[1:] != ss[:-1]]; gid = np.cumsum(b) - 1
    sums = np.bincount(gid, weights=np.arange(1, len(s) + 1)); cnt = np.bincount(gid); r[o] = (sums / cnt)[gid]
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


res = {}
for D in (4, 1):
    Z = np.load(f"{R}/data/fm_f6_c{D}.npz"); y = Z["y"]; E = len(y) // 10
    base, old, Bc, j = Z["base"], Z["old"], Z["B"], Z["j14"]
    a1 = base + G1 * cen(old) + G2 * cen(Bc - old); a2 = a1 + GJ * cen(j)
    S = {"base": base, "A1": a1, "A2": a2}
    print(f"\n===================== split C{D}: {E:,} target events, {len(y):,} rows, delays {Z['dh'].min():.1f}-{Z['dh'].max():.1f} h =====================")
    print(f"standalone: base global {AUC(y, base):.5f} within {within_auc(base, y):.5f} | A1 {AUC(y, a1):.5f} / {within_auc(a1, y):.5f} | "
          f"A2 {AUC(y, a2):.5f} / {within_auc(a2, y):.5f} | j14 alone {AUC(y, j):.5f} / {within_auc(j, y):.5f}")
    G = Gate(y, base, E)
    fixed = {}
    for tag, s in (("(a) A1 fixed over base", a1), ("(b) A2 fixed over base", a2)):
        d = np.array([AUC(y[G.fold == f], s[G.fold == f]) - G.base[f] for f in range(4)]); fixed[tag[:3]] = d
        print(f"  {tag:44s} {d.mean():+.6f} folds {np.round(d, 6)} ({(d > 0).sum()}/4 > 0)")
    d = fixed["(b)"] - fixed["(a)"]; fixed["(b-a)"] = d
    print(f"  {'(b-a) A2 fixed over A1':44s} {d.mean():+.6f} folds {np.round(d, 6)} ({(d > 0).sum()}/4 > 0)")
    GA = Gate(y, a1, E)
    dc, gc, _ = GA.one(cen(j), "(c) cen(j14), g cross-fit, over base + A1")
    dd, _, _ = GA.one(cen(np.random.default_rng(1).standard_normal(len(y))), "(d) Gaussian noise column over base + A1")
    dn, _, _ = Gate(y, base, E).one(cen(np.random.default_rng(2).standard_normal(len(y))), "(d') Gaussian noise column over base")
    fixed["(c)"] = dc; fixed["(d)"] = dd
    res[D] = fixed

    # cohorts
    uimp, hl, dh = Z["uimp"], Z["hl"], Z["dh"]
    ce = lambda v: np.repeat(v.reshape(-1, 10)[:, 0], 10)
    coh = {"all": np.ones(len(y), bool), "new_user": uimp == 0, "empty": hl == 0, "h1_4": (hl >= 1) & (hl <= 4), "delay48": dh >= 48}
    if D == 1:
        coh["delay72"] = dh >= 72
    print(f"\n  cohorts (row AUC / within AUC): base -> +A1 -> +A2")
    for c, mk in coh.items():
        cells = " | ".join(f"{n} {AUC(y[mk], s[mk]):.5f}/{within_auc(s, y, mk):.5f}" for n, s in S.items())
        print(f"  {c:9s} {mk.sum() // 10:6,d} ev: {cells}")

    # delay bins (both splits; far split is the point)
    print(f"\n  delay bins: within AUC (bootstrap SE, 200 event resamples) of base / A1 / A2; n = 1-click events")
    W = {n: ev_within(s, y) for n, s in S.items()}
    hc = W["base"][0]; dhe = dh.reshape(-1, 10)[:, 0]
    Ed = dhe[hc]
    bins = [(lo, hi) for lo, hi in DB if lo < dhe.max()]
    for lo, hi in bins:
        sel = np.flatnonzero((Ed >= lo) & (Ed < hi)); n = len(sel)
        bs = rng.integers(0, n, (200, n))
        cells = []
        for nm in S:
            w = W[nm][1][sel]; cells.append(f"{nm} {w.mean():.4f}±{w[bs].mean(1).std():.4f}")
        g1 = W["A1"][1][sel] - W["base"][1][sel]; g2 = W["A2"][1][sel] - W["base"][1][sel]
        cells.append(f"A1-base {g1.mean():+.5f}±{g1[bs].mean(1).std():.5f}"); cells.append(f"A2-base {g2.mean():+.5f}±{g2[bs].mean(1).std():.5f}")
        print(f"  {lo:3d}-{min(hi, 144):3d} h n {n:6,d}: " + "  ".join(cells))

    # gain (b) by delay: row AUC A2 - base on the bin's rows, bootstrap by event
    print(f"\n  gain (b) = A2 fixed - base by delay group: row AUC diff and within diff, bootstrap SE (200 event resamples)")
    groups = bins + ([(0, 72), (72, 145)] if D == 1 else [(0, 24), (24, 72)])
    for lo, hi in groups:
        evs = np.flatnonzero((dhe >= lo) & (dhe < hi))
        rr = (evs[:, None] * 10 + np.arange(10)).ravel()
        g0 = fast_auc(y[rr], a2[rr]) - fast_auc(y[rr], base[rr]); ga = fast_auc(y[rr], a1[rr]) - fast_auc(y[rr], base[rr])
        bs_g, bs_a = [], []
        for b in range(200):
            e2 = evs[rng.integers(0, len(evs), len(evs))]; r2 = (e2[:, None] * 10 + np.arange(10)).ravel(); yy = y[r2]
            ab = fast_auc(yy, base[r2]); bs_g.append(fast_auc(yy, a2[r2]) - ab); bs_a.append(fast_auc(yy, a1[r2]) - ab)
        sel = np.flatnonzero((Ed >= lo) & (Ed < hi)); g2 = W["A2"][1][sel] - W["base"][1][sel]
        print(f"  {lo:3d}-{min(hi, 144):3d} h ({len(evs):6,d} ev, {len(sel):6,d} 1-click): row (b) {g0:+.5f}±{np.std(bs_g):.5f} "
              f"[z {g0 / np.std(bs_g):+.1f}]  row (a) {ga:+.5f}±{np.std(bs_a):.5f}  within (b) {g2.mean():+.5f}±{g2.std() / np.sqrt(len(sel)):.5f}", flush=True)

print("\n===================== C1 / C4 ratios of the mean gains =====================")
for k in ("(a)", "(b)", "(b-a)", "(c)", "(d)"):
    g1_, g4_ = res[1][k].mean(), res[4][k].mean()
    print(f"  {k:6s} C1 {g1_:+.6f} ({(res[1][k] > 0).sum()}/4)  C4 {g4_:+.6f} ({(res[4][k] > 0).sum()}/4)  ratio C1/C4 {g1_ / g4_:+.2f}")
