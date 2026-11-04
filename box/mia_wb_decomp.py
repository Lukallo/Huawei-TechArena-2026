#!/usr/bin/env python3
"""mia: WITHIN vs BETWEEN-event decomposition of a candidate's increment over a base (diagnosis after P9's public −0.000039,
Marsellus 08:00). Read-only.

  python box/mia_wb_decomp.py --base-va <P5_va.npy> --cand-va <P9_va.npy> [--comp NAME=va.npy ...]
         [--base-ev <P5 ev .csv|.npy> --cand-ev <P9 ev .csv|.npy>]   [--d6-y box5_d6_y.npy --d6-base ... --d6-cand ...]

Scores are put on one scale, probit(rank) of each file. inc = cand − base, split per event into
  B = event mean of inc (shifts the whole slate: changes only BETWEEN-event order)
  W = inc − B           (re-ranks inside the slate: changes only WITHIN-event order).
On VAL (labels):
  AUC(base), AUC(base + W), AUC(base + B), AUC(base + W + B) = AUC(cand);
  plus the within-event AUC (mean over events with a click and a non-click) and the event-level AUC (any-click vs the event mean);
  so the candidate's val gain splits into a within part and a between part (not additive in AUC; all four are printed).
Per --comp column (va, any scale): the share of its variance that is between-event (event-mean var / total var).
On EV (no labels): sd of W and B, their per-eval-day sd if eval.npz is present, and corr(B_ev, B_va-matched stats).
Event grouping: va rows are the pool's 10-row runs (va_rowidx order); ev rows are grouped by eval.npz r_ev (CSV realigned by rowid).
"""
import argparse
import csv
import os

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC

ap = argparse.ArgumentParser()
ap.add_argument("--base-va", required=True); ap.add_argument("--cand-va", required=True); ap.add_argument("--comp", action="append", default=[])
ap.add_argument("--base-ev"); ap.add_argument("--cand-ev"); ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--eval", default="data/eval.npz")
ap.add_argument("--d6-y"); ap.add_argument("--d6-base"); ap.add_argument("--d6-cand")
a = ap.parse_args()
pr = lambda x: ndtri(rankdata(np.asarray(x, np.float64).ravel()) / (len(x) + 1))


def wb(inc, ev):
    _, inv = np.unique(ev, return_inverse=True); m = (np.bincount(inv, inc) / np.bincount(inv))[inv]
    return inc - m, m


def within_auc(s, y, ev):
    o = np.argsort(ev, kind="stable"); s, y, ev = s[o], y[o], ev[o]; cuts = np.flatnonzero(np.diff(ev)) + 1
    v = [AUC(yy, ss) for ss, yy in zip(np.split(s, cuts), np.split(y, cuts)) if 0 < yy.sum() < len(yy)]
    return float(np.mean(v)), len(v)


def event_auc(s, y, ev):
    _, inv = np.unique(ev, return_inverse=True); ms = np.bincount(inv, s) / np.bincount(inv); hy = np.bincount(inv, y) > 0
    return float(AUC(hy, ms))


def report(lab, y, base, cand, ev):
    b, c = pr(base), pr(cand); inc = c - b; W, B = wb(inc, ev)
    print(f"\n== {lab}: {len(y):,} rows, {len(np.unique(ev)):,} events ==")
    print(f"  increment sd {inc.std():.5f} = within sd {W.std():.5f} + between sd {B.std():.5f} (between share of var {B.var() / inc.var():.3f})")
    for nm, s in (("base", b), ("base + W (within only)", b + W), ("base + B (between only)", b + B), ("cand = base + W + B", b + W + B)):
        wa, ne = within_auc(s, y, ev)
        print(f"  {nm:26s} global AUC {AUC(y, s):.6f} (Δ {AUC(y, s) - AUC(y, b):+.6f}) | within-event AUC {wa:.5f} | event any-click AUC {event_auc(s, y, ev):.5f}")


Z = np.load(a.pool); y = Z["y_va"].astype(int); N = len(y); evv = np.repeat(np.arange(N // 10), 10)
bva, cva = np.load(a.base_va).ravel(), np.load(a.cand_va).ravel(); assert len(bva) == len(cva) == N
report("VAL", y, bva, cva, evv)
for s in a.comp:
    nm, f = s.split("="); x = np.load(f).astype(np.float64).ravel(); assert len(x) == N, nm
    Wx, Bx = wb(x - x.mean(), evv); print(f"  comp {nm:28s} between-event share of var {Bx.var() / max(x.var(), 1e-300):.3f}")

if a.d6_y and a.d6_base and a.d6_cand:
    y6 = np.load(a.d6_y).astype(int); ev6 = np.repeat(np.arange(len(y6) // 10), 10)
    report("DAY 6", y6, np.load(a.d6_base).ravel(), np.load(a.d6_cand).ravel(), ev6)

if a.base_ev and a.cand_ev and os.path.exists(a.eval):
    E = np.load(a.eval); RID = E["r_rowid"].astype(str); er = E["r_ev"].astype(np.int64)

    def load_ev(p):
        if not p.endswith(".csv"):
            return np.load(p).astype(np.float64).ravel()
        with open(p, newline="", encoding="utf-8") as f:
            f.readline(); d = {r[0]: float(r[1]) for r in csv.reader(f)}
        return np.array([d[r] for r in RID])
    be, ce = pr(load_ev(a.base_ev)), pr(load_ev(a.cand_ev)); inc = ce - be; W, B = wb(inc, er)
    print(f"\n== EVAL (no labels): increment sd {inc.std():.5f}, within sd {W.std():.5f}, between sd {B.std():.5f} (between share {B.var() / inc.var():.3f})")
    if "e_ts" in E.files:
        day = ((E["e_ts"][er] - 1737936000) // 86400).clip(0, 6)
        print("  per eval day (0-6): between-part mean / sd: " + "  ".join(f"d{d} {B[day == d].mean():+.4f}/{B[day == d].std():.4f}" for d in range(7)))
print("\nRead: if the candidate's val gain is mostly from B (between-event), its transfer depends on the eval event mix (time-of-day, delay, "
      "user evidence) matching val's; a within-only variant (base + W) is the transfer-robust half.")
