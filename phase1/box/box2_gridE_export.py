#!/usr/bin/env python3
"""box2 GRID E export: a confirmed event-level offset column, both sides, identical transform.
z = std probit(rank(feature)) over that side's events, OLS-residualised on that side's event means of P5's offsets (fm_f24, R102,
r95 m, W6b; label-free), re-standardised; row column = the event value on all its rows.
val -> pool va_rowidx order; eval -> data/eval.npz row order (event of row = eval r_ev).  Feature 'a*b' = product of two z's.
usage: python box/box2_gridE_export.py <feature> <outname>  -> box/work/gridE/<outname>_{va,ev}.npy
"""
import sys
import numpy as np
from scipy.stats import norm, rankdata
feat, out = sys.argv[1], sys.argv[2]; C = "/home/dcvetkovic/work/perftest/combo_in"; W = "box/work/gridE"
zs = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))
L = lambda p: np.load(p).astype(np.float64).ravel()
er = np.load("data/eval.npz")["r_ev"].astype(np.int64); nEv = er.max() + 1
emean_va = lambda v: v.reshape(-1, 10).mean(1)
emean_ev = lambda v: np.bincount(er, weights=v, minlength=nEv) / np.bincount(er, minlength=nEv)
SIDES = {"va": (np.load(f"{W}/feats_val.npz"), [L(f"{C}/fm_f24_va.npy"), L("box/work/r102/r102_va.npy"), L("box/work/r95m_va.npy"), L(f"{C}/wolf_w6b_va.npy")], emean_va),
         "ev": (np.load(f"{W}/feats_eval.npz"), [L(f"{C}/fm_f24_ev.npy"), L("box/work/r102/r102_ev.npy"), L("box/work/r95m_ev.npy"), L(f"{C}/wolf_w6b_ev.npy")], emean_ev)}
for side, (Fz, offs, em) in SIDES.items():
    names = [str(n) for n in Fz["names"]]; F = Fz["F"]
    col = lambda n: zs(F[:, names.index(n)])
    z = np.prod([col(p) for p in feat.split("*")], 0) if "*" in feat else col(feat)
    z = (z - z.mean()) / z.std()
    EM = np.column_stack([em(v) for v in offs]); EM = (EM - EM.mean(0)) / EM.std(0); Q = np.column_stack([np.ones(len(z)), EM])
    r = z - Q @ np.linalg.lstsq(Q, z, rcond=None)[0]; r = r / r.std()
    rows = np.repeat(r, 10) if side == "va" else r[er]
    np.save(f"{W}/{out}_{side}.npy", rows.astype(np.float64))
    print(f"{side}: {len(rows):,} rows; corr with offsets' event means {np.round([np.corrcoef(z, EM[:, j])[0, 1] for j in range(4)], 3).tolist()}")
