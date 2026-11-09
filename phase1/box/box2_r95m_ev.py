#!/usr/bin/env python3
"""box2: R95 event-mean offset column, eval side, exactly as box4_r98b_offsets.py (box4 22:51): z = std probit(rank(c)) over ALL
529,390 eval rows, m = mean of z over each eval event's rows (eval.npz r_ev); written in eval.npz r_rowid order (Rev must be arange)."""
import numpy as np
from scipy.stats import norm, rankdata
C = "/home/dcvetkovic/work/perftest/combo_in"
c = np.load(f"{C}/box5_r95clogit_ev.npy").astype(np.float64).ravel(); rv = np.load(f"{C}/box5_r95clogit_Rev.npy")
E = np.load("data/eval.npz"); n = len(E["r_rowid"])
assert len(c) == len(rv) == n and np.isfinite(c).all()
x = np.empty(n); x[rv] = c                                     # to eval.npz row order (rv = arange expected; handled generally)
q = norm.ppf(rankdata(x) / (n + 1)); z = (q - q.mean()) / q.std()
ev = E["r_ev"].astype(np.int64); s = np.bincount(ev, weights=z); k = np.bincount(ev)
m = (s / np.maximum(k, 1))[ev]
np.save("box/work/r95m_ev.npy", m.astype(np.float64))
va = np.load("box/work/r95m_va.npy")
print(f"r95m ev saved: rows {n:,}, events {int((k > 0).sum()):,}, rows/event {np.unique(k[k > 0]).tolist()}; sd ev {m.std():.4f} vs va {va.std():.4f}; Rev==arange {bool((rv == np.arange(n)).all())}")
