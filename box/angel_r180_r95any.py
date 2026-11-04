#!/usr/bin/env python3
"""R180 Arm B 'r95any' (angel, pre-registered 16:0x UTC 4 Nov): EVENT-level P(any click) under the shipped r95 11-way model.
Input: one or more per-seed r95 probability files (box5_r95clogit_s<k>_<side>.npy: p_j = exp(f_j) / (1 + sum_k exp(f_k)), rows in
10-row event runs, pool order on val / eval.npz order on final / box5_d6_rows order on d6). The file must be probabilities, NOT a
rank bag (asserted: values in (0, 1), event sums < 1). Column = probit(sum_j mean_seeds p_j) repeated on the event's 10 rows, then
standardised with the VAL column's mean / sd (REF from MODE=val's print, or computed inline when VAL=<val files> is given).
P5's existing 'r95 m' term is the event MEAN of the std-probit-RANK of p; P(any) = sum of p is a different aggregate of the same model.
  P="box/work/box5_r95/box5_r95clogit_s0_va.npy,box/work/box5_r95/box5_r95clogit_s1_va.npy" OUT=... python box/angel_r180_r95any.py
  (other sides) P=<ev or d6 p files> VAL=<the val p files> OUT=... python box/angel_r180_r95any.py
"""
import os
import numpy as np
from scipy.stats import norm

def pany(paths):
    P = np.mean([np.load(p).astype(np.float64).ravel() for p in paths], axis=0); assert len(P) % 10 == 0
    assert P.min() > 0 and P.max() < 1, "not probabilities (a rank bag?)"
    S = P.reshape(-1, 10).sum(1); assert S.max() < 1 + 1e-6, f"event probability sums exceed 1 (max {S.max():.4f}): not an 11-way p file"
    return norm.ppf(np.clip(S, 1e-6, 1 - 1e-6))

z = pany(os.environ["P"].split(","))
ref = pany(os.environ["VAL"].split(",")) if os.environ.get("VAL") else z
mu, sd = ref.mean(), ref.std(); print(f"P(any) probit: this side mean {z.mean():+.4f} sd {z.std():.4f}; VAL constants mu {mu:+.4f} sd {sd:.4f}")
col = np.repeat(((z - mu) / sd).astype(np.float32), 10)
out = os.environ.get("OUT", "box/work/angel/r180_r95any.npy"); os.makedirs(os.path.dirname(out) or ".", exist_ok=True); np.save(out, col)
print(f"{len(col):,} rows -> {out}")
