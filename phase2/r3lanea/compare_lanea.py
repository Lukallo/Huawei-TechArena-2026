#!/usr/bin/env python3
"""Paired comparison of two eval_lanea.py outputs (same test slates): accuracy and log-loss, user-bootstrap SE,
user halves md5(user_id) % 2.   python compare_lanea.py DATA_DIR A.npz B.npz   (reports A - B)"""
import glob
import hashlib
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import polars as pl

d, fa, fb_ = sys.argv[1:4]
A, B = np.load(fa), np.load(fb_)
assert np.array_equal(A["U"], B["U"]), "different test slates"
users = pl.concat([pl.read_parquet(f, columns=["user_id"]) for f in
                   sorted(glob.glob(f"{d}/feedback_long.part*of4.parquet"))])["user_id"].unique().sort().to_list()
half = np.array([int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in users])
U = A["U"]
uu, inv = np.unique(U, return_inverse=True)
Wb = np.random.default_rng(0).multinomial(len(uu), np.ones(len(uu)) / len(uu), size=1000)
print(f"A {fa}: acc {A['acc'].mean():.4f} ll {A['ll'].mean():.4f} | B {fb_}: acc {B['acc'].mean():.4f} ll {B['ll'].mean():.4f}")
print(f"identical scores: {np.allclose(A['L'], B['L'])}")
for name, j in (("accuracy (pts)", "acc"), ("log-loss", "ll")):
    out = []
    for s, m in (("all", np.ones(len(U), bool)), ("half0", half[U] == 0), ("half1", half[U] == 1)):
        dd = (A[j] - B[j]) * (100 if j == "acc" else 1)
        x = np.bincount(inv[m], weights=dd[m], minlength=len(uu)); n = np.bincount(inv[m], minlength=len(uu))
        bt = (Wb @ x) / np.maximum(Wb @ n, 1)
        e, se = dd[m].mean(), bt.std()
        out.append(f"{s} {e:+.4f} ± {se:.4f} (z {e / se if se else 0:+.1f})")
    print(f"  A - B {name}: " + " | ".join(out))
