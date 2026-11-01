#!/usr/bin/env python3
"""Q34 / Q36 column gate: taste columns from r6b_q3436_sph.py (data/q3436/cols_<tag>.npz) as residual columns over the
tsfx24g bag (r6b_gate, init = probit(rank(bag)), round-12 fix). Per tag: sph (skip-Rocchio q.v), its slate _dmax and
_rk, and sph_ns (no-skip). The ctl tag (production start, same code) is the matched control arm.
  TAGS=prod_ww0.5_wo0,w1_ww1.0_wo0,w1_ww1.0_wo1,avg4_ww0.5_wo0 python r6b_q3436_gate.py
"""
import os

import numpy as np
from scipy.stats import norm, rankdata

from r6b_gate import gate, load_base

F32 = np.float32
tags = os.environ.get("TAGS", "prod_ww0.5_wo0,w1_ww1.0_wo0,w1_ww1.0_wo1,avg4_ww0.5_wo0").split(",")
B = load_base()
p = np.load(os.environ.get("BAG", "data/pt2tsx24g_pva_bag.npy")).astype(np.float64)
B["z0"] = norm.ppf((rankdata(p) - 0.5) / len(p))
rk10 = lambda x: np.argsort(np.argsort(x.reshape(-1, 10), 1), 1).ravel().astype(F32)
dmax = lambda x: (x.reshape(-1, 10) - x.reshape(-1, 10).max(1, keepdims=True)).ravel().astype(F32)
arms = {}
for t in tags:
    C = np.load(f"data/q3436/cols_{t}.npz"); s = C["sph"].astype(F32)
    arms[t] = {f"{t}_sph": s, f"{t}_dmax": dmax(s), f"{t}_rk": rk10(s), f"{t}_ns": C["sph_ns"].astype(F32)}
gate(arms, os.environ.get("GTAG", "q3436"), B=B)
print("Q3436 GATE done", flush=True)
