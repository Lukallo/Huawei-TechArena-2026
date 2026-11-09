#!/usr/bin/env python3
"""Build the cached fine-tuned item vectors data/ft_c{c}_k{K_SVD}_r{SVD_ROW}_c{SVD_COL}_e{FT_EPOCHS}.npz
for one cutoff day, exactly as pipeline.build() would (same SVD init, then pipeline.get_ft).

  python build_ft.py 6               # c = day 6, K_SVD=12 (the file slate_exp.py loads)
  K_SVD=14 python build_ft.py 4      # c = day 4, the eval-like split's validation cutoff
"""
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

day = float(sys.argv[1]) if len(sys.argv) > 1 else 6
sys.argv = sys.argv[:1]
import pipeline as P  # noqa: E402

c = int(P.T0 + day * P.DAY)
k = np.searchsorted(P.L_ts, c)
lk, lc, _ = P.count_keys(P.L_u[:k].astype(np.int64) * P.NI + P.L_i[:k])
X = sp.csr_matrix((np.ones(len(lk), P.F32) + np.log(lc), ((lk // P.NI), (lk % P.NI))), shape=(P.NU, P.NI))
rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), P.SVD_ROW)) @ X
cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), P.SVD_COL))
_, s_, Vt_ = svds(X.astype(np.float64), k=P.K_SVD, random_state=0)
Ve = (Vt_.T * np.sqrt(s_)).astype(P.F32)
Vn = Ve / (np.linalg.norm(Ve, axis=1, keepdims=True) + 1e-9)
V, b = P.get_ft(c, Vn)
P.log(f"ft vectors for c=day{day:g}: {V.shape} -> {P.DATA}/ft_c{c}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}.npz")
