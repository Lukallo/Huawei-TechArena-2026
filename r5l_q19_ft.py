#!/usr/bin/env python3
"""Q19: build the warm fine-tune (pipeline.get_ft) at one cutoff without the full feature build.
Same SVD start vectors as pipeline.build (click log before c), same cache path, so pipeline.py reuses the file.

  VAL_DAY=4 K_SVD=14 WARM=1 WARM_W=0.5 WARM_EXPO=1 WARM_KAPPA=0 [FT_SEED=1] python r5l_q19_ft.py
"""
import os

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

import pipeline as P

c = P.T0 + int(os.environ.get("VAL_DAY", 4)) * P.DAY
k = np.searchsorted(P.L_ts, c)
lu_, li_ = P.L_u[:k], P.L_i[:k]
lk, lc, _ = P.count_keys(lu_.astype(np.int64) * P.NI + li_)
X = sp.csr_matrix((np.ones(len(lk), P.F32) + np.log(lc), ((lk // P.NI), (lk % P.NI))), shape=(P.NU, P.NI))
rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), P.SVD_ROW)) @ X
cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), P.SVD_COL))
U_, s_, Vt_ = svds(X.astype(np.float64), k=P.K_SVD, random_state=0)
Ve = (Vt_.T * np.sqrt(s_)).astype(P.F32)
Vn = Ve / (np.linalg.norm(Ve, axis=1, keepdims=True) + 1e-9)
if os.environ.get("CHECK"):  # rebuild the cached production file in memory and compare (start vectors, sampler)
    P._ALLH, _, _ = P.padded_hist(P.T, np.arange(len(P.T["e_ts"])))
    T = P.T; o = np.argsort(T["r_ev"], kind="stable")
    ie = T["r_item"][o].reshape(-1, 10); ye = T["r_click"][o].reshape(-1, 10)
    tr = np.where((T["e_ts"] < c) & (ye.max(1) == 1))[0]
    Cw, Hw = P.warm_events(c, seed=P.FT_SEED)
    cand = np.concatenate([ie[tr], Cw]); Hev = np.concatenate([P._ALLH[tr], Hw])
    cpos = np.concatenate([ye[tr].argmax(1), np.zeros(len(Cw), int)])
    wt = np.r_[np.ones(len(tr), P.F32), np.full(len(Cw), P.WARM_W / P.WARM_S, P.F32)]
    V2, b2 = P.finetune(Vn, cand, cpos, Hev, epochs=P.FT_EPOCHS, log=P.log, wt=wt, seed=P.FT_SEED)
    V, b = P.get_ft(c, Vn)
    print(f"CHECK max |V - cached| {np.abs(V2 - V).max():.2e}, max |b - cached| {np.abs(b2 - b).max():.2e}", flush=True)
    raise SystemExit
V, b = P.get_ft(c, Vn)
P.log(f"fine-tune ready at day {(c - P.T0) / P.DAY:g}: {V.shape}")
