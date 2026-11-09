#!/usr/bin/env python3
"""box1 regression-calibration lane, step 0 diagnostic (Marsellus 18:19; research_papers/S_mnl_item_fit_regression_calibration_noisy_user_vectors.md).
On the SHIPPED K24 C4 sphfit vectors (box/work/k24/sphfit_c1737676800_k24_lw.npy), for every logged training event before C4 that has a click
(sphfit's ev_loss rows): ||q_e|| with sphfit's own user() (LOO mean of the user's clicks before c, minus alpha * ns/(ns+50) * LOO mean skipped),
by the LOO click count n = ncl[u] - 1, versus the Bayes effective length A_8(||kappa mu||), kappa mu = beta (sum clicked v - w sum skipped v), LOO,
beta 4.6, w 0.1 (paper's constants). Also the share of training events per bucket. Label use: training events before C4 only (the item-fit data)."""
import os, sys
import numpy as np
from scipy.special import ive
sys.argv = sys.argv[:1]; os.environ.setdefault("K_SVD", "24"); sys.path.insert(0, os.getcwd())
import pipeline as P
c = int(P.T0 + 4 * P.DAY); NU, NI, T = P.NU, P.NI, P.T
V = np.load(os.environ.get("VFILE", "box/work/k24/sphfit_c1737676800_k24_lw.npy")).astype(np.float64); D = V.shape[1]
ALPHA = float(os.environ.get("ALPHA", 0.8))
pre = P.L_ts < c; cu, ci = P.L_u[pre].astype(np.int64), P.L_i[pre].astype(np.int64)
ncl = np.bincount(cu, minlength=NU).astype(float)
o = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o].reshape(-1, 10).astype(np.int64); yev = T["r_click"][o].reshape(-1, 10)
eu = T["e_user"].astype(np.int64); pre_ev = np.flatnonzero(T["e_ts"] < c)
skm = yev[pre_ev] == 0; su = np.repeat(eu[pre_ev], 10).reshape(-1, 10)[skm]; si = cand[pre_ev][skm]; nsk = np.bincount(su, minlength=NU).astype(float)
Q = np.zeros((NU, D)); np.add.at(Q, cu, V[ci]); S = np.zeros((NU, D)); np.add.at(S, su, V[si])
has = yev[pre_ev].max(1) > 0; ev = pre_ev[has]; u = eu[ev]; cp = yev[ev].argmax(1); own = cand[ev, cp]
skv = (V[cand[ev]] * (yev[ev] == 0)[..., None]).sum(1); nown = (yev[ev] == 0).sum(1)
n = ncl[u] - 1; ns = nsk[u] - nown
qc = (Q[u] - V[own]) / np.maximum(n, 1)[:, None]; qs = (S[u] - skv) / np.maximum(ns, 1)[:, None]
q = qc - ALPHA * (ns / (ns + 50))[:, None] * qs; nq = np.linalg.norm(q, axis=1)
km = 4.6 * ((Q[u] - V[own]) - 0.1 * (S[u] - skv)); k = np.linalg.norm(km, axis=1)
A8 = np.where(k > 1e-9, ive(4, k) / np.maximum(ive(3, k), 1e-300), 0.0)
B = [(0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 1e9)]
print(f"V {os.environ.get('VFILE', 'shipped K24 C4')}, alpha {ALPHA}; events with a click before C4: {len(ev):,}")
print(f"{'LOO n':>8s} {'events':>9s} {'share':>6s} {'|q_e| mean':>10s} {'p10':>6s} {'p90':>6s} | {'A8 mean':>8s} | ratio A8/|q|")
for a, b in B:
    m = (n >= a) & (n <= b)
    if m.sum() == 0: continue
    lab = f"{a}" if a == b else (f"{a}-{int(b)}" if b < 1e8 else f"{a}+")
    print(f"{lab:>8s} {m.sum():9,d} {m.mean():6.3f} {nq[m].mean():10.3f} {np.percentile(nq[m], 10):6.3f} {np.percentile(nq[m], 90):6.3f} | {A8[m].mean():8.3f} | {A8[m].mean() / nq[m].mean():.2f}")
w, t_ = (n >= 21), (n >= 1) & (n <= 2)
print(f"warm(21+) : thin(1-2) effective covariate length -- sphfit {nq[w].mean() / nq[t_].mean():.2f}, Bayes {A8[w].mean() / A8[t_].mean():.2f}"
      f" -> relative mis-weighting of thin events {(A8[w].mean() / A8[t_].mean()) / (nq[w].mean() / nq[t_].mean()):.2f}x")
