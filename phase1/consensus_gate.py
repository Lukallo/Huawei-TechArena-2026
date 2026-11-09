#!/usr/bin/env python3
"""Reframe test (issue #23 pt2): do item vectors averaged across several fits beat a single fit?

Each cached fine-tune at the VAL_DAY=4 cutoff is projected to the 8-dim sphere (centre, top-8 PCs, unit length),
rotated onto a reference fit by orthogonal Procrustes (rows weighted by sqrt of the item's pre-cutoff clicks),
averaged and renormalised. Score = user mean of clicked-item vectors (full log before the cutoff) . candidate.
Within-event AUC on each user's first event in [day 4, day 7), clicked events only.

  python consensus_gate.py
"""
import glob

import numpy as np
from scipy.linalg import orthogonal_procrustes

import pipeline as P

c = P.T0 + 4 * P.DAY
files = sorted(glob.glob(f"{P.DATA}/ft_c{c}_k14_r0.4_c0.35_e*.npz"))
pre = P.L_ts < c
lu, li = P.L_u[pre], P.L_i[pre]
w_item = np.sqrt(np.bincount(li, minlength=P.NI).astype(np.float64))
evs = P.first_events(c, P.T0 + 7 * P.DAY)
o = np.argsort(P.T["r_ev"], kind="stable")
cand = P.T["r_item"][o].reshape(-1, 10)[evs]; y = P.T["r_click"][o].reshape(-1, 10)[evs]
users = P.T["e_user"][evs]; ok = y.sum(1) == 1
cand, y, users = cand[ok], y[ok], users[ok]


def sphere(V):
    Vc = V - V.mean(0)
    Vs = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T
    return Vs / (np.linalg.norm(Vs, axis=1, keepdims=True) + 1e-9)


def within(Vs):
    Q = np.zeros((P.NU, 8)); np.add.at(Q, lu, Vs[li])
    s = np.einsum("ed,ekd->ek", Q[users], Vs[cand])
    sc = s[y == 1][:, None]
    return (((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9)


S = {f.split("_e", 1)[1][:-4]: sphere(np.load(f)["V"]) for f in files}
ref = S["8"]
A = {}
for k, Vs in S.items():
    Rm, _ = orthogonal_procrustes(Vs * w_item[:, None], ref * w_item[:, None])
    A[k] = Vs @ Rm
per = {k: within(v) for k, v in A.items()}
base = per["8"]
print(f"{len(S)} fits; events {len(base):,}")
for k, v in sorted(per.items(), key=lambda kv: -kv[1].mean()):
    print(f"  single e{k:22s} within {v.mean():.4f}")


def avg(keys):
    M = np.mean([A[k] for k in keys], 0)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


rng = np.random.default_rng(0)
groups = {"base seeds 0-3": ["8", "8_seed1", "8_seed2", "8_seed3"],
          "warm0.5 seeds 0-3": ["8_w0.5s1t0", "8_w0.5s1t0_seed1", "8_w0.5s1t0_seed2", "8_w0.5s1t0_seed3"],
          "all fits": list(A)}
for g, keys in groups.items():
    v = within(avg(keys)); best_single = max(per[k].mean() for k in keys)
    d = v - base
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(500)]
    print(f"consensus {g:18s} within {v.mean():.4f}  vs base seed0 {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, "
          f"{np.percentile(bs, 97.5):+.4f}]  vs best member {v.mean() - best_single:+.4f}")
