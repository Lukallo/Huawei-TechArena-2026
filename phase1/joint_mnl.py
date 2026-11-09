#!/usr/bin/env python3
"""End-to-end fit of the reconstructed generator: users and items as unit vectors on the 8-sphere,
P(j | slate) = softmax over [beta*u.v_j + gamma*repeat_j  for the 10 candidates,  c0 + c_u (no click)].

All parameters are estimated jointly by gradient descent on the exact slate likelihood of every logged event before
the cutoff, warm-started from the pipeline's sphere item vectors and skip-aware user directions, with a prior that keeps
each user near their warm start (so sparse users cannot overfit). Validation = each user's first event on the target day.

  python joint_mnl.py val           # cutoff day 6, report global / within-event / has-click AUC per epoch
"""
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

torch.set_num_threads(14); torch.manual_seed(0)
F32 = np.float32; DAY, T0 = 86400, 1737331200
VAL_DAY = int(os.environ.get("VAL_DAY", 6)); c = T0 + VAL_DAY * DAY
LAM_U = float(os.environ.get("LAM_U", 2.0)); LAM_C = float(os.environ.get("LAM_C", 2.0)); EPOCHS = int(os.environ.get("EPOCHS", 12))
LR = float(os.environ.get("LR", 0.01)); LAM_V = float(os.environ.get("LAM_V", 0.0))
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz")); NU, NI = 54456, 50000
T["r_ts"] = T["e_ts"][T["r_ev"]]

# ---- warm start: sphere item vectors (k14 fine-tuned, centred, top-8, unit) and skip-aware user directions
z = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8.npz"); Vf = z["V"]; Vc = Vf - Vf.mean(0)
W = np.linalg.svd(Vc, full_matrices=False)[2][:8]; Vs = Vc @ W.T; Vs = (Vs / np.linalg.norm(Vs, axis=1, keepdims=True)).astype(F32)
hu = np.concatenate([T["e_user"][np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"]))],
                     E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]])
hi = np.concatenate([T["h_item"], E["h_item"]]); hts = np.concatenate([T["h_ts"], E["h_ts"]])
key = np.unique((hu.astype(np.int64) * NI + hi) * 2**21 + (hts - hts.min()) // 60)
lu = ((key // 2**21) // NI).astype(np.int64); li = ((key // 2**21) % NI).astype(np.int64); lt = (key % 2**21) * 60 + hts.min()
k = lt < c; lu, li = lu[k], li[k]
Qa = np.zeros((NU, 8), F32); np.add.at(Qa, lu, Vs[li])
ms = (T["r_ts"] < c) & (T["r_click"] == 0); ns = np.bincount(T["r_user"][ms], minlength=NU)[:, None]
Qb = np.zeros((NU, 8), F32); np.add.at(Qb, T["r_user"][ms], Vs[T["r_item"][ms]])
U0 = Qa / np.maximum(np.bincount(lu, minlength=NU)[:, None], 1) - 0.05 * Qb / np.maximum(ns, 1)
nrm = np.linalg.norm(U0, axis=1, keepdims=True); rnd = np.random.default_rng(0).standard_normal((NU, 8)).astype(F32)
U0 = np.where(nrm > 1e-6, U0 / np.maximum(nrm, 1e-9), rnd / np.linalg.norm(rnd, axis=1, keepdims=True)).astype(F32)

# ---- logged events: candidates, outcome (0..9 clicked, 10 = no click), repeat flags from each event's history
o = np.argsort(T["r_ev"], kind="stable"); C_all = T["r_item"][o].reshape(-1, 10); Y_all = T["r_click"][o].reshape(-1, 10)
hk = np.unique(np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"])).astype(np.int64) * NI + T["h_item"])
def rep_flags(evs):
    q = evs[:, None].astype(np.int64) * NI + C_all[evs]; p = np.clip(np.searchsorted(hk, q), 0, len(hk) - 1)
    return (hk[p] == q).astype(F32)
def outcome(evs):
    y = Y_all[evs]; return np.where(y.max(1) == 1, y.argmax(1), 10)
tr = np.where(T["e_ts"] < c)[0]
m6 = np.where((T["e_ts"] >= c) & (T["e_ts"] < c + DAY))[0]; _, f = np.unique(T["e_user"][m6], return_index=True); va = np.sort(m6[f])
t_tr = [torch.from_numpy(a) for a in (T["e_user"][tr].astype(np.int64), C_all[tr].astype(np.int64), rep_flags(tr), outcome(tr))]
t_va = [torch.from_numpy(a) for a in (T["e_user"][va].astype(np.int64), C_all[va].astype(np.int64), rep_flags(va))]
yva = Y_all[va]; has = yva.max(1) == 1
print(f"training events {len(tr):,}  validation events {len(va):,}", flush=True)

U = torch.nn.Parameter(torch.from_numpy(U0.copy())); V = torch.nn.Parameter(torch.from_numpy(Vs.copy()))
U0t = torch.from_numpy(U0); V0t = torch.from_numpy(Vs.copy())
nimp_i = torch.from_numpy(np.maximum(np.bincount(C_all[tr].ravel(), minlength=NI), 1).astype(F32))
log_beta = torch.nn.Parameter(torch.tensor([np.log(6.0)])); gamma = torch.nn.Parameter(torch.tensor([0.3]))
c0 = torch.nn.Parameter(torch.tensor([3.0])); cu = torch.nn.Parameter(torch.zeros(NU))
opt = torch.optim.Adam([U, V, log_beta, gamma, c0, cu], lr=LR)
nev_u = torch.from_numpy(np.maximum(np.bincount(T["e_user"][tr], minlength=NU), 1).astype(F32))

def logits(ub, C, R):
    u = torch.nn.functional.normalize(U[ub], dim=1); v = torch.nn.functional.normalize(V[C], dim=2)
    zc = torch.exp(log_beta) * torch.einsum("bd,bkd->bk", u, v) + gamma * R
    return torch.cat([zc, (c0 + cu[ub])[:, None]], 1)

def evaluate():
    with torch.no_grad():
        L = logits(*t_va); P = torch.softmax(L, 1)[:, :10].numpy()
    r = P.argsort(1).argsort(1); within = (r[has][yva[has] == 1]).mean() / 9
    return roc_auc_score(yva.ravel(), P.ravel()), within, roc_auc_score(has, P.sum(1))

g, w, hc = evaluate(); print(f"warm start: global {g:.4f}  within {w:.4f}  has-click {hc:.4f}", flush=True)
n = len(tr); bs = 8192
for ep in range(EPOCHS):
    t0 = time.time(); perm = torch.randperm(n); tot = 0.0
    for s in range(0, n, bs):
        idx = perm[s:s + bs]; ub = t_tr[0][idx]
        L = logits(ub, t_tr[1][idx], t_tr[2][idx])
        nll = torch.nn.functional.cross_entropy(L, t_tr[3][idx], reduction="sum")
        # priors, scaled per event so each user's prior counts once per epoch
        un = torch.nn.functional.normalize(U[ub], dim=1)
        prior = (LAM_U * (1 - (un * U0t[ub]).sum(1)) / nev_u[ub]).sum() + (LAM_C * cu[ub] ** 2 / nev_u[ub]).sum()
        if LAM_V > 0:
            Cb = t_tr[1][idx]; vn = torch.nn.functional.normalize(V[Cb], dim=2)
            prior = prior + (LAM_V * (1 - (vn * V0t[Cb]).sum(2)) / nimp_i[Cb]).sum()
        loss = (nll + prior) / len(idx)
        opt.zero_grad(); loss.backward(); opt.step(); tot += nll.item()
    g, w, hc = evaluate()
    print(f"epoch {ep+1}: train nll {tot/n:.4f}  beta {float(torch.exp(log_beta)):.2f} gamma {float(gamma):.3f} c0 {float(c0):.2f}  | val global {g:.4f}  within {w:.4f}  has-click {hc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
