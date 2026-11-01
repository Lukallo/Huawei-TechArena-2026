#!/usr/bin/env python3
"""Q45 step 0, lineage 3: Mult-DAE (denoising autoencoder with a multinomial likelihood, Liang et al. 2018) over each
user's pre-cutoff click set, with the pre-cutoff impression set (exposure) as a second input channel.
No SVD / ft / sph vectors, no GBDT columns; item representations are learned from scratch by the AE.

Leak: inputs and targets are clicks and impressions with time < VAL cutoff (history entries with h_ts < c and logged
clicks/rows of events before c). Val labels never enter the AE. Scoring: the AE logit of each val candidate.
Standalone global AUC: an 8-parameter MNL with a no-click option (AE logit, repeat counts, user click rate, history
length) fitted on val, 2-fold cross-fitted by event (an honest standalone number; few parameters).
  SEED=0 TAG=q45dae python r6b_q45_dae.py   -> data/pt2tsx24e_{TAG}_va_seed{SEED}.npy
"""
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

torch.set_num_threads(int(os.environ.get("N_THREADS", 6)))
SEED = int(os.environ.get("SEED", 0)); torch.manual_seed(2000 + SEED); rng = np.random.default_rng(2000 + SEED)
TAG = os.environ.get("TAG", "q45dae"); D = int(os.environ.get("D", 128)); EPOCHS = int(os.environ.get("EPOCHS", 40))
EXPO = os.environ.get("EXPO", "1") == "1"; PDROP = float(os.environ.get("PDROP", 0.5))
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
CUT = T0 + int(os.environ.get("VAL_DAY", 4)) * DAY
T = np.load("data/train.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_ts, e_user, h_off, h_item, h_ts = (T[k] for k in ("e_ts", "e_user", "h_off", "h_item", "h_ts"))
r_ts = e_ts[r_ev]; hl = np.diff(h_off)
ev_of_h = np.repeat(np.arange(len(e_ts)), hl)
mh = h_ts < CUT; mr = r_ts < CUT; mc = mr & (r_click == 1)
X = sp.csr_matrix((np.ones(mh.sum() + mc.sum(), np.float32),
                   (np.r_[e_user[ev_of_h[mh]], r_user[mc]], np.r_[h_item[mh], r_item[mc]])), shape=(NU, NI))
X.data[:] = 1
M = sp.csr_matrix((np.ones(mr.sum(), np.float32), (r_user[mr], r_item[mr])), shape=(NU, NI)); M.data[:] = 1
M = M - M.multiply(X); M.eliminate_zeros()            # shown and never clicked
print(f"click set nnz {X.nnz:,}, shown-only nnz {M.nnz:,}", flush=True)
users = np.where(np.diff(X.indptr) > 0)[0]


def bag(A, us):
    sub = A[us]; return (torch.from_numpy(sub.indices.astype(np.int64)), torch.from_numpy(sub.indptr[:-1].astype(np.int64)),
                         torch.from_numpy(np.diff(sub.indptr).astype(np.float32)))


class DAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.ec = nn.EmbeddingBag(NI, D, mode="sum"); self.em = nn.EmbeddingBag(NI, D, mode="sum")
        for e in (self.ec, self.em):
            nn.init.normal_(e.weight, std=0.02)
        self.h = nn.Sequential(nn.Tanh(), nn.Linear(D, D), nn.Tanh())
        self.out = nn.Linear(D, NI)

    def user(self, ci, co, cn, mi, mo, mn):
        z = self.ec(ci, co) / cn.clamp(min=1).sqrt()[:, None]
        if EXPO:
            z = z + self.em(mi, mo) / mn.clamp(min=1).sqrt()[:, None]
        return self.h(z)

    def forward(self, *a):
        return self.out(self.user(*a))


def dropped(A, us, p):
    sub = A[us].tocoo(); keep = rng.random(sub.nnz) >= p
    return sp.csr_matrix((sub.data[keep], (sub.row[keep], sub.col[keep])), shape=(len(us), NI))


m = DAE(); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=0)
BS = 512
for ep in range(EPOCHS):
    m.train(); perm = rng.permutation(users); tot = 0.0; t1 = time.time()
    for s0 in range(0, len(perm), BS):
        us = perm[s0:s0 + BS]
        xin = dropped(X, us, PDROP); min_ = dropped(M, us, PDROP)
        lo = m(*bag(xin, np.arange(len(us))), *bag(min_, np.arange(len(us))))
        tgt = X[us]; ti = torch.from_numpy(tgt.indices.astype(np.int64)); tr_ = torch.from_numpy(np.repeat(np.arange(len(us)), np.diff(tgt.indptr)))
        logp = torch.log_softmax(lo, 1)
        loss = -(logp[tr_, ti]).sum() / len(us)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(us)
    if ep % 5 == 4 or ep == EPOCHS - 1:
        print(f"epoch {ep + 1}/{EPOCHS} loss {tot / len(users):.3f} ({time.time() - t1:.0f}s)", flush=True)

# ---- score val rows
Rva = np.load("data/pt2tsx24e_Rva.npy"); y = r_click[Rva]
assert (y == np.load("data/pt2tsx24e_yva.npy")).all()
vu = r_user[Rva].reshape(-1, 10)[:, 0]; cand = r_item[Rva].reshape(-1, 10)
m.eval(); S = np.zeros((len(vu), 10), np.float32)
with torch.no_grad():
    for s0 in range(0, len(vu), 2048):
        us = vu[s0:s0 + 2048]
        lo = torch.log_softmax(m(*bag(X, us), *bag(M, us)), 1).numpy()
        S[s0:s0 + 2048] = np.take_along_axis(lo, cand[s0:s0 + 2048], 1)
np.save(f"data/q45dae_S_{TAG}_seed{SEED}.npy", S)
Yv = y.reshape(-1, 10); k = Yv.sum(1) > 0
pos = (S[k] * Yv[k]).sum(1, keepdims=True)
print(f"AE logit: within-event AUC {(((S[k] < pos).sum(1) + 0.5 * ((S[k] == pos).sum(1) - 1)) / 9).mean():.4f}, "
      f"global AUC {roc_auc_score(y, S.ravel()):.4f}", flush=True)
# small cross-fitted MNL with a no-click option for the standalone global number
repc = np.asarray(X[np.repeat(vu, 10), cand.ravel()]).reshape(-1, 10); reps = np.asarray(M[np.repeat(vu, 10), cand.ravel()]).reshape(-1, 10)
nx = np.asarray(X[vu].sum(1)).ravel(); nm = np.asarray(M[vu].sum(1)).ravel()
Sz = (S - S.mean(1, keepdims=True)) / (S.std() + 1e-6)
U = torch.tensor(np.stack([Sz, repc, reps], -1), dtype=torch.float32); V = torch.tensor(np.stack([np.log1p(nx), np.log1p(nm), np.log1p(hl[r_ev[Rva].reshape(-1, 10)[:, 0]])], -1), dtype=torch.float32)
tg = torch.tensor(np.where(k, Yv.argmax(1), 10))
evh = rng.random(len(vu)) < 0.5; P = np.zeros((len(vu), 10), np.float32)
for f in (evh, ~evh):
    w = torch.zeros(3, requires_grad=True); wn = torch.zeros(4, requires_grad=True)
    o2 = torch.optim.Adam([w, wn], lr=0.05)
    fi = torch.from_numpy(f)

    def logits(i):
        return torch.cat([(U[i] * w).sum(-1), (V[i] * wn[:3]).sum(-1, keepdim=True) + wn[3]], 1)

    for _ in range(400):
        o2.zero_grad(); l = nn.functional.cross_entropy(logits(fi), tg[fi]); l.backward(); o2.step()
    with torch.no_grad():
        P[~f] = torch.softmax(logits(torch.from_numpy(~f)), 1)[:, :10].numpy()
p = P.ravel(); print(f"q45dae standalone (cross-fitted MNL) global AUC {roc_auc_score(y, p):.5f}", flush=True)
np.save(f"data/pt2tsx24e_{TAG}_va_seed{SEED}.npy", p)
print(f"saved data/pt2tsx24e_{TAG}_va_seed{SEED}.npy", flush=True)
