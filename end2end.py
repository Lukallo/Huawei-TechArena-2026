#!/usr/bin/env python3
"""The one genuine Phase-1 pivot: a from-scratch end-to-end neural MNL. Jointly learns user & item vectors on the
8-sphere, per-user no-click utility c_u and taste temperature beta_u, and a global repeat gamma, by maximizing the
exact 11-way slate likelihood (10 candidates + no-click) over ALL training events (clicked and no-click), with sphere
projection and weight decay. Tests whether end-to-end estimation beats our staged SVD->fine-tune->project pipeline.

  python end2end.py            # day-6 validation; reports within / has-click / global AUC vs our structural score
"""
import os, sys, time
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
torch.set_num_threads(14); torch.manual_seed(0)
F32 = np.float32; DAY, T0 = 86400, 1737331200; c = T0 + 6 * DAY; NU, NI, D = 54456, 50000, 8
WARM = os.environ.get("WARM", "1") == "1"; EPOCHS = int(os.environ.get("EPOCHS", 15)); LAM = float(os.environ.get("LAM", 1e-5))
T = dict(np.load("data/train.npz")); T["r_ts"] = T["e_ts"][T["r_ev"]]
o = np.argsort(T["r_ev"], kind="stable"); C = T["r_item"][o].reshape(-1, 10); Y = T["r_click"][o].reshape(-1, 10)
# repeat flags from each event's history
hk = np.unique(np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"])).astype(np.int64) * NI + T["h_item"])
def repflags(evs):
    q = evs[:, None].astype(np.int64) * NI + C[evs]; p = np.clip(np.searchsorted(hk, q), 0, len(hk) - 1)
    return (hk[p] == q).astype(F32)
tr = np.where(T["e_ts"] < c)[0]
m6 = np.where((T["e_ts"] >= c) & (T["e_ts"] < c + DAY))[0]; _, f = np.unique(T["e_user"][m6], return_index=True); va = np.sort(m6[f])
def pack(evs):
    return (torch.from_numpy(T["e_user"][evs].astype(np.int64)), torch.from_numpy(C[evs].astype(np.int64)),
            torch.from_numpy(repflags(evs)), torch.from_numpy(np.where(Y[evs].max(1) == 1, Y[evs].argmax(1), 10).astype(np.int64)))
Utr, Ctr, Rtr, Otr = pack(tr); Uva, Cva, Rva, _ = pack(va); yva = Y[va]; hasva = yva.max(1) == 1
print(f"train events {len(tr):,}  val {len(va):,}  no-click frac {(Otr==10).float().mean():.3f}", flush=True)

# init
if WARM:
    z = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8.npz"); Vf = z["V"]; Vc = Vf - Vf.mean(0)
    W = np.linalg.svd(Vc, full_matrices=False)[2][:8]; V0 = Vc @ W.T; V0 = (V0 / np.linalg.norm(V0, axis=1, keepdims=True)).astype(F32)
else:
    V0 = np.random.default_rng(0).standard_normal((NI, D)).astype(F32); V0 /= np.linalg.norm(V0, axis=1, keepdims=True)
U0 = np.random.default_rng(1).standard_normal((NU, D)).astype(F32); U0 /= np.linalg.norm(U0, axis=1, keepdims=True)
V = nn.Parameter(torch.from_numpy(V0.copy())); U = nn.Parameter(torch.from_numpy(U0.copy()))
logbeta = nn.Parameter(torch.tensor([np.log(5.0)])); gamma = nn.Parameter(torch.tensor([0.5]))
c0 = nn.Parameter(torch.tensor([3.0])); cu = nn.Parameter(torch.zeros(NU)); bu = nn.Parameter(torch.zeros(NU))
opt = torch.optim.Adam([U, V, logbeta, gamma, c0, cu, bu], lr=0.02)
nev = torch.from_numpy(np.maximum(np.bincount(T["e_user"][tr], minlength=NU), 1).astype(F32))

def logits(ub, Cb, Rb):
    u = torch.nn.functional.normalize(U[ub], dim=1); v = torch.nn.functional.normalize(V[Cb], dim=2)
    beta = torch.exp(logbeta) * torch.sigmoid(bu[ub] + 2.0)[:, None] * 2   # per-user temperature around beta
    z = beta * torch.einsum("bd,bkd->bk", u, v) + gamma * Rb
    return torch.cat([z, (c0 + cu[ub])[:, None]], 1)

def evaluate():
    with torch.no_grad():
        P = torch.softmax(logits(Uva, Cva, Rva), 1)[:, :10].numpy()
    r = P.argsort(1).argsort(1); within = r[hasva][yva[hasva] == 1].mean() / 9
    return roc_auc_score(yva.ravel(), P.ravel()), within, roc_auc_score(hasva, P.sum(1))
g, w, h = evaluate(); print(f"init: global {g:.4f} within {w:.4f} has-click {h:.4f}", flush=True)
n = len(tr); bs = 8192
for ep in range(EPOCHS):
    t0 = time.time(); perm = torch.randperm(n); tot = 0.0
    for s in range(0, n, bs):
        idx = perm[s:s + bs]; ub = Utr[idx]
        loss = nn.functional.cross_entropy(logits(ub, Ctr[idx], Rtr[idx]), Otr[idx], reduction="sum") / len(idx)
        loss = loss + LAM * (cu[ub] ** 2 + bu[ub] ** 2).sum() / len(idx)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
    g, w, h = evaluate()
    print(f"ep{ep+1}: nll {tot/n:.4f} beta {float(torch.exp(logbeta)):.2f} gamma {float(gamma):.2f} c0 {float(c0):.2f} | global {g:.4f} within {w:.4f} has {h:.4f} ({time.time()-t0:.0f}s)", flush=True)
print("(our structural score on this split ~0.825 global / 0.814 within / 0.68 has-click; staged pipeline+GBDT ~0.832)")
