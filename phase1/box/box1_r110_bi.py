#!/usr/bin/env python3
"""box1 R110(a): free per-item intercepts b_i on top of the joint-MAP b14 MNL (U, V fixed, beta 14, outside constant 3.5, as
tools/loop/mg_r101_f24pp.py): utility z_ij = 14 u_e.v_j + b_j, slates of events < C4 (11-way with outside option), b centred
(sum 0) after each step, L2 LAM * sum b^2. Reports sd(b) overall and for items with >= 20 / 100 impressions, and corr(b, log imps).
  DATA_DIR=<dir with train.npz> JOINT=<joint npz U,V> LAM=1.0 python box/box1_r110_bi.py
"""
import os, numpy as np, torch
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NI = 50000; B = 14.0; C = 3.5
D_ = os.environ.get("DATA_DIR", "data"); LAM = float(os.environ.get("LAM", 1.0)); torch.set_num_threads(int(os.environ.get("NT", 24)))
T = np.load(f"{D_}/train.npz"); o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10).astype(np.int64); yev = T["r_click"][o].reshape(-1, 10).astype(np.float32)
pe = np.flatnonzero(T["e_ts"] < C4); eu = T["e_user"][pe].astype(np.int64); Ce = cand[pe]; Ye = yev[pe]
z_ = np.load(os.environ["JOINT"]); U = z_["U"].astype(np.float32); V = z_["V"].astype(np.float32); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
S = torch.from_numpy(B * np.einsum("ed,ekd->ek", U[eu], V[Ce]).astype(np.float32)); Cet = torch.from_numpy(Ce); Yt = torch.from_numpy(Ye)
nimp = np.bincount(Ce.ravel(), minlength=NI)
b = torch.zeros(NI, requires_grad=True); opt = torch.optim.LBFGS([b], lr=1, max_iter=200, history_size=20, line_search_fn="strong_wolfe")
outside = torch.full((len(S), 1), C)
def loss():
    opt.zero_grad(); bc = b - b.mean(); z = S + bc[Cet]; lse = torch.logsumexp(torch.cat([z, outside], 1), 1)
    nll = -((z * Yt).sum(1) + C * (1 - Yt.sum(1)) - lse).sum() + LAM * (bc ** 2).sum(); nll.backward(); return nll
for _ in range(3): opt.step(loss)
bc = (b - b.mean()).detach().numpy()
for k in (1, 20, 100):
    m = nimp >= k; print(f"items with >= {k:3d} impressions: {m.sum():6d}, sd(b) {bc[m].std():.4f}, corr(b, log imps) {np.corrcoef(bc[m], np.log(nimp[m]))[0, 1]:+.3f}")
z = S + torch.from_numpy(bc)[Cet]; lse = torch.logsumexp(torch.cat([z, outside], 1), 1); z0 = S; lse0 = torch.logsumexp(torch.cat([z0, outside], 1), 1)
nll = lambda z, l: float(-((z * Yt).sum(1) + C * (1 - Yt.sum(1)) - l).mean())
print(f"mean slate NLL without b {nll(z0, lse0):.5f}, with b {nll(z, lse):.5f} (in-sample)")
np.save(os.environ.get("OUT", "box/work/r110_b.npy"), bc)
