#!/usr/bin/env python3
"""Alternating staged factorization (coordinate ascent): repeatedly (1) set u = skip-aware Rocchio mean of
current item vectors, (2) fine-tune item vectors by within-slate softmax against those u, (3) project to the
8-sphere. Our deployed pipeline runs this ONCE; items depend on u and u depends on items, so iterating should
climb the joint objective -- while keeping each step's regularization (so no beta-inflation / divergence like
the overnight joint gradient MLE). Twin has ground truth: we watch cos-to-truth(V), cos-to-trueU(u), within.

  DATA_DIR=data_twin_real python iterate.py   # twin (reports cos-to-truth each round)
  python iterate.py                           # real data
"""
import os, time
import numpy as np, torch
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score
torch.set_num_threads(int(os.environ.get("NTHREAD", 14))); torch.manual_seed(0)
F32 = np.float32
DATA = os.environ.get("DATA_DIR", "data")
DAY, T0 = 86400, 1737331200; c = T0 + int(os.environ.get("VAL_DAY", 6)) * DAY
d = 8; HL = 20; ROUNDS = int(os.environ.get("ROUNDS", 6)); FTE = int(os.environ.get("FTE", 4))
BETA = float(os.environ.get("BETA", 4.7)); GAMMA = 0.5; SCALE = float(os.environ.get("SCALE", 3.5))
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)
T = dict(np.load(f"{DATA}/train.npz"))
meta = dict(np.load(f"{DATA}/meta.npz")) if os.path.exists(f"{DATA}/meta.npz") else {}
NI = int(meta.get("n_items", 50000))
o = np.argsort(T["r_ev"], kind="stable"); C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10)
ts = T["e_ts"]; uev = T["e_user"].astype(np.int64); Ev = len(uev); NU = int(uev.max() + 1)
hoff = T["h_off"]; hit = T["h_item"].astype(np.int64); cnt = np.diff(hoff); hts = T["h_ts"]
hu = uev[np.repeat(np.arange(Ev), cnt)]; mh = hts < c
Hp = np.full((Ev, HL), -1, np.int64); has = np.where(cnt > 0)[0]
for j in range(HL):
    src = hoff[has + 1] - 1 - j; ok = src >= hoff[has]; Hp[has[ok], HL - 1 - j] = hit[src[ok]]
def repflags(evs):
    out = np.zeros((len(evs), 10), F32)
    for k in range(10): out[:, k] = (Hp[evs] == C[evs, k][:, None]).any(1)
    return out
tr = np.where((ts < c) & (Y.max(1) == 1))[0]
m6 = np.where((ts >= c) & (ts < c + DAY))[0]; _, f = np.unique(uev[m6], return_index=True); va = np.sort(m6[f])
Yv = Y[va]; hasv = Yv.max(1) == 1; repva = repflags(va)
Ctr = torch.from_numpy(C[tr]); Utr = torch.from_numpy(uev[tr]); Ptr = torch.from_numpy(Y[tr].argmax(1).astype(np.int64))
truth = np.load(f"{DATA}/truth.npz") if os.path.exists(f"{DATA}/truth.npz") else None
def cos_to(A, B):
    M = A.T @ B; Uu, _, Wt = np.linalg.svd(M); R = Uu @ Wt; return float(np.einsum("id,id->i", A @ R, B).mean())

def rocchio(V):
    U = np.zeros((NU, d), F32); np.add.at(U, hu[mh], V[hit[mh]]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9; return U
def project(V):
    Vc = V - V.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:d]; Vp = Vc @ W.T
    return (Vp / (np.linalg.norm(Vp, axis=1, keepdims=True) + 1e-9)).astype(F32)
def report(V, U, tag):
    zz = BETA * np.einsum("ed,ekd->ek", U[uev[va]], V[C[va]]) + GAMMA * repva
    r = zz.argsort(1).argsort(1); w = r[hasv][Yv[hasv] == 1].mean() / 9.0
    ex = f"  cosV {cos_to(V, truth['V'].astype(F32)):.4f}  cosU {cos_to(U, truth['U'].astype(F32)):.4f}" if truth is not None else ""
    print(f"{tag:22s} within {w:.4f}{ex}", flush=True)

# init from deployed fine-tuned vectors (cos ~0.84)
z = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz"); V = project(z["V"].astype(F32))
U = rocchio(V); report(V, U, "deployed (round 0)")
for rd in range(1, ROUNDS + 1):
    Vp = torch.nn.Parameter(torch.from_numpy(V.copy())); opt = torch.optim.Adam([Vp], lr=3e-3)
    Ut = torch.from_numpy(U); Rtr = torch.from_numpy(repflags(tr)); n = len(tr); bs = 20000
    for ep in range(FTE):
        pm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = pm[s:s + bs]
            q = Ut[Utr[idx]]
            zz = SCALE * torch.einsum("bd,bkd->bk", q, Vp[Ctr[idx]]) + GAMMA * Rtr[idx]
            loss = torch.nn.functional.cross_entropy(zz, Ptr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    V = project(Vp.detach().numpy()); U = rocchio(V)
    report(V, U, f"round {rd}")
log("done")
