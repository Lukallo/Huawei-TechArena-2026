#!/usr/bin/env python3
"""Marginal-MLE factorization (Gemini + Fable R3): the ONE factorization variant four models agreed is worth a
shot. Fits item vectors V, per-user no-click utility c_u, beta and gamma on the EXACT 11-way slate likelihood
(10 candidates + no-click outside option) over ALL training events (clicked AND no-click) -- which recovers the
~17-20% of information the within-slate conditional throws away (no-click events + the click/no-click margin).

The crucial fix vs our ruled-out end-to-end 0.821: user taste u_i is NOT a free parameter (that is the
Neyman-Scott incidental-parameter trap -- 8 params per ~13 events, each u_i overfits its own clicks and leaks
noise into V). Instead u_i is the closed-form posterior-mean function of the CURRENT V (normalised mean of the
user's clicked item vectors), recomputed each epoch = hard-EM / integrate-out-u. Reports within-event / global /
has-click AUC on day-6 val, and on the twin the cos-to-truth of V (Procrustes to the known truth).

  python mcem.py                         # warm start from deployed vectors
  COLD=1 python mcem.py                  # random init (from-scratch)
  DATA_DIR=data_twin_b67 python mcem.py  # twin: also cos-to-truth
"""
import os, time
import numpy as np, torch
from sklearn.metrics import roc_auc_score
torch.set_num_threads(int(os.environ.get("NTHREAD", 14))); torch.manual_seed(0)
F32 = np.float32
DATA = os.environ.get("DATA_DIR", "data"); COLD = os.environ.get("COLD", "0") == "1"
DAY, T0 = 86400, 1737331200
c = T0 + int(os.environ.get("VAL_DAY", 6)) * DAY
D = 8; HL = 20; EPOCHS = int(os.environ.get("EPOCHS", 20))
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

meta = dict(np.load(f"{DATA}/meta.npz")) if os.path.exists(f"{DATA}/meta.npz") else {}
NU = int(meta.get("n_users", 54456)); NI = int(meta.get("n_items", 50000))
T = dict(np.load(f"{DATA}/train.npz"))
o = np.argsort(T["r_ev"], kind="stable")
C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(np.int8)
u_ev = T["e_user"].astype(np.int64); ts_ev = T["e_ts"]; Ev = len(u_ev)
hoff = T["h_off"]; hitem = T["h_item"].astype(np.int64); cnt = np.diff(hoff); hts = T["h_ts"]
Hpad = np.full((Ev, HL), -1, np.int64); has = np.where(cnt > 0)[0]
for j in range(HL):
    src = hoff[has + 1] - 1 - j; ok = src >= hoff[has]
    Hpad[has[ok], HL - 1 - j] = hitem[src[ok]]
def repflags(evs):
    out = np.zeros((len(evs), 10), F32)
    for k in range(10):
        out[:, k] = (Hpad[evs] == C[evs, k][:, None]).any(1)
    return out
log(f"loaded {DATA}  users {NU:,} items {NI:,}  {'COLD' if COLD else 'WARM'} init")

# per-user clicked-item pool (history clicks before c) for the E-step posterior mean of u_i
hu = u_ev[np.repeat(np.arange(Ev), cnt)]
m = hts < c
cu_u = torch.from_numpy(hu[m].astype(np.int64)); cu_i = torch.from_numpy(hitem[m].astype(np.int64))
ucnt = torch.from_numpy(np.maximum(np.bincount(hu[m], minlength=NU), 1).astype(F32))[:, None]

# init V0
if COLD:
    V0 = np.random.default_rng(0).standard_normal((NI, D)).astype(F32)
else:
    zf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz"); Vf = zf["V"].astype(F32)
    Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:D]; V0 = Vc @ W.T
V0 = (V0 / (np.linalg.norm(V0, axis=1, keepdims=True) + 1e-9)).astype(F32)

# training events (ALL, clicked + no-click) before c; outcome 0..9 or 10 = no-click
tr = np.where(ts_ev < c)[0]
Ctr = torch.from_numpy(C[tr]); Utr = torch.from_numpy(u_ev[tr]); Rtr = torch.from_numpy(repflags(tr))
Otr = torch.from_numpy(np.where(Y[tr].max(1) == 1, Y[tr].argmax(1), 10).astype(np.int64))
# day-6 val (first event per user) for AUC
m6 = np.where((ts_ev >= c) & (ts_ev < c + DAY))[0]; _, f = np.unique(u_ev[m6], return_index=True); va = np.sort(m6[f])
Cva = C[va]; Uva = u_ev[va]; Rva = repflags(va); yva = Y[va]; hasva = yva.max(1) == 1
log(f"train events {len(tr):,} (no-click {np.mean(Otr.numpy()==10):.3f})  val {len(va):,}")

V = torch.nn.Parameter(torch.from_numpy(V0.copy()))
c_u = torch.nn.Parameter(torch.full((NU,), 2.8)); logbeta = torch.nn.Parameter(torch.tensor([np.log(4.7)]))
gamma = torch.nn.Parameter(torch.tensor([0.5]))
opt = torch.optim.Adam([V, c_u, logbeta, gamma], lr=0.01)

def estep_U():  # posterior-mean user taste under current V (detached): normalise mean of clicked item vectors
    with torch.no_grad():
        acc = torch.zeros(NU, D); acc.index_add_(0, cu_u, V.detach()[cu_i]); acc /= ucnt
        return torch.nn.functional.normalize(acc, dim=1)

def logits(U, ub, Cb, Rb):
    u = U[ub]; v = torch.nn.functional.normalize(V[Cb], dim=2)
    z = torch.exp(logbeta) * torch.einsum("bd,bkd->bk", u, v) + gamma * Rb
    return torch.cat([z, c_u[ub][:, None]], 1)

def evaluate():
    with torch.no_grad():
        U = estep_U()
        P = torch.softmax(logits(U, torch.from_numpy(Uva), torch.from_numpy(Cva), torch.from_numpy(Rva)), 1)[:, :10].numpy()
    r = P.argsort(1).argsort(1); within = r[hasva][yva[hasva] == 1].mean() / 9.0
    return roc_auc_score(yva.ravel(), P.ravel()), within, roc_auc_score(hasva, P.sum(1))

g, w, h = evaluate(); print(f"init: global {g:.4f} within {w:.4f} has-click {h:.4f}", flush=True)
n = len(tr); bs = 16384
for ep in range(EPOCHS):
    U = estep_U(); pm = torch.randperm(n); tot = 0.0
    for s in range(0, n, bs):
        idx = pm[s:s + bs]
        loss = torch.nn.functional.cross_entropy(logits(U, Utr[idx], Ctr[idx], Rtr[idx]), Otr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
    with torch.no_grad():
        V.data = torch.nn.functional.normalize(V.data, dim=1)
    g, w, h = evaluate()
    print(f"ep{ep+1:2d}: nll {tot/n:.4f} beta {float(torch.exp(logbeta)):.2f} gamma {float(gamma):.3f} | global {g:.4f} within {w:.4f} has {h:.4f}", flush=True)

# twin: cos-to-truth of the recovered item vectors
if os.path.exists(f"{DATA}/truth.npz"):
    tr_ = np.load(f"{DATA}/truth.npz"); Vt = tr_["V"].astype(F32); Vtn = Vt / (np.linalg.norm(Vt, axis=1, keepdims=True) + 1e-9)
    Vend = torch.nn.functional.normalize(V.detach(), dim=1).numpy()
    supp = np.bincount(hitem[m], minlength=NI)
    for S in (1, 5, 20):
        sh = np.where(supp >= S)[0]
        M = Vend[sh].T @ Vtn[sh]; Uu, _, Wt = np.linalg.svd(M); R = Uu @ Wt
        cos = np.einsum("id,id->i", Vend[sh] @ R, Vtn[sh]).mean()
        print(f"twin cos-to-truth (support>={S:2d}, {len(sh)} items): {cos:.4f}", flush=True)
print("(deployed staged pipeline: within-event ~0.814 global ~0.825 has-click ~0.68. If this marginal fit clears within-event 0.814 by > ~0.001, the integrate-out-u lever is real -> feed V back into the stack.)", flush=True)
log("done")
