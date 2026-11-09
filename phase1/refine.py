#!/usr/bin/env python3
"""Anchored within-click joint refinement of the DEPLOYED user & item vectors (ChatGPT R3; the lowest-risk
version of the factorization lever all four R3 models converged on). Tests ChatGPT's exact hypothesis: are our
final deployed vectors a stationary point of the within-CLICK conditional choice likelihood our recommender
actually uses?  Jointly optimises u_i and v_j on the 8-sphere to minimise

    -sum_{clicked e} log softmax_{j in S_e}(beta u.v_j + gamma r)_clicked  +  anchor to (u0,v0),

anchor = lam_u(1-cos(u,u0)) + lam_v(1-cos(v,v0)), with per-entity strength scaled UP for low support (this
shrinkage is what controls the Neyman-Scott incidental-parameter bias that sank the profile MLE at 0.821).
Conditioning on a click drops c_u (ChatGPT: the clean conditional MLE). No centre/PCA/renormalise afterwards.
Reports within-event AUC vs our deployed 0.814; if it clears ~0.814 by > paired noise, feed refined V back in.

  python refine.py            # day-6 val; grids the anchor strength
"""
import os, sys, time
import numpy as np, torch
from sklearn.metrics import roc_auc_score
torch.set_num_threads(int(os.environ.get("NTHREAD", 14))); torch.manual_seed(0)
F32 = np.float32
DATA = os.environ.get("DATA_DIR", "data")
DAY, T0 = 86400, 1737331200
c = T0 + int(os.environ.get("VAL_DAY", 6)) * DAY
D = 8; HL = 20; EPOCHS = int(os.environ.get("EPOCHS", 12))
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

meta = dict(np.load(f"{DATA}/meta.npz")) if os.path.exists(f"{DATA}/meta.npz") else {}
NU = int(meta.get("n_users", 54456)); NI = int(meta.get("n_items", 50000))
T = dict(np.load(f"{DATA}/train.npz"))
o = np.argsort(T["r_ev"], kind="stable")
C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(np.int8)
u_ev = T["e_user"].astype(np.int64); ts_ev = T["e_ts"]; Ev = len(u_ev)
hoff = T["h_off"]; hitem = T["h_item"].astype(np.int64); cnt = np.diff(hoff)
Hpad = np.full((Ev, HL), -1, np.int64); has = np.where(cnt > 0)[0]
for j in range(HL):
    src = hoff[has + 1] - 1 - j; ok = src >= hoff[has]
    Hpad[has[ok], HL - 1 - j] = hitem[src[ok]]
# repeat flags: candidate among the event's own history
def repflags(evs):
    out = np.zeros((len(evs), 10), F32)
    for k in range(10):
        col = C[evs, k][:, None]
        out[:, k] = (Hpad[evs] == col).any(1)
    return out
log(f"loaded {DATA}  users {NU:,} items {NI:,}")

# ---- deployed item vectors V0: fine-tuned npz -> centre / top-8-PC / normalise ----
zf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz"); Vf = zf["V"].astype(F32)
Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:D]
V0 = Vc @ W.T; V0 = (V0 / (np.linalg.norm(V0, axis=1, keepdims=True) + 1e-9)).astype(F32)
# ---- deployed user vectors U0: Rocchio mean of history-clicked item vectors (before c) ----
hu = u_ev[np.repeat(np.arange(Ev), cnt)]; hts = T["h_ts"]
m = hts < c
U0 = np.zeros((NU, D), F32); np.add.at(U0, hu[m], V0[hitem[m]])
usupp = np.bincount(hu[m], minlength=NU).astype(F32)
U0 = U0 / (np.linalg.norm(U0, axis=1, keepdims=True) + 1e-9)
isupp = np.bincount(hitem[m], minlength=NI).astype(F32)
log("built deployed U0 (Rocchio) and V0 (sphere)")

# ---- training clicked events (within-click conditional) ----
tr = np.where((ts_ev < c) & (Y.max(1) == 1))[0]
Ctr = torch.from_numpy(C[tr]); Utr = torch.from_numpy(u_ev[tr]); Rtr = torch.from_numpy(repflags(tr))
Ptr = torch.from_numpy(Y[tr].argmax(1).astype(np.int64))
# ---- day-6 val (first event per user in [c, c+DAY)) with a click, for within-event AUC ----
m6 = np.where((ts_ev >= c) & (ts_ev < c + DAY))[0]
_, f = np.unique(u_ev[m6], return_index=True); va = np.sort(m6[f])
Cva = torch.from_numpy(C[va]); Uva = torch.from_numpy(u_ev[va]); Rva = torch.from_numpy(repflags(va))
yva = Y[va]; hasva = yva.max(1) == 1
log(f"train clicked events {len(tr):,}  val events {len(va):,} ({hasva.sum():,} with click)")

def within_auc(Z):  # mean over clicked val events of (#co-shown cands with lower score)/9
    r = Z.argsort(1).argsort(1)            # rank 0..9 (0=lowest)
    return r[hasva][yva[hasva] == 1].mean() / 9.0

# baseline (deployed vectors, no refinement)
def score(U, V, beta, gamma, Cb, Ub, Rb):
    u = U[Ub]; v = V[Cb]
    return beta * np.einsum("bd,bkd->bk", u, v) + gamma * Rb
Zb = score(U0, V0, 4.7, 0.5, C[va], u_ev[va], repflags(va))
print(f"\nBASELINE deployed vectors: within-event AUC {within_auc(Zb):.4f}  global {roc_auc_score(yva.ravel(), Zb.ravel()):.4f}", flush=True)

u_w = torch.from_numpy((5.0 / (5.0 + usupp)).astype(F32))   # anchor weight: strong for low support
i_w = torch.from_numpy((5.0 / (5.0 + isupp)).astype(F32))
U0t = torch.from_numpy(U0); V0t = torch.from_numpy(V0)

def refine(lam_u, lam_v):
    U = torch.nn.Parameter(torch.from_numpy(U0.copy())); V = torch.nn.Parameter(torch.from_numpy(V0.copy()))
    logbeta = torch.nn.Parameter(torch.tensor([np.log(4.7)])); gamma = torch.nn.Parameter(torch.tensor([0.5]))
    opt = torch.optim.Adam([U, V, logbeta, gamma], lr=0.01)
    n = len(tr); bs = 16384
    for ep in range(EPOCHS):
        pm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = pm[s:s + bs]; ub = Utr[idx]; cb = Ctr[idx]
            u = torch.nn.functional.normalize(U[ub], dim=1); v = torch.nn.functional.normalize(V[cb], dim=2)
            z = torch.exp(logbeta) * torch.einsum("bd,bkd->bk", u, v) + gamma * Rtr[idx]
            loss = torch.nn.functional.cross_entropy(z, Ptr[idx])
            # anchor to deployed (cosine), support-scaled; applied on the entities in this batch
            uu = torch.unique(ub); ii = torch.unique(cb.reshape(-1))
            au = (u_w[uu] * (1 - (torch.nn.functional.normalize(U[uu], dim=1) * U0t[uu]).sum(1))).sum()
            ai = (i_w[ii] * (1 - (torch.nn.functional.normalize(V[ii], dim=1) * V0t[ii]).sum(1))).sum()
            loss = loss + (lam_u * au + lam_v * ai) / len(idx)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            U.data = torch.nn.functional.normalize(U.data, dim=1); V.data = torch.nn.functional.normalize(V.data, dim=1)
    Un = U.detach().numpy(); Vn = V.detach().numpy(); be = float(torch.exp(logbeta)); ga = float(gamma)
    Z = score(Un, Vn, be, ga, C[va], u_ev[va], repflags(va))
    return within_auc(Z), roc_auc_score(yva.ravel(), Z.ravel()), be, ga

print(f"{'lam_u':>7s} {'lam_v':>7s} {'within':>8s} {'global':>8s} {'beta':>6s} {'gamma':>6s}", flush=True)
for lam in (0.3, 1.0, 3.0, 10.0):
    w, g, be, ga = refine(lam, lam)
    print(f"{lam:7.1f} {lam:7.1f} {w:8.4f} {g:8.4f} {be:6.2f} {ga:6.3f}", flush=True)
print("(deployed within-event ~0.814; if a refined row clears that by > ~0.001 the joint refinement has real headroom -> escalate to the integrate-out-u MCEM; if not, ChatGPT's hypothesis is exhausted.)", flush=True)
log("done")
