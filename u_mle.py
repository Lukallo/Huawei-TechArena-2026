#!/usr/bin/env python3
"""Per-user taste MLE: fix the (good) item vectors, fit each user's u by maximising the within-slate
conditional logit over their pre-cutoff clicked events, with a vMF prior toward Rocchio (controls the
~13-events/user overfit). The ground-truth ablation showed Rocchio-u costs ~0.04 within-event EVEN with
perfect items (0.827 vs 0.868) -- this estimator targets that gap. Fixed beta/gamma, V frozen (no joint
factorization, so none of the beta-inflation that made the overnight joint fits diverge).

  python u_mle.py                         # real data (reports within/global/has-click vs Rocchio baseline)
  DATA_DIR=data_twin_real python u_mle.py # twin: also cos-to-true-U
"""
import os, time
import numpy as np, torch
from sklearn.metrics import roc_auc_score
torch.set_num_threads(int(os.environ.get("NTHREAD", 14))); torch.manual_seed(0)
F32 = np.float32
DATA = os.environ.get("DATA_DIR", "data")
DAY, T0 = 86400, 1737331200
c = T0 + int(os.environ.get("VAL_DAY", 6)) * DAY
d = 8; HL = 20; EPOCHS = int(os.environ.get("EPOCHS", 25)); BETA = float(os.environ.get("BETA", 4.7)); GAMMA = 0.5
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

T = dict(np.load(f"{DATA}/train.npz"))
z = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz"); V = z["V"].astype(F32)
Vc = V - V.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:d]; Vs = (Vc @ W.T); Vs /= np.linalg.norm(Vs, axis=1, keepdims=True) + 1e-9
Vs = Vs.astype(F32)
o = np.argsort(T["r_ev"], kind="stable"); C = T["r_item"][o].reshape(-1, 10); Y = T["r_click"][o].reshape(-1, 10)
ts = T["e_ts"]; uev = T["e_user"].astype(np.int64); Ev = len(uev); NU = int(uev.max() + 1)
hoff = T["h_off"]; hit = T["h_item"]; cnt = np.diff(hoff); hts = T["h_ts"]
hu = uev[np.repeat(np.arange(Ev), cnt)]; m = hts < c
Uroc = np.zeros((NU, d), F32); np.add.at(Uroc, hu[m], Vs[hit[m]]); Uroc /= np.linalg.norm(Uroc, axis=1, keepdims=True) + 1e-9
HL_ = HL; Hp = np.full((Ev, HL_), -1, np.int64); has = np.where(cnt > 0)[0]
for j in range(HL_):
    src = hoff[has + 1] - 1 - j; ok = src >= hoff[has]; Hp[has[ok], HL_ - 1 - j] = hit[src[ok]]
def repflags(evs):
    out = np.zeros((len(evs), 10), F32)
    for k in range(10): out[:, k] = (Hp[evs] == C[evs, k][:, None]).any(1)
    return out
tr = np.where((ts < c) & (Y.max(1) == 1))[0]            # clicked training events
m6 = np.where((ts >= c) & (ts < c + DAY))[0]; _, f = np.unique(uev[m6], return_index=True); va = np.sort(m6[f])
Yv = Y[va]; hasv = Yv.max(1) == 1; repva = repflags(va)
log(f"loaded {DATA}: train clicked {len(tr):,}  val {len(va):,}  Vs cos-structure built")

Vt = torch.from_numpy(Vs)
Ctr = torch.from_numpy(C[tr].astype(np.int64)); Utr = torch.from_numpy(uev[tr]); Rtr = torch.from_numpy(repflags(tr))
Ptr = torch.from_numpy(Y[tr].argmax(1).astype(np.int64)); Uroc_t = torch.from_numpy(Uroc)

def within(U_):
    zz = BETA * np.einsum("ed,ekd->ek", U_[uev[va]], Vs[C[va]]) + GAMMA * repva
    r = zz.argsort(1).argsort(1); return r[hasv][Yv[hasv] == 1].mean() / 9.0, zz
def metrics(U_, tag):
    w, zz = within(U_)
    mx = np.maximum(zz.max(1, keepdims=True), 2.8); p = np.exp(zz - mx) / (np.exp(zz - mx).sum(1, keepdims=True) + np.exp(2.8 - mx))
    g = roc_auc_score(Yv.ravel(), p.ravel()); h = roc_auc_score(hasv, p.sum(1))
    extra = ""
    if os.path.exists(f"{DATA}/truth.npz"):
        Ut = np.load(f"{DATA}/truth.npz")["U"].astype(F32)
        M = U_.T @ Ut; Uu, _, Wt = np.linalg.svd(M); R = Uu @ Wt
        extra = f"  cos-to-trueU {np.einsum('id,id->i', U_ @ R, Ut).mean():.4f}"
    print(f"{tag:34s} within {w:.4f}  global {g:.4f}  has-click {h:.4f}{extra}", flush=True)
    return w

metrics(Uroc, "Rocchio baseline")
for lam in (float(os.environ.get("LAM", 0)),) if os.environ.get("LAM") else (0.5, 2.0, 8.0, 30.0):
    U = torch.nn.Parameter(torch.from_numpy(Uroc.copy())); opt = torch.optim.Adam([U], lr=0.05)
    n = len(tr); bs = 32768
    for ep in range(EPOCHS):
        pm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = pm[s:s + bs]; ub = Utr[idx]
            u = torch.nn.functional.normalize(U[ub], dim=1)
            zz = BETA * torch.einsum("bd,bkd->bk", u, Vt[Ctr[idx]]) + GAMMA * Rtr[idx]
            loss = torch.nn.functional.cross_entropy(zz, Ptr[idx])
            uu = torch.unique(ub)
            prior = lam * (1 - (torch.nn.functional.normalize(U[uu], dim=1) * Uroc_t[uu]).sum(1)).sum() / len(idx)
            opt.zero_grad(); (loss + prior).backward(); opt.step()
        with torch.no_grad(): U.data = torch.nn.functional.normalize(U.data, dim=1)
    metrics(torch.nn.functional.normalize(U.detach(), dim=1).numpy(), f"u-MLE (vMF prior lam={lam})")
log("done")
