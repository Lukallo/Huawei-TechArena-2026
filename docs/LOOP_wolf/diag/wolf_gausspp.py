#!/usr/bin/env python3
"""W7 (Wolf): user posterior predictive under a GAUSSIAN-PRIOR logistic MF (different prior family from W6b's unit-ball vMF).
P(click) = sigmoid(a + u.v), u, v in R^D free norm, priors u ~ N(0, s_u^2 I), v ~ N(0, s_v^2 I); every impression a Bernoulli row,
warm-ups as positive rows. MAP by alternating batched Newton (exact D x D Hessians). Start: v = 5 * joint-b14 V (W6b's scale).
User posterior: Laplace N(u_MAP, H_u^-1) sampled K times (exact per-user Hessian), a_u ~ N(a, SA^2) jointly, importance weights
= exact likelihood / proposal (so non-Gaussian tails are corrected); predictive p = E sigmoid(a_u + u.v). Column std(logit p).
MODE=va (C4, pool rows) | ev (C7 + eval-history warm-ups, eval.npz rows). Leak-free as W6b.
"""
import os, time, numpy as np, torch
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 3))); rng = np.random.default_rng(int(os.environ.get('SEED', 0)))
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; MODE = os.environ.get('MODE', 'va'); CUT = T0 + (4 if MODE == 'va' else 7) * DAY
JOINT = os.environ.get('JOINT', '/home/user/work/wolfin/wolfin_joint_b14_c4.npz' if MODE == 'va' else '/home/user/work/wolfin/wolfin_joint_ev_b14_c7.npz')
SU = float(os.environ.get('SU', 2.0)); SV = float(os.environ.get('SV', 2.0)); SA = float(os.environ.get('SA', 0.5)); K = int(os.environ.get('K', 64))
OUTER = int(os.environ.get('OUTER', 6)); OUTD = os.environ.get('OUTD', '/home/user/work/w7'); os.makedirs(OUTD, exist_ok=True); D = 8
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}; o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < CUT)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
k = np.unique(key(hu[m], T['h_item'][m], T['h_ts'][m]))
if MODE == 'ev':
    E = np.load('/home/user/cdev/data/eval.npz'); E = {kk: E[kk] for kk in E.files}
    xu = np.repeat(E['e_user'].astype(np.int64), np.diff(E['h_off'])); xts = np.repeat(E['e_ts'], np.diff(E['h_off'])); mm = E['h_ts'] < xts
    ke = np.unique(key(xu[mm], E['h_item'][mm], E['h_ts'][mm]))
    c1 = T['r_click'] == 1; kl = np.unique(key(T['r_user'][c1], T['r_item'][c1], T['e_ts'][T['r_ev'][c1]]))
    k = np.union1d(k, np.setdiff1d(ke, np.union1d(k, kl)))
AU = torch.from_numpy(np.concatenate([np.repeat(T['e_user'][pe].astype(np.int64), 10), k // (NI * (1 << 22))]))
AI = torch.from_numpy(np.concatenate([cand[pe].ravel(), (k // (1 << 22)) % NI]))
AY = torch.cat([torch.from_numpy(yev[pe].ravel().astype(np.float32)), torch.ones(len(k))])
say(f'mode {MODE}: rows {len(AU):,} (warm {len(k):,})')
V0 = np.load(JOINT)['V']; V = torch.from_numpy((5 * V0 / np.maximum(np.linalg.norm(V0, axis=1, keepdims=True), 1e-9)).astype(np.float32))
U = torch.zeros(NU, D); a = float(np.log(AY.mean() / (1 - AY.mean())))
def newton(X, Y, idxX, idxY, s, n):   # one Newton step for every row-vector of X given fixed Y
    z = a + (X[idxX] * Y[idxY]).sum(1); p = torch.sigmoid(z); w = p * (1 - p); Yi = Y[idxY]
    g = torch.zeros(n, D).index_add_(0, idxX, (AY - p)[:, None] * Yi) - X / s ** 2
    H = torch.zeros(n, D * D).index_add_(0, idxX, (w[:, None, None] * Yi[:, :, None] * Yi[:, None, :]).reshape(-1, D * D)).reshape(n, D, D) + torch.eye(D) / s ** 2
    return X + torch.linalg.solve(H, g[:, :, None])[:, :, 0], H
for it in range(OUTER):
    U, Hu = newton(U, V, AU, AI, SU, NU); V, _ = newton(V, U, AI, AU, SV, NI)
    for _ in range(10):
        p = torch.sigmoid(a + (U[AU] * V[AI]).sum(1)); a += float((AY - p).sum() / (p * (1 - p)).sum())
    say(f'outer {it}: a {a:.3f}, ll {(AY * torch.log(p + 1e-9) + (1 - AY) * torch.log(1 - p + 1e-9)).mean():.5f}, |u| {U.norm(dim=1).mean():.2f}, |v| {V.norm(dim=1).mean():.2f}')
_, Hu = newton(U, V, AU, AI, SU, NU)   # Hessian at the final U (one more step is harmless)
L = torch.linalg.cholesky(torch.linalg.inv(Hu))                   # posterior covariance factor per user
oa = torch.from_numpy(np.argsort(AU.numpy(), kind='stable')); AUs, AIs, AYs = AU[oa], AI[oa], AY[oa]; off = np.searchsorted(AUs.numpy(), np.arange(NU + 1))
if MODE == 'va':
    PZ = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = PZ['va_rowidx']; y = PZ['y_va']
    vu = T['r_user'][ri].astype(np.int64); vi = torch.from_numpy(T['r_item'][ri].astype(np.int64))
else:
    vu = E['r_user'].astype(np.int64); vi = torch.from_numpy(E['r_item'].astype(np.int64))
need = np.unique(vu); pred = np.zeros(len(vu)); plug = np.zeros(len(vu)); vo = np.argsort(vu, kind='stable'); vus = vu[vo]; voff = np.searchsorted(vus, np.arange(NU + 1))
for s in range(0, len(need), 3000):
    us = need[s:s + 3000]; ut = torch.from_numpy(us); n = len(us)
    eps = torch.from_numpy(rng.standard_normal((n, K, D)).astype(np.float32)); Sm = U[ut][:, None, :] + torch.einsum('nij,nkj->nki', L[ut], eps)
    lq = -0.5 * (eps ** 2).sum(2)                                       # proposal log density (up to const)
    lp0 = -0.5 * (Sm ** 2).sum(2) / SU ** 2                             # prior on u
    Au = torch.from_numpy((a + SA * rng.standard_normal((n, K))).astype(np.float32))
    loc = np.full(NU, -1); loc[us] = np.arange(n)
    rows = np.concatenate([np.arange(off[u], off[u + 1]) for u in us]); lu = torch.from_numpy(loc[AUs.numpy()[rows]])
    zz = Au[lu] + torch.einsum('rd,rkd->rk', V[AIs[rows]], Sm[lu])
    lli = AYs[rows][:, None] * torch.nn.functional.logsigmoid(zz) + (1 - AYs[rows])[:, None] * torch.nn.functional.logsigmoid(-zz)
    lw = torch.zeros(n, K).index_add_(0, lu, lli) + lp0 - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
    vr = np.concatenate([vo[voff[u]:voff[u + 1]] for u in us]); lv = torch.from_numpy(loc[vu[vr]])
    zv = Au[lv] + torch.einsum('rd,rkd->rk', V[vi[vr]], Sm[lv])
    pred[vr] = (w[lv] * torch.sigmoid(zv)).sum(1).numpy(); plug[vr] = torch.sigmoid(a + (U[torch.from_numpy(vu[vr])] * V[vi[vr]]).sum(1)).numpy()
lg = lambda p: np.log(p + 1e-9) - np.log(1 - p + 1e-9); std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
tg = f"su{SU:g}_sv{SV:g}_sa{SA:g}{os.environ.get('SFX', '')}_{MODE}"
np.save(f'{OUTD}/w7_raw_{tg}.npy', np.stack([pred, plug]).astype(np.float32)); np.save(f'{OUTD}/w7_pp_{tg}.npy', std(lg(pred)))
from sklearn.metrics import roc_auc_score as AUC
say(f'saved {tg}: mean p {pred.mean():.4f}' + (f'; AUC PP {AUC(y, pred):.5f}, plug {AUC(y, plug):.5f}' if MODE == 'va' else ''))
