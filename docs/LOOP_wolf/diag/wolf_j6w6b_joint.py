#!/usr/bin/env python3
"""J6W-joint (wolf, pre-registered 12:3x 4 Nov): one user vector u (+ intercept a_u) under a JOINT likelihood over events < cut:
 (i)  J6 conditional-logit choice on clicked events: log softmax_slate(beta_u u.v14)[clicked] (+ warm-ups beta_u u.v14),
      beta_u = 12 exp(0.45 z_u), z_u = std log1p(events + warm-up keys) per side; v14 = joint-b14 V.
 (ii) W6b logistic has-click on every event: hc log P(any) + (1 - hc) log(1 - P(any)), P(any) = 1 - prod_k sigmoid(-(a_u + 5 u.vW_k)).
IS posterior: vMF around W6b's logistic U_MAP (kappa = J6's Laplace kappa x KS 0.7), a_u ~ N(a, 0.5^2) per sample.
Predictive per scored row: E_w[P(any) * softmax_slate(beta_u u.v14)_k] (11-way probability). Column = log p (saved raw p; std per side
after averaging seeds). MODE=va | ev | d6, SEED.
"""
import os, time, numpy as np, torch
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 2))); SEED = int(os.environ.get('SEED', 0)); rng = np.random.default_rng(SEED)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; MODE = os.environ.get('MODE', 'va'); CUT = T0 + {'va': 4, 'ev': 7, 'd6': 6}[MODE] * DAY
B, BUA, K, KS, BL, SA = 12.0, 0.45, 96, 0.7, 5.0, 0.5
J14 = {'va': '/home/user/work/wolfin/wolfin_joint_b14_c4.npz', 'd6': '/home/user/work/wolfin/wolfin_joint_b14_c4.npz', 'ev': '/home/user/work/wolfin/wolfin_joint_ev_b14_c7.npz'}[MODE]
JW = {'va': '/home/user/work/w6/logit_bl5_wf_s0.npz', 'ev': '/home/user/work/w6/logit_bl5_ev_wf_s0.npz', 'd6': '/home/user/work/w6/logit_bl5_c6_wf_s0.npz'}[MODE]
OUTD = '/home/user/work/j6w6b'; os.makedirs(OUTD, exist_ok=True)
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}; o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < CUT); nev = np.bincount(T['e_user'][pe].astype(np.int64), minlength=NU)
eu_np = T['e_user'][pe].astype(np.int64); so = np.argsort(eu_np, kind='stable'); pe = pe[so]; eu_np = eu_np[so]; eoff = np.searchsorted(eu_np, np.arange(NU + 1))
Ce = torch.from_numpy(cand[pe]); Ye = torch.from_numpy(yev[pe].astype(np.float32)); HC = (Ye.sum(1) > 0).float()
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
k = np.unique(key(hu[m], T['h_item'][m], T['h_ts'][m]))
if MODE == 'ev':
    E = np.load('/home/user/cdev/data/eval.npz'); E = {kk: E[kk] for kk in E.files}
    xu = np.repeat(E['e_user'].astype(np.int64), np.diff(E['h_off'])); xts = np.repeat(E['e_ts'], np.diff(E['h_off'])); mm = E['h_ts'] < xts
    ke = np.unique(key(xu[mm], E['h_item'][mm], E['h_ts'][mm]))
    c1 = T['r_click'] == 1; kl = np.unique(key(T['r_user'][c1], T['r_item'][c1], T['e_ts'][T['r_ev'][c1]]))
    k = np.union1d(k, np.setdiff1d(ke, np.union1d(k, kl)))
wu = k // (NI * (1 << 22)); wi = (k // (1 << 22)) % NI
V14 = torch.from_numpy(np.load(J14)['V']).float(); V14 = V14 / V14.norm(dim=1, keepdim=True).clamp(min=1e-9)
ZW = np.load(JW); VW = torch.from_numpy(ZW['V']).float(); VW = VW / VW.norm(dim=1, keepdim=True).clamp(min=1e-9); A0 = float(ZW['a']); UW = ZW['U']
Sw = torch.zeros(NU, 8).index_add_(0, torch.from_numpy(wu), V14[torch.from_numpy(wi)])
nobs = nev + np.bincount(wu, minlength=NU); _z = np.log1p(nobs); _z = (_z - _z.mean()) / _z.std(); Bt = torch.from_numpy((B * np.exp(BUA * _z)).astype(np.float32))
mu = UW / (np.linalg.norm(UW, axis=1, keepdims=True) + 1e-9); nod = np.linalg.norm(UW, axis=1) < 1e-6; mu[nod] = rng.standard_normal((nod.sum(), 8)); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
mu_t = torch.from_numpy(mu.astype(np.float32))
# J6 Laplace kappa (choice term at mu)
cl = torch.from_numpy(np.flatnonzero(HC.numpy() > 0)); eu = torch.from_numpy(eu_np)
be = Bt[eu[cl]]; Vc = V14[Ce[cl]]; z = be[:, None] * torch.einsum('ed,ekd->ek', mu_t[eu[cl]], Vc); p = torch.softmax(z, 1); ny = Ye[cl].sum(1); mvec = (p[:, :, None] * Vc).sum(1)
g = torch.zeros(NU, 8).index_add_(0, eu[cl], be[:, None] * ((Ye[cl][:, :, None] * Vc).sum(1) - ny[:, None] * mvec)) + Bt[:, None] * Sw
trH = torch.zeros(NU).index_add_(0, eu[cl], be ** 2 * ny * ((p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1)))
kap = np.clip(((g * mu_t).sum(1) + trH / 8).numpy(), 0.5, 4000) * KS; del z, p, Vc, mvec
say(f'mode {MODE} seed {SEED}: events < cut {len(pe):,} (clicked {int(HC.sum()):,}), warm {len(k):,}, kappa median {np.median(kap):.1f}, a {A0:.3f}')
def vmf(mu_b, kap_b, n):
    d = 8; mm = len(kap_b); kk = np.repeat(kap_b, n); bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2); w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo)); ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo))); w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0); v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v).reshape(mm, n, d).astype(np.float32)
lsig = torch.nn.functional.logsigmoid
if MODE == 'va':
    ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; vu = T['r_user'][ri].astype(np.int64); vi = T['r_item'][ri].astype(np.int64)
elif MODE == 'd6':
    ri = np.load('/home/user/br/d6/box5_d6_rows.npy'); vu = T['r_user'][ri].astype(np.int64); vi = T['r_item'][ri].astype(np.int64)
else:
    vu = E['r_user'].astype(np.int64); vi = E['r_item'].astype(np.int64)
assert (vu.reshape(-1, 10) == vu.reshape(-1, 10)[:, :1]).all()
eu_v = vu[::10]; S14 = torch.from_numpy(vi.reshape(-1, 10)); pred = np.zeros((len(eu_v), 10))
users = np.unique(eu_v)
for s0 in range(0, len(users), 2000):
    us = users[s0:s0 + 2000]; S = torch.from_numpy(vmf(mu[us], kap[us], K)); loc = np.full(NU, -1); loc[us] = np.arange(len(us))
    Au = torch.from_numpy((A0 + SA * rng.standard_normal((len(us), K))).astype(np.float32)); bu = Bt[torch.from_numpy(us)]
    ev = np.concatenate([np.arange(eoff[u], eoff[u + 1]) for u in us]); lu = torch.from_numpy(loc[eu_np[ev]])
    ll = torch.zeros(len(us), K)
    if len(ev):
        # (ii) has-click on every event
        zW = Au[lu][:, :, None] + BL * torch.einsum('ekd,eid->eki', S[lu], VW[Ce[ev]])
        lnone = lsig(-zW).sum(2); lany = torch.log1p(-torch.exp(lnone).clamp(max=1 - 1e-6))
        hc = HC[ev][:, None]; ll.index_add_(0, lu, hc * lany + (1 - hc) * lnone)
        # (i) choice on clicked events
        cm = HC[ev] > 0
        if cm.any():
            evc = torch.from_numpy(ev)[cm]; luc = lu[cm]
            zC = bu[luc][:, None, None] * torch.einsum('ekd,eid->eki', S[luc], V14[Ce[evc]])
            ll.index_add_(0, luc, (Ye[evc][:, None, :] * zC).sum(2) - Ye[evc].sum(1)[:, None] * torch.logsumexp(zC, 2))
    ll = ll + bu[:, None] * torch.einsum('nkd,nd->nk', S, Sw[us])
    lq = torch.from_numpy(kap[us].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', S, mu_t[us])
    lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
    vr = np.flatnonzero(np.isin(eu_v, us)); lv = torch.from_numpy(loc[eu_v[vr]])
    zWv = Au[lv][:, :, None] + BL * torch.einsum('nkd,nid->nki', S[lv], VW[S14[vr]])
    pany = 1 - torch.exp(lsig(-zWv).sum(2))
    share = torch.softmax(bu[lv][:, None, None] * torch.einsum('nkd,nid->nki', S[lv], V14[S14[vr]]), 2)
    pred[vr] = (w[lv][:, :, None] * pany[:, :, None] * share).sum(1).numpy()
np.save(f'{OUTD}/raw_{MODE}_s{SEED}.npy', pred.ravel().astype(np.float32))
msg = f'saved raw_{MODE}_s{SEED}: mean p {pred.mean():.4f}'
if MODE in ('va', 'd6'):
    from sklearn.metrics import roc_auc_score as AUC
    y = (np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['y_va'] if MODE == 'va' else T['r_click'][ri]); msg += f'; AUC {AUC(y, pred.ravel()):.5f}'
say(msg)
