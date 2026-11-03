#!/usr/bin/env python3
"""W-ITEMPP (Wolf): ITEM-side posterior predictive under the joint-MAP b14 MNL (the mirror of F24, which integrates users).
Users fixed at their joint MAP u; each item's v gets a vMF Laplace proposal around its MAP (kappa from the gradient + trace
of the Hessian, x KS), importance-weighted by the item's exact MNL likelihood over all its impressions < cut (other slate items
at their MAP) + warm-up clicks. Predictive for scored rows: Monte Carlo over item samples (resampled by weight, S draws per slate),
p = E softmax(beta u.v_k ; c). Columns: std(log p_itemPP) and, as a diagnostic, the plug-in std(log p_MAP).
MODE=val: cut C4, rows = pool va rows (va_rowidx order). Leak-free as F24: fit/posterior use events < C4 + warm-up h_ts < T0.
  JOINT=<joint_b14.npz> OUT=<prefix> MODE=val python wolf_itempp.py
"""
import os, time, numpy as np, torch
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 3))); torch.manual_seed(0)
T0, DAY = 1737331200, 86400; NU, NI = 54456, 50000
B = float(os.environ.get('BETA', 14)); C = float(os.environ.get('CPOST', 3.5)); K = int(os.environ.get('K', 64)); S = int(os.environ.get('S', 48))
KS = float(os.environ.get('KS', 0.7)); MODE = os.environ.get('MODE', 'val'); CUT = T0 + (4 if MODE == 'val' else 7) * DAY
D_ = os.environ.get('DATA_DIR', '/home/user/cdev/data'); OUT = os.environ['OUT']
T = np.load(f'{D_}/train.npz'); T = {k: T[k] for k in T.files}
o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < CUT); eu = T['e_user'][pe].astype(np.int64)
Ce = cand[pe].astype(np.int64); Ye = yev[pe].astype(np.float32)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique((hu[m] * NI + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60)
wu = k // (NI * (1 << 22)); wi = (k // (1 << 22)) % NI
Z = np.load(os.environ['JOINT']); U = torch.from_numpy(Z['U']).float(); V = torch.from_numpy(Z['V']).float()
Un = U / U.norm(dim=1, keepdim=True).clamp(min=1e-9); Un[U.norm(dim=1) < 1e-6] = 0      # no-data users: u = 0
Vn = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
say(f'events < cut {len(pe):,}; warm {len(k):,}')
# event-level quantities at the MAP
ue = Un[torch.from_numpy(eu)]                                         # (E,8)
z = B * torch.einsum('ed,ekd->ek', ue, Vn[torch.from_numpy(Ce)])       # (E,10)
lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)
rest = lse[:, None] + torch.log1p(-torch.exp(z - lse[:, None]).clamp(max=1 - 1e-7))   # log(sum of the other 10 terms)
p = torch.exp(z - lse[:, None])
# flatten impressions, sort by item
it = Ce.ravel(); oi = np.argsort(it, kind='stable'); it_s = it[oi]
imp_u = torch.from_numpy(np.repeat(np.arange(len(pe)), 10)[oi]); imp_y = torch.from_numpy(Ye.ravel()[oi]); imp_rest = rest.ravel()[torch.from_numpy(oi)]
imp_p = p.ravel()[torch.from_numpy(oi)]
ioff = np.searchsorted(it_s, np.arange(NI + 1))
ow = np.argsort(wi, kind='stable'); wi_s = wi[ow]; wu_s = torch.from_numpy(wu[ow]); woff = np.searchsorted(wi_s, np.arange(NI + 1))
# Laplace kappa per item at the MAP direction: grad.mu + tr(H)/8 (H = B^2 sum p(1-p) u u^T over impressions)
Ui = ue[imp_u]                                                         # (n_imp, 8)
gvec = B * torch.zeros(NI, 8).index_add_(0, torch.from_numpy(it_s), (imp_y - imp_p)[:, None] * Ui) + B * torch.zeros(NI, 8).index_add_(0, torch.from_numpy(wi_s), Un[wu_s])
trH = B ** 2 * torch.zeros(NI).index_add_(0, torch.from_numpy(it_s), imp_p * (1 - imp_p) * (Ui ** 2).sum(1))
kap = np.clip(((gvec * Vn).sum(1) + trH / 8).numpy(), 0.5, None) * KS
say(f'kappa items: median {np.median(kap):.1f}, p10 {np.percentile(kap, 10):.1f}, p90 {np.percentile(kap, 90):.1f}')
rng = np.random.default_rng(0)

def vmf(mu_b, kap_b, n):
    d = 8; mm = len(kap_b); kk = np.repeat(kap_b, n); bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2); w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo)); ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo))); w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0); v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v).reshape(mm, n, d).astype(np.float32)

Smp = np.zeros((NI, S, 8), np.float32); ess = np.zeros(NI)
CH = 2000
for a in range(0, NI, CH):
    b_ = min(NI, a + CH); Sm = torch.from_numpy(vmf(Vn[a:b_].numpy(), kap[a:b_], K))      # (n,K,8)
    ll = torch.zeros(b_ - a, K)
    i0, i1 = ioff[a], ioff[b_]
    if i1 > i0:
        li = torch.from_numpy(it_s[i0:i1] - a)
        zz = B * torch.einsum('nd,nkd->nk', Ui[i0:i1], Sm[li])             # (imp,K)
        r_ = imp_rest[i0:i1][:, None]
        lli = imp_y[i0:i1][:, None] * zz - torch.logaddexp(r_, zz)
        ll.index_add_(0, li, lli)
    j0, j1 = woff[a], woff[b_]
    if j1 > j0:
        lj = torch.from_numpy(wi_s[j0:j1] - a)
        ll.index_add_(0, lj, B * torch.einsum('nd,nkd->nk', Un[wu_s[j0:j1]], Sm[lj]))
    lq = torch.from_numpy(kap[a:b_].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', Sm, Vn[a:b_])
    lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = (w / w.sum(1, keepdim=True)).numpy().astype(np.float64)
    ess[a:b_] = 1 / (w ** 2).sum(1)
    cw = np.cumsum(w, 1); cw[:, -1] = 1.0; uq = (np.arange(S)[None, :] + rng.random((b_ - a, 1))) / S      # systematic resampling
    idx = np.stack([np.searchsorted(cw[r], uq[r]) for r in range(b_ - a)])
    Smp[a:b_] = np.take_along_axis(Sm.numpy(), idx[:, :, None], 1)
say(f'item posteriors done; ESS median {np.median(ess):.1f}, p10 {np.percentile(ess, 10):.1f}')
np.save(f'{OUT}_ess.npy', ess.astype(np.float32))
# predictive on scored rows
PZ = np.load(os.environ.get('POOL', '/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')); ri = PZ['va_rowidx']
tu = torch.from_numpy(T['r_user'][ri][::10].astype(np.int64)); ti = torch.from_numpy(T['r_item'][ri].reshape(-1, 10).astype(np.int64))
nE = len(tu); pp = np.zeros((nE, 10)); pm = np.zeros((nE, 10)); Smt = torch.from_numpy(Smp)
for a in range(0, nE, 4000):
    b_ = min(nE, a + 4000); uu = Un[tu[a:b_]]; II = ti[a:b_]
    perm = torch.from_numpy(rng.permuted(np.tile(np.arange(S), ((b_ - a) * 10, 1)), axis=1)).reshape(b_ - a, 10, S)   # decouple items' sample index
    Ss = torch.gather(Smt[II], 2, perm[:, :, :, None].expand(-1, -1, -1, 8))      # (n,10,S,8)
    zz = B * torch.einsum('nd,nksd->nks', uu, Ss)
    l = torch.logsumexp(torch.cat([zz, torch.full((b_ - a, 1, S), C)], 1), 1)
    pp[a:b_] = torch.exp(zz - l[:, None, :]).mean(2).numpy()
    z1 = B * torch.einsum('nd,nkd->nk', uu, Vn[II]); l1 = torch.logsumexp(torch.cat([z1, torch.full((b_ - a, 1), C)], 1), 1)
    pm[a:b_] = torch.exp(z1 - l1[:, None]).numpy()
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
np.save(f'{OUT}_pp_va.npy', std(np.log(pp.ravel() + 1e-12))); np.save(f'{OUT}_map_va.npy', std(np.log(pm.ravel() + 1e-12)))
np.save(f'{OUT}_raw_pp.npy', pp.ravel().astype(np.float32)); np.save(f'{OUT}_raw_map.npy', pm.ravel().astype(np.float32))
from sklearn.metrics import roc_auc_score as AUC
y = PZ['y_va']; say(f'AUC itemPP {AUC(y, pp.ravel()):.5f}, MAP plug-in {AUC(y, pm.ravel()):.5f}; corr(log pp, log map) {np.corrcoef(np.log(pp.ravel()+1e-12), np.log(pm.ravel()+1e-12))[0,1]:.4f}')
