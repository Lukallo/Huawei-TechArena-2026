#!/usr/bin/env python3
"""R3.1 (Wolf discoverer round 3): user posterior predictive under the row-binary logistic joint model (W6b) with a THIRD
likelihood structure: an EVENT-LEVEL random intercept a_e ~ N(0, SE^2) integrated out per slate (Gauss-Hermite, Q nodes), i.e.
rows inside one slate are exchangeable-correlated: a no-click slate can be explained by a low a_e instead of pushing u away from
all 10 items, a clicked slate is read mostly through its within-slate contrast. SE = 0 is W6b exactly. Optional per-user slope
sampled jointly (BL_u = BL exp(SB xi), xi ~ N(0,1)) and a global repeat term GAMMA * rep_j in z (fit-free, predictive + posterior).
Re-uses the cached logistic joint MAP (U, V, a) from wolf_logitpp.py (JOINT=/home/user/work/w6/logit_bl5_wf_s0.npz, BL 5): the
vMF Laplace proposal is built around the cached U; IS weights use the new likelihood. Leak-free: events < C4 + warm-ups h_ts < T0.
Column: std(logit p_PP) per val row, pool va_rowidx order -> /home/user/work/disc3/<tag>_va.npy.
"""
import os, time, numpy as np, torch
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 2))); SEED = int(os.environ.get('SEED', 0)); rng = np.random.default_rng(SEED)
SA = float(os.environ.get('SA', 0.5)); SE = float(os.environ.get('SE', 0.8)); SB = float(os.environ.get('SB', 0)); GAMMA = float(os.environ.get('GAMMA', 0))
Q = int(os.environ.get('Q', 5)); K = int(os.environ.get('K', 96)); KS = float(os.environ.get('KS', 0.7)); BL = float(os.environ.get('BL', 5)); CH = int(os.environ.get('CH', 1000))
WARM_RE = int(os.environ.get('WARM_RE', 1))   # 1: warm-up singleton rows also get the a_e integral; 0: plain Bernoulli
MODE = os.environ.get('MODE', 'va'); T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; CUT = T0 + (4 if MODE == 'va' else 7) * DAY
JOINT = os.environ.get('JOINT', '/home/user/work/w6/logit_bl5_wf_s0.npz' if MODE == 'va' else '/home/user/work/w6/logit_bl5_ev_wf_s0.npz'); OUTD = os.environ.get('OUTD', '/home/user/work/disc3'); os.makedirs(OUTD, exist_ok=True)
TAG = os.environ.get('TAG', f'r31_se{SE:g}_sa{SA:g}' + (f'_sb{SB:g}' if SB else '') + (f'_g{GAMMA:g}' if GAMMA else '') + ('' if WARM_RE else '_nowre') + f'_s{SEED}')
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}; o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < CUT); NE = len(pe)
eu_np = np.repeat(T['e_user'][pe].astype(np.int64), 10); ev_np = np.repeat(np.arange(NE), 10)
rI_np = cand[pe].ravel(); ry_np = yev[pe].ravel().astype(np.float32)
hoff, hitem, hts = T['h_off'], T['h_item'].astype(np.int64), T['h_ts']
def rep_flag(ev_idx, items):
    """1 if items[r] is in the history of event ev_idx[r] (padded history as given at prediction time)."""
    hl = np.diff(hoff); he = np.repeat(np.arange(len(hl)), hl)
    hk = np.unique(he.astype(np.int64) * NI + hitem); rk = ev_idx.astype(np.int64) * NI + items
    return np.isin(rk, hk).astype(np.float32)
rrep_np = rep_flag(pe[ev_np], rI_np) if GAMMA else np.zeros(len(rI_np), np.float32)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(hoff)); m = hts < T0
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
k = np.unique(key(hu[m], hitem[m], hts[m]))
if MODE == 'ev':   # eval histories strictly before their own event, deduped vs train warm-ups and labelled train clicks (as wolf_logitpp ev)
    EV = np.load('/home/user/cdev/data/eval.npz'); EV = {kk: EV[kk] for kk in EV.files}
    xu = np.repeat(EV['e_user'].astype(np.int64), np.diff(EV['h_off'])); xts = np.repeat(EV['e_ts'], np.diff(EV['h_off'])); mm = EV['h_ts'] < xts
    ke = np.unique(key(xu[mm], EV['h_item'][mm].astype(np.int64), EV['h_ts'][mm]))
    c1 = T['r_click'] == 1; kl = np.unique(key(T['r_user'][c1], T['r_item'][c1].astype(np.int64), T['e_ts'][T['r_ev'][c1]]))
    k = np.union1d(k, np.setdiff1d(ke, np.union1d(k, kl)))
wu_np = k // (NI * (1 << 22)); wi_np = (k // (1 << 22)) % NI
say(f'mode {MODE}: events < cut {NE:,}, warm-up keys {len(k):,}, repeat rows {int(rrep_np.sum()):,}; SE {SE} SA {SA} SB {SB} GAMMA {GAMMA} Q {Q} K {K} seed {SEED}')
AU = np.concatenate([eu_np, wu_np]); AI = np.concatenate([rI_np, wi_np]); AY = np.concatenate([ry_np, np.ones(len(wu_np), np.float32)])
AE = np.concatenate([ev_np, NE + np.arange(len(wu_np))]); AREP = np.concatenate([rrep_np, np.zeros(len(wu_np), np.float32)])
AISW = np.concatenate([np.zeros(len(eu_np), bool), np.ones(len(wu_np), bool)])   # warm-up row flag
Z = np.load(JOINT); U = torch.from_numpy(Z['U']).float(); V = torch.from_numpy(Z['V']).float(); a = float(Z['a'])
Vn = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9); Un_ = U / U.norm(dim=1, keepdim=True).clamp(min=1e-9)
nod = (U.norm(dim=1) < 1e-6).numpy(); mu = Un_.numpy().copy(); mu[nod] = rng.standard_normal((nod.sum(), 8)); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
mu_t = torch.from_numpy(mu.astype(np.float32))
AUt, AIt, AYt = torch.from_numpy(AU), torch.from_numpy(AI), torch.from_numpy(AY)
# Laplace kappa at mu under the plain logistic likelihood (proposal only; IS corrects)
p = torch.sigmoid(a + BL * (mu_t[AUt] * Vn[AIt]).sum(1))
g = BL * torch.zeros(NU, 8).index_add_(0, AUt, (AYt - p)[:, None] * Vn[AIt]); trH = BL ** 2 * torch.zeros(NU).index_add_(0, AUt, p * (1 - p) * (Vn[AIt] ** 2).sum(1))
kap = np.clip(((g * mu_t).sum(1) + trH / 8).numpy(), 0.5, None) * KS
say(f'kappa users median {np.median(kap):.1f}')
def vmf(mu_b, kap_b, n):
    d = 8; mm = len(kap_b); kk = np.repeat(kap_b, n); bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2); w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo)); ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo))); w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0); v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v).reshape(mm, n, d).astype(np.float32)
# Gauss-Hermite (probabilists') nodes for a_e ~ N(0, SE^2)
xg, wg = np.polynomial.hermite_e.hermegauss(Q); xg = (xg * SE).astype(np.float32); lwg = torch.from_numpy(np.log(wg / wg.sum()).astype(np.float32))
xg_t = torch.from_numpy(xg)
oa = np.argsort(AU, kind='stable'); AUs, AIs, AYs, AEs, AREPs, AWs = AU[oa], AI[oa], AY[oa], AE[oa], AREP[oa], AISW[oa]; off = np.searchsorted(AUs, np.arange(NU + 1))
AIs_t, AYs_t, AREPs_t = torch.from_numpy(AIs), torch.from_numpy(AYs), torch.from_numpy(AREPs)
if MODE == 'va':
    PZ = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = PZ['va_rowidx']; y = PZ['y_va']
    vu = T['r_user'][ri].astype(np.int64); vi_np = T['r_item'][ri].astype(np.int64)
    vrep = torch.from_numpy(rep_flag(T['r_ev'][ri], vi_np) if GAMMA else np.zeros(len(ri), np.float32))
else:   # eval.npz row order (the OFF convention); GAMMA unsupported here
    assert GAMMA == 0; vu = EV['r_user'].astype(np.int64); vi_np = EV['r_item'].astype(np.int64); vrep = torch.zeros(len(vu))
vi = torch.from_numpy(vi_np)
need = np.unique(vu); pred = np.zeros(len(vu)); qpp = np.zeros(len(vu)); ess = np.zeros(NU)
vo = np.argsort(vu, kind='stable'); vus = vu[vo]; voff = np.searchsorted(vus, np.arange(NU + 1))
def loglik_rows(zz, yy):
    return yy[:, None] * torch.nn.functional.logsigmoid(zz) + (1 - yy)[:, None] * torch.nn.functional.logsigmoid(-zz)
for s in range(0, len(need), CH):
    us = need[s:s + CH]; n = len(us); Sm = torch.from_numpy(vmf(mu[us], kap[us], K))                  # (n,K,8)
    loc = np.full(NU, -1); loc[us] = np.arange(n)
    rows = np.concatenate([np.arange(off[u], off[u + 1]) for u in us]); lu_np = loc[AUs[rows]]; lu = torch.from_numpy(lu_np)
    Au = torch.from_numpy((a + SA * rng.standard_normal((n, K))).astype(np.float32))
    Bk = torch.from_numpy((BL * np.exp(SB * rng.standard_normal((n, K)))).astype(np.float32)) if SB else None
    dot = torch.einsum('rd,rkd->rk', Vn[AIs_t[rows]], Sm[lu])
    zz = Au[lu] + (Bk[lu] * dot if SB else BL * dot) + GAMMA * AREPs_t[rows][:, None]
    yy = AYs_t[rows]
    if SE > 0:
        ev_loc, ev_inv = np.unique(AEs[rows], return_inverse=True); ne = len(ev_loc); ev_inv_t = torch.from_numpy(ev_inv)
        # per-event user index
        ev_user = torch.from_numpy(lu_np[np.unique(ev_inv, return_index=True)[1]])
        z3 = zz[:, :, None] + xg_t                                                  # (R,K,Q)
        ll3 = yy[:, None, None] * torch.nn.functional.logsigmoid(z3) + (1 - yy)[:, None, None] * torch.nn.functional.logsigmoid(-z3)
        del z3
        if WARM_RE == 0:
            # warm-up rows: plain Bernoulli (same value on every node) so the logsumexp over nodes returns it
            wrow = torch.from_numpy(AWs[rows])
            if wrow.any(): ll3[wrow] = loglik_rows(zz[wrow], yy[wrow])[:, :, None].expand(-1, -1, Q)
        evll = torch.zeros(ne, K, Q).index_add_(0, ev_inv_t, ll3)                   # (ne,K,Q)
        lle = torch.logsumexp(evll + lwg, dim=2)                                    # (ne,K)
        ll = torch.zeros(n, K).index_add_(0, ev_user, lle)
        del ll3, evll
    else:
        ll = torch.zeros(n, K).index_add_(0, lu, loglik_rows(zz, yy))
    lq = torch.from_numpy(kap[us].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', Sm, mu_t[us])
    lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
    ess[us] = (1.0 / (w ** 2).sum(1)).numpy()
    vr = np.concatenate([vo[voff[u]:voff[u + 1]] for u in us]); lv = torch.from_numpy(loc[vu[vr]])
    dv = torch.einsum('rd,rkd->rk', Vn[vi[vr]], Sm[lv])
    zv = Au[lv] + (Bk[lv] * dv if SB else BL * dv) + GAMMA * vrep[vr][:, None]
    if SE > 0: pv = (torch.exp(lwg) * torch.sigmoid(zv[:, :, None] + xg_t)).sum(2)
    else: pv = torch.sigmoid(zv)
    pred[vr] = (w[lv] * pv).sum(1).numpy()
    # R3.3 hybrid: condition the row-binary predictive on "at most one click in the slate" (a data fact): per posterior sample
    # P(j | <= 1 click) = odds_j / (1 + sum_m odds_m), i.e. an MNL with utilities z_j and outside utility 0. Val = one event per user.
    assert len(vr) == 10 * n and (vu[vr].reshape(n, 10) == vu[vr].reshape(n, 10)[:, :1]).all()
    z3 = zv.view(n, 10, K) if SE == 0 else zv.view(n, 10, K)[:, :, :, None] + xg_t                      # (n,10,K[,Q])
    lse = torch.logsumexp(torch.cat([z3, torch.zeros_like(z3[:, :1])], dim=1), dim=1, keepdim=True)   # outside utility 0
    q3 = torch.exp(z3 - lse)
    if SE > 0: q3 = (torch.exp(lwg) * q3).sum(3)
    qpp[vr] = (w.view(n, 1, K) * q3).sum(2).reshape(-1).numpy()
    if s % (10 * CH) == 0: say(f'  users {s:,}/{len(need):,}')
from sklearn.metrics import roc_auc_score as AUC
lg = lambda p: np.log(p + 1e-9) - np.log(1 - p + 1e-9); std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
sx = '_va' if MODE == 'va' else '_ev'
np.save(f'{OUTD}/{TAG}{sx}.npy', std(lg(pred))); np.save(f'{OUTD}/{TAG}_mnl{sx}.npy', std(np.log(qpp + 1e-9)))
say(f'saved {OUTD}/{TAG}{sx}.npy: rows {len(pred):,}, mean p {pred.mean():.4f}, ESS median {np.median(ess[need]):.1f}; hybrid q mean {qpp.mean():.4f}, '
    f'corr(log q, logit p) {np.corrcoef(np.log(qpp + 1e-9), lg(pred))[0, 1]:.4f}' + (f'; AUC alone p {AUC(y, pred):.5f}, q {AUC(y, qpp):.5f}' if MODE == 'va' else ''))
