#!/usr/bin/env python3
# box4 copy of jules_cl.py (loop-jules 9ef8e4d docs/LOOP_jules/jules_cl.py) for the J6x pre-registered arms (Marsellus 08:59):
# local paths, VSRC (b14 | r25 | avg) and CENTRE (rocchio | joint) knobs; everything else verbatim.
"""jules J6: user posterior predictive under a CONDITIONAL-LOGIT (within-slate) likelihood: only events with >= 1 click, each click a
softmax choice over its 10-item slate (no outside option), warm-up clicks as + LW * beta_u u.v (as f24). V = joint-MAP b14 (fixed),
vMF IS posterior around the joint-MAP u, per-user beta_u = B exp(BUA z(log1p n)). Predictive share s_i = E_w softmax(beta_u u.v)_i over the
row's slate. Columns: jcl_<tag>: std(log s) (pure within-event by construction up to the log-sum term) and the demeaned version."""
import os, time, numpy as np, torch
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 4))); SEED = int(os.environ.get('SEED', 0)); rng = np.random.default_rng(SEED)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; MODE = os.environ.get('MODE', 'va'); CUT = T0 + {'va': 4, 'ev': 7, 'd6': 6}[MODE] * DAY
JOINT = 'box/work/wolfin/up/wolfin_joint_b14_c4.npz' if MODE in ('va', 'd6') else 'box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz'
B = float(os.environ.get('BETA', 14)); BUA = float(os.environ.get('BUA', 0)); K = int(os.environ.get('K', 96)); KS = float(os.environ.get('KS', 0.7)); LW = float(os.environ.get('LW', 1))
OUTD = 'box/work/j6x'; os.makedirs(OUTD, exist_ok=True)
T = np.load('data/train.npz'); T = {k: T[k] for k in T.files}; o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pe_all = np.flatnonzero(T['e_ts'] < CUT); nev = np.bincount(T['e_user'][pe_all].astype(np.int64), minlength=NU)
pe = pe_all[yev[pe_all].sum(1) > 0]
eu_np = T['e_user'][pe].astype(np.int64); so = np.argsort(eu_np, kind='stable'); pe = pe[so]; eu_np = eu_np[so]; eoff = np.searchsorted(eu_np, np.arange(NU + 1))
Ce = torch.from_numpy(cand[pe]); Ye = torch.from_numpy(yev[pe].astype(np.float32))
ALPHA = float(os.environ.get('ALPHA', 0))
def cdm_of(Sx, Vx):
    X = Vx[Sx]; sm = np.einsum('nid,njd->nij', X, X); o_ = ~np.eye(10, dtype=bool); c = (sm * o_).sum(2) / 9; c = c - c.mean(1, keepdims=True); return c / 0.0779
_V0 = np.load(JOINT)['V']; _V0 = _V0 / np.linalg.norm(_V0, axis=1, keepdims=True).clip(1e-12)
AC = torch.from_numpy((ALPHA * cdm_of(cand[pe], _V0)).astype(np.float32)) if ALPHA else torch.zeros(len(pe), 10)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
k = np.unique(key(hu[m], T['h_item'][m], T['h_ts'][m]))
if MODE == 'ev':
    E = np.load('data/eval.npz'); E = {kk: E[kk] for kk in E.files}
    xu = np.repeat(E['e_user'].astype(np.int64), np.diff(E['h_off'])); xts = np.repeat(E['e_ts'], np.diff(E['h_off'])); mm = E['h_ts'] < xts
    ke = np.unique(key(xu[mm], E['h_item'][mm], E['h_ts'][mm]))
    c1 = T['r_click'] == 1; kl = np.unique(key(T['r_user'][c1], T['r_item'][c1], T['e_ts'][T['r_ev'][c1]]))
    if os.environ.get('KE', '1') == '1': k = np.union1d(k, np.setdiff1d(ke, np.union1d(k, kl)))   # KE=0 (mia 12:31 check 3): eval loaded, ke branch skipped
wu = k // (NI * (1 << 22)); wi = (k // (1 << 22)) % NI
Z = np.load(JOINT); V = torch.from_numpy(Z['V']).float(); V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9); U = Z['U']
# box4 J6x arms (jules 08:46 pre-registration): VSRC b14 (joint-b14 V) | r25 (sphfit_k24_r25gb1 at the side's cut) | avg (unit mean of both);
# CENTRE rocchio = unit Rocchio over that V (clicks < cut + warm-ups), used for ALL three arms (A' / B / C)
VSRC = os.environ.get('VSRC', 'b14'); CENTRE = os.environ.get('CENTRE', 'rocchio')
MIXA = float(os.environ.get('MIXA', 0)); CAP = float(os.environ.get('CAP', 0)); ESS, WS = [], []
from scipy.special import ive
if VSRC in ('r25', 'avg'):
    R25 = np.load(f'box/work/k24r25/sphfit_c{T0 + (7 if MODE == "ev" else 4) * DAY}_k24_r25gb1.npy')   # mia 08:57: same cut convention as arm A (C4 V for va AND d6, C7 for ev)
    R25 = R25.astype(np.float32); R25 = torch.from_numpy(R25 / np.linalg.norm(R25, axis=1, keepdims=True).clip(1e-9))
    V = R25 if VSRC == 'r25' else (V + R25) / (V + R25).norm(dim=1, keepdim=True).clamp(min=1e-9)
if CENTRE == 'rocchio':
    c1 = torch.from_numpy(np.repeat(eu_np, 10)); ci_ = Ce.reshape(-1); cy = Ye.reshape(-1) > 0
    Sc = torch.zeros(NU, 8).index_add_(0, c1[cy], V[ci_[cy]])
    _wu = torch.from_numpy(k // (NI * (1 << 22))); _wi = torch.from_numpy((k // (1 << 22)) % NI)
    Sc = Sc.index_add_(0, _wu, V[_wi]); U = Sc.numpy().astype(np.float64)
Sw = torch.zeros(NU, 8).index_add_(0, torch.from_numpy(wu), V[torch.from_numpy(wi)])
nobs = nev + np.bincount(wu, minlength=NU); _ze = np.log1p(nobs); _ze = (_ze - _ze.mean()) / _ze.std(); Bu = (B * np.exp(BUA * _ze)).astype(np.float32)
mu = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9); nod = np.linalg.norm(U, axis=1) < 1e-6; mu[nod] = rng.standard_normal((nod.sum(), 8)); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
mu_t = torch.from_numpy(mu.astype(np.float32)); Bt = torch.from_numpy(Bu)
say(f'mode {MODE} B {B} BUA {BUA}: clicked events {len(pe):,}, warm-ups {len(k):,}')
# Laplace kappa under the CL likelihood
eu = torch.from_numpy(eu_np); be = Bt[eu]; Vc = V[Ce]; z = be[:, None] * torch.einsum('ed,ekd->ek', mu_t[eu], Vc); p = torch.softmax(z, 1); ny = Ye.sum(1)
mvec = (p[:, :, None] * Vc).sum(1)
g = torch.zeros(NU, 8).index_add_(0, eu, be[:, None] * ((Ye[:, :, None] * Vc).sum(1) - ny[:, None] * mvec)) + LW * Bt[:, None] * Sw
trH = torch.zeros(NU).index_add_(0, eu, be ** 2 * ny * ((p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1)))
kap = np.clip(((g * mu_t).sum(1) + trH / 8).numpy(), 0.5, 4000) * KS; del z, p, Vc, mvec
say(f'kappa median {np.median(kap):.1f}')
def vmf(mu_b, kap_b, n):
    d = 8; mm = len(kap_b); kk = np.repeat(kap_b, n); bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2); w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo)); ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo))); w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0); v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v).reshape(mm, n, d).astype(np.float32)
if MODE in ('va', 'd6'):
    PZ = np.load('adx/pool_rg/pool_r6_rg.npz'); ri = PZ['va_rowidx'] if MODE == 'va' else np.load('../box4_r98/d6/box5_d6_rows.npy'); y = PZ['y_va'] if MODE == 'va' else T['r_click'][ri]
    if MODE == 'd6': assert (T['e_ts'][T['r_ev'][ri]] >= CUT).all(), 'd6 rows before C6'   # mia 09:01
    vu = T['r_user'][ri].astype(np.int64); vi = T['r_item'][ri].astype(np.int64)
else:
    vu = E['r_user'].astype(np.int64); vi = E['r_item'].astype(np.int64)
assert (vu.reshape(-1, 10) == vu.reshape(-1, 10)[:, :1]).all(), 'rows not in event blocks of 10'
eu_v = vu[::10]; Vv = V[torch.from_numpy(vi.reshape(-1, 10))]; share = np.zeros((len(eu_v), 10), np.float64); plug = np.zeros_like(share); emax = np.zeros(len(eu_v)); ecos = np.zeros_like(share); esm = np.zeros(len(eu_v))
ev_order = np.argsort(eu_v, kind='stable')
users = np.unique(eu_v)
for s0 in range(0, len(users), 3000):
    us = users[s0:s0 + 3000]; loc = np.full(NU, -1); loc[us] = np.arange(len(us))
    if MIXA > 0:   # Lee 19 defensive mixture (jules 09:12): K - nU vMF draws + nU uniform-sphere draws
        nU = int(round(MIXA * K)); Su = rng.standard_normal((len(us), nU, 8)); Su /= np.linalg.norm(Su, axis=2, keepdims=True)
        S = torch.from_numpy(np.concatenate([vmf(mu[us], kap[us], K - nU), Su.astype(np.float32)], 1))
    else:
        S = torch.from_numpy(vmf(mu[us], kap[us], K))
    ev = np.concatenate([np.arange(eoff[u], eoff[u + 1]) for u in us]); lu = torch.from_numpy(loc[eu_np[ev]]); bu = Bt[torch.from_numpy(us)]
    zz = bu[lu][:, None, None] * torch.einsum('ekd,eid->eki', S[lu], V[Ce[ev]]) + AC[ev][:, None, :]
    lle = (Ye[ev][:, None, :] * zz).sum(2) - Ye[ev].sum(1)[:, None] * torch.logsumexp(zz, 2)
    ll = torch.zeros(len(us), K).index_add_(0, lu, lle) + LW * bu[:, None] * torch.einsum('nkd,nd->nk', S, Sw[us])
    lq = torch.from_numpy(kap[us].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', S, mu_t[us])
    if MIXA > 0:   # log[(1-a) vMF(u; mu, kap) + a Unif(S^7)], vMF log-normaliser C_8(kap) = 3 log kap - 4 log 2pi - log I_3(kap)
        kk = kap[us].astype(np.float64); logC = 3 * np.log(kk) - 4 * np.log(2 * np.pi) - (np.log(ive(3, kk)) + kk)
        lv = lq.double() + torch.from_numpy(logC)[:, None]; lu_ = torch.full_like(lv, -np.log(np.pi ** 4 / 3))   # |S^7| = pi^4 / 3
        lq = torch.logaddexp(np.log(1 - MIXA) + lv, np.log(MIXA) + lu_).float()
    lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
    ESS.append((1.0 / (w.double() ** 2).sum(1)).numpy()); WS.append(w[:200].double().numpy())   # diagnostics on the raw normalised weights
    if CAP > 0:
        w = torch.clamp(w, max=CAP / w.shape[1]); w = w / w.sum(1, keepdim=True)
    vr = np.flatnonzero(np.isin(eu_v, us)); lv = torch.from_numpy(loc[eu_v[vr]])
    zv = bu[lv][:, None, None] * torch.einsum('nkd,nid->nki', S[lv], Vv[vr])
    share[vr] = (w[lv][:, :, None] * torch.softmax(zv, 2)).sum(1).numpy()
    cs = zv / bu[lv][:, None, None]; emax[vr] = (w[lv] * cs.max(2).values).sum(1).numpy(); ecos[vr] = (w[lv][:, :, None] * cs).sum(1).numpy()
    esm[vr] = (w[lv] * torch.logsumexp(zv, 2)).sum(1).numpy()
    plug[vr] = torch.softmax(bu[lv][:, None] * torch.einsum('nd,nid->ni', mu_t[torch.from_numpy(eu_v[vr])], Vv[vr]), 1).numpy()
ls = np.log(share + 1e-12); dm = ls - ls.mean(1, keepdims=True)
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
tg = ('noke_' if os.environ.get('KE', '1') != '1' else '') + f'{VSRC}_{CENTRE}' + (f'_mix{MIXA:g}_cap{CAP:g}' if MIXA else '') + f'_b{B:g}' + (f'_bua{BUA:g}' if BUA else '') + (f'_lw{LW:g}' if LW != 1 else '') + (f'_al{ALPHA:g}' if ALPHA else '') + (f'_s{SEED}' if SEED else '')
np.save(f'{OUTD}/jcl_{tg}_{MODE}.npy', std(dm.ravel())); np.save(f'{OUTD}/jclraw_{tg}_{MODE}.npy', share.ravel().astype(np.float32))
np.save(f'{OUTD}/jmax_{tg}_{MODE}.npy', std(np.repeat(emax, 10))); np.save(f'{OUTD}/jlse_{tg}_{MODE}.npy', std(np.repeat(esm, 10)))
np.save(f'{OUTD}/jgap_{tg}_{MODE}.npy', std((ecos - emax[:, None]).ravel()))
msg = f'saved jcl_{tg}_{MODE}'
from scipy.stats import genpareto
_ess = np.concatenate(ESS); _W = np.concatenate(WS); _M = int(min(_W.shape[1] / 5, 3 * np.sqrt(_W.shape[1]))); _kh = []
for _w in _W[:400]:
    _s = np.sort(_w); _t = _s[-_M - 1]; _x = _s[-_M:] - _t
    try: _kh.append(genpareto.fit(_x, floc=0)[0])
    except Exception: pass
_kh = np.array(_kh); msg += f'; ESS median {np.median(_ess):.1f} (of {K}); PSIS k-hat (n={len(_kh)} users) median {np.median(_kh):.3f}, share > 0.7 {(_kh > 0.7).mean():.3f}' 
if MODE in ('va', 'd6'):
    from sklearn.metrics import roc_auc_score as AUC
    yy = y.reshape(-1, 10); hc = yy.sum(1) > 0
    def within(sc):
        return np.mean([AUC(yy[i], sc[i]) for i in np.flatnonzero(hc & (yy.sum(1) < 10))[:20000]])
    msg += f'; within-AUC PP {within(share):.5f} plug {within(plug):.5f}'
say(msg)
