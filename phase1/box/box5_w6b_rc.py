#!/usr/bin/env python3
"""box5 R188 (W6b regression calibration, pre-registered 18:3x): = loop-wolf docs/LOOP_wolf/diag/wolf_logitpp.py with ONLY repo paths, START=<joint npz>
(start U/V/a from the shipped joint, then refit OUTER blocks) and RC=1 (V-block uses Ucal = A8(kappa_u) U/|U|, kappa_u by the builder's own Laplace formula
at the current fit, before each V-block). RC=0 = the paired control (same refit, no calibration).
W6 user posterior predictive under a ROW-BINARY logistic joint model (Wolf; direction 2: a different likelihood from F24's MNL).
Model: P(click_row) = sigmoid(a + BL * u.v), users and items on the unit ball of R^8, every impression a Bernoulli row (no slate
competition, no outside option); warm-up history clicks as positive rows. Joint MAP by alternating FISTA blocks (as fm_b2_joint),
start V = the joint b14 MNL V; global a refit each outer step. User posterior: vMF Laplace proposal around u_MAP, importance
weights = Bernoulli likelihood of the user's rows + warm-ups; predictive p = E_w sigmoid(a + BL u.v) per val row.
Column: std(logit p_PP) (+ plug-in for reference). Leak-free: events < C4 + warm-up h_ts < T0.
"""
import os, time, numpy as np, torch
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 3))); rng = np.random.default_rng(int(os.environ.get('SEED', 0))); SA = float(os.environ.get('SA', 0)); SB = float(os.environ.get('SB', 0)); BUA = float(os.environ.get('BUA', 0))
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; MODE = os.environ.get('MODE', 'va'); CUT = T0 + (4 if MODE == 'va' else 7) * DAY
if MODE == 'rows': CUT = T0 + int(float(os.environ['CUTDAY']) * DAY)   # R152-style fresh cut: score train rows ROWS (first events after CUT)
JOINT = os.environ.get('JOINT', '/home/user/work/wolfin/wolfin_joint_b14_c4.npz' if MODE == 'va' else '/home/user/work/wolfin/wolfin_joint_ev_b14_c7.npz')
BL = float(os.environ.get('BL', 6)); K = int(os.environ.get('K', 96)); KS = float(os.environ.get('KS', 0.7)); OUTER = int(os.environ.get('OUTER', 4))
OUTD = os.environ.get('OUTD', 'box/work/w6rc'); RC = int(os.environ.get('RC', 0)); START = os.environ.get('START', ''); os.makedirs(OUTD, exist_ok=True)
T = np.load('data/train.npz'); T = {k: T[k] for k in T.files}; o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < CUT); eu_np = np.repeat(T['e_user'][pe].astype(np.int64), 10)
ru = torch.from_numpy(eu_np); rI = torch.from_numpy(cand[pe].ravel()); ry = torch.from_numpy(yev[pe].ravel().astype(np.float32))
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
k = np.unique(key(hu[m], T['h_item'][m], T['h_ts'][m]))
if MODE == 'ev':   # eval histories strictly before their own event, deduped vs train warm-ups and labelled train clicks (fm_a2_joint ev)
    E = np.load('data/eval.npz'); E = {kk: E[kk] for kk in E.files}
    xu = np.repeat(E['e_user'].astype(np.int64), np.diff(E['h_off'])); xts = np.repeat(E['e_ts'], np.diff(E['h_off'])); mm = E['h_ts'] < xts
    ke = np.unique(key(xu[mm], E['h_item'][mm], E['h_ts'][mm]))
    c1 = T['r_click'] == 1; kl = np.unique(key(T['r_user'][c1], T['r_item'][c1], T['e_ts'][T['r_ev'][c1]]))
    k = np.union1d(k, np.setdiff1d(ke, np.union1d(k, kl)))
say(f'mode {MODE}: events < cut {len(pe):,}, warm-up keys {len(k):,}, start V {JOINT}')
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
# all rows incl. warm-ups as (user, item, y)
AU = torch.cat([ru, wu]); AI = torch.cat([rI, wi]); AY = torch.cat([ry, torch.ones(len(wu))])
_ev = torch.bincount(ru, minlength=NU).numpy() / 10.0; _wk = torch.bincount(wu, minlength=NU).numpy(); _ck = torch.zeros(NU).index_add_(0, ru, ry).numpy()
ZM = os.environ.get('ZMODE', 'all'); _l = np.log1p({'all': _ev + _wk, 'events': _ev, 'warm': _wk, 'clicks': _ck + _wk}[ZM])
ZU = ((_l - _l.mean()) / _l.std()).astype(np.float32); BUF = torch.from_numpy(np.exp(BUA * ZU).astype(np.float32))   # per-user beta factor (R146)
WW = float(os.environ.get('W_WARM', 1)); AW = torch.cat([torch.ones(len(ru)), torch.full((len(wu),), WW)])
nU = torch.bincount(AU, minlength=NU).float(); nI = torch.bincount(AI, minlength=NI).float()
V = torch.from_numpy(np.load(os.environ['VFIX']) if os.environ.get('VFIX') else (np.load(JOINT) if JOINT.endswith('.npy') else np.load(JOINT)['V'])).float(); V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
S0 = torch.zeros(NU, 8).index_add_(0, AU, AY[:, None] * V[AI]); U = S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)
a = float(np.log(AY.mean() / (1 - AY.mean())))
if START:
    _st = np.load(START); U = torch.from_numpy(_st['U']).float(); V = torch.from_numpy(_st['V']).float(); a = float(_st['a']); say(f'START {START}: a {a:.3f}, mean |u| {U.norm(dim=1).mean():.3f}')
nU = torch.zeros(NU).index_add_(0, AU, AW); nI = torch.zeros(NI).index_add_(0, AI, AW)
BI_S = float(os.environ.get('BI_S', 0)); bI = torch.zeros(NI); AUFIT = float(os.environ.get('AUFIT', 0)); aU = torch.zeros(NU)
Lu = BL ** 2 * (0.25 * nU + 1e-3); Li = BL ** 2 * (0.25 * nI + 1e-3)
def step(U, V, which, a, iters=100):
    X = (U if which == 'u' else V).clone(); Xp = X.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = X + ((tk - 1) / tn) * (X - Xp); tk = tn
        Uc, Vc = (Yb, V) if which == 'u' else (U, Yb)
        r = AW * (AY - torch.sigmoid(a + aU[AU] + bI[AI] + BL * (Uc[AU] * Vc[AI]).sum(1)))
        if which == 'u': g = BL * torch.zeros(NU, 8).index_add_(0, AU, r[:, None] * Vc[AI]); Xn = Yb + g / Lu[:, None]
        else: g = BL * torch.zeros(NI, 8).index_add_(0, AI, r[:, None] * Uc[AU]); Xn = Yb + g / Li[:, None]
        Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True), min=1.0); Xp, X = X, Xn
    return X
TAG = ('rc' if RC else 'rc0') + ('_st' if START else '') + f'_bl{BL:g}' + {'va': '', 'ev': '_ev'}.get(MODE, '_c' + os.environ.get('CUTDAY', '')) + os.environ.get('JSFX', os.environ.get('SFX', ''))
CACHE = f'{OUTD}/logit_{TAG}.npz'
if os.path.exists(CACHE):
    _z = np.load(CACHE); U = torch.from_numpy(_z['U']); V = torch.from_numpy(_z['V']); a = float(_z['a']); bI = torch.from_numpy(_z['bI']) if 'bI' in _z.files else torch.zeros(NI); say('loaded', CACHE)
else:
    for it in range(OUTER):
        U = step(U, V, 'u', a)
        if not os.environ.get('VFIX'):
            if RC:   # regression calibration: item block sees A8(kappa_u) * unit(U), kappa_u = Laplace at the current fit (lines 79-81 formula)
                from scipy.special import ive as _ive
                _Vn = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9); _mu = U / U.norm(dim=1, keepdim=True).clamp(min=1e-9)
                _p = torch.sigmoid(a + bI[AI] + BL * (_mu[AU] * _Vn[AI]).sum(1))
                _g = BL * torch.zeros(NU, 8).index_add_(0, AU, (AW * (AY - _p))[:, None] * _Vn[AI]); _tr = BL ** 2 * torch.zeros(NU).index_add_(0, AU, AW * _p * (1 - _p) * (_Vn[AI] ** 2).sum(1))
                _k = np.clip(((_g * _mu).sum(1) + _tr / 8).numpy(), 0.5, None) * KS; _A = (_ive(4, _k) / _ive(3, _k)).astype(np.float32)
                Ucal = _mu * torch.from_numpy(_A)[:, None]; say(f'  RC outer {it}: kappa median {np.median(_k):.1f}, A8 median {np.median(_A):.3f}')
                V = step(Ucal, V, 'v', a)
            else:
                V = step(U, V, 'v', a)
        for _ in range(20):   # refit a by Newton
            p = torch.sigmoid(a + aU[AU] + bI[AI] + BL * (U[AU] * V[AI]).sum(1)); a += float((AW * (AY - p)).sum() / (AW * p * (1 - p)).sum())
            if AUFIT > 0:
                gU = torch.zeros(NU).index_add_(0, AU, AW * (AY - p)) - aU / AUFIT ** 2; hU = torch.zeros(NU).index_add_(0, AU, AW * p * (1 - p)) + 1 / AUFIT ** 2
                aU = aU + gU / hU; aU = aU - aU.mean()
            if BI_S > 0:
                gI = torch.zeros(NI).index_add_(0, AI, AW * (AY - p)) - bI / BI_S ** 2; hI = torch.zeros(NI).index_add_(0, AI, AW * p * (1 - p)) + 1 / BI_S ** 2
                bI = bI + gI / hI
        ll = (AY * torch.log(p + 1e-9) + (1 - AY) * torch.log(1 - p + 1e-9)).mean()
        say(f'outer {it}: a {a:.3f}, mean ll {ll:.5f}, mean |u| {U.norm(dim=1).mean():.3f}')

    np.savez(CACHE, U=U.numpy(), V=V.numpy(), a=a, bI=bI.numpy(), aU=aU.numpy())
Vn = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9); Un_ = U / U.norm(dim=1, keepdim=True).clamp(min=1e-9)
nod = (U.norm(dim=1) < 1e-6).numpy(); mu = Un_.numpy().copy(); mu[nod] = rng.standard_normal((nod.sum(), 8)); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
mu_t = torch.from_numpy(mu.astype(np.float32))
# Laplace kappa: grad.mu + tr(H)/8 at mu
p = torch.sigmoid(a + bI[AI] + BL * (mu_t[AU] * Vn[AI]).sum(1))
g = BL * torch.zeros(NU, 8).index_add_(0, AU, (AW * (AY - p))[:, None] * Vn[AI]); trH = BL ** 2 * torch.zeros(NU).index_add_(0, AU, AW * p * (1 - p) * (Vn[AI] ** 2).sum(1))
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
oa = torch.from_numpy(np.argsort(AU.numpy(), kind='stable')); AUs, AIs, AYs, AWs = AU[oa], AI[oa], AY[oa], AW[oa]; off = np.searchsorted(AUs.numpy(), np.arange(NU + 1))
if MODE == 'rows':
    ri = np.load(os.environ['ROWS']); assert (T['e_ts'][T['r_ev'][ri]] >= CUT).all(); y = T['r_click'][ri]
    vu = T['r_user'][ri].astype(np.int64); vi = torch.from_numpy(T['r_item'][ri].astype(np.int64))
elif MODE == 'va':
    PZ = np.load('adx/pool_rg/pool_r6_rg.npz'); ri = PZ['va_rowidx']; y = PZ['y_va']
    vu = T['r_user'][ri].astype(np.int64); vi = torch.from_numpy(T['r_item'][ri].astype(np.int64))
else:   # eval.npz row order (the OFF convention)
    vu = E['r_user'].astype(np.int64); vi = torch.from_numpy(E['r_item'].astype(np.int64))
need = np.unique(vu); pred = np.zeros(len(vu)); plug = np.zeros(len(vu))
vo = np.argsort(vu, kind='stable'); vus = vu[vo]; voff = np.searchsorted(vus, np.arange(NU + 1))
for s in range(0, len(need), 3000):
    us = need[s:s + 3000]; ut_ = torch.from_numpy(us); Sm = torch.from_numpy(vmf(mu[us], kap[us], K))                  # (n,K,8)
    loc = np.full(NU, -1); loc[us] = np.arange(len(us))
    rows = np.concatenate([np.arange(off[u], off[u + 1]) for u in us]); lu = torch.from_numpy(loc[AUs.numpy()[rows]])
    Au = torch.from_numpy((a + SA * rng.standard_normal((len(us), K))).astype(np.float32))
    Bu = torch.from_numpy(np.exp(SB * rng.standard_normal((len(us), K)) - SB ** 2 / 2).astype(np.float32)) if SB > 0 else torch.ones(len(us), K)
    Bu = Bu * BUF[ut_][:, None]
    zz = Au[lu] + bI[AIs[rows]][:, None] + BL * Bu[lu] * torch.einsum('rd,rkd->rk', Vn[AIs[rows]], Sm[lu])
    lli = AYs[rows][:, None] * torch.nn.functional.logsigmoid(zz) + (1 - AYs[rows])[:, None] * torch.nn.functional.logsigmoid(-zz)
    ll = torch.zeros(len(us), K).index_add_(0, lu, AWs[rows][:, None] * lli)
    lq = torch.from_numpy(kap[us].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', Sm, mu_t[us])
    lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
    vr = np.concatenate([vo[voff[u]:voff[u + 1]] for u in us]); lv = torch.from_numpy(loc[vu[vr]])
    zv = Au[lv] + bI[vi[vr]][:, None] + BL * Bu[lv] * torch.einsum('rd,rkd->rk', Vn[vi[vr]], Sm[lv])
    pred[vr] = (w[lv] * torch.sigmoid(zv)).sum(1).numpy()
    plug[vr] = torch.sigmoid(a + bI[vi[vr]] + BL * (Un_[torch.from_numpy(vu[vr])] * Vn[vi[vr]]).sum(1)).numpy()
from sklearn.metrics import roc_auc_score as AUC
lg = lambda p: np.log(p + 1e-9) - np.log(1 - p + 1e-9); std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
sx = {'va': '_va', 'ev': '_ev'}.get(MODE, '_' + MODE + os.environ.get('CUTDAY', '')); tg = ('rc' if RC else 'rc0') + f'_bl{BL:g}' + (f'_sa{SA:g}' if SA else '') + (f'_bi{BI_S:g}' if BI_S else '') + (f'_sb{SB:g}' if SB else '') + (f'_auf{AUFIT:g}' if AUFIT else '') + (f'_bua{BUA:g}' if BUA else '') + (f'_z{ZM}' if ZM != 'all' else '') + (f'_ks{KS:g}' if KS != 0.7 else '') + os.environ.get('SFX', '')
np.save(f'{OUTD}/w6_pp_{tg}{sx}.npy', std(lg(pred))); np.save(f'{OUTD}/w6_plug_{tg}{sx}.npy', std(lg(plug)))
np.save(f'{OUTD}/w6_raw_{tg}{sx}.npz.npy', np.stack([pred, plug]).astype(np.float32))
say(f'saved {tg}{sx}: rows {len(pred):,}, mean p PP {pred.mean():.4f}, plug {plug.mean():.4f}' + (f'; AUC PP {AUC(y, pred):.5f}, plug-in {AUC(y, plug):.5f}' if MODE in ('va', 'rows') else ''))
