#!/usr/bin/env python3
"""jules: user posterior-predictive offsets under row-binary joint models (generalises wolf_logitpp.py, loop-wolf).
LINK = logit | probit | cloglog ; BL scale; SA = per-user intercept a_u ~ N(a, SA^2) integrated in the IS posterior (W6b: BL 5 SA 0.5)
TDF > 0: a_u ~ a + SA * t_TDF (heavier tail); BUA: per-user beta_u = BL * exp(BUA * z(log1p n_u)) (R146 schedule, n = rows events + warm-ups)
in posterior + predictive. Joint MAP (FISTA, unit ball, global a) cached per (LINK, BL, side). Column: std(logit p_PP)."""
import os, time, numpy as np, torch
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 4))); SEED = int(os.environ.get('SEED', 0)); rng = np.random.default_rng(SEED)
SA = float(os.environ.get('SA', 0.5)); TDF = float(os.environ.get('TDF', 0)); BUA = float(os.environ.get('BUA', 0)); LINK = os.environ.get('LINK', 'logit')
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; MODE = os.environ.get('MODE', 'va'); CUT = T0 + {'va': 4, 'ev': 7, 'c3': 3}[MODE] * DAY
JOINT = '/home/user/work/in/wolfin_joint_b14_c4.npz' if MODE == 'va' else '/home/user/work/in/wolfin_joint_ev_b14_c7.npz'
BL = float(os.environ.get('BL', 5)); K = int(os.environ.get('K', 96)); KS = float(os.environ.get('KS', 0.7)); OUTER = int(os.environ.get('OUTER', 4))
OUTD = os.environ.get('OUTD', '/home/user/work/jout'); os.makedirs(OUTD, exist_ok=True)
SQ2 = 2 ** 0.5
def logF(z):   # log P(click | z)
    if LINK == 'logit': return torch.nn.functional.logsigmoid(z)
    if LINK == 'probit': return torch.special.log_ndtr(z)
    if LINK == 'cloglog': return torch.log(-torch.expm1(-torch.exp(z.clamp(max=30))) + 1e-30)
def log1mF(z):
    if LINK == 'logit': return torch.nn.functional.logsigmoid(-z)
    if LINK == 'probit': return torch.special.log_ndtr(-z)
    if LINK == 'cloglog': return -torch.exp(z.clamp(max=30))
def Fz(z): return torch.exp(logF(z))
def score_w(z, y):   # d loglik / dz and Fisher weight
    if LINK == 'logit':
        p = torch.sigmoid(z); return y - p, p * (1 - p)
    if LINK == 'probit':
        lp = -0.5 * z * z - 0.5 * np.log(2 * np.pi); a = torch.exp(lp - logF(z)); b = torch.exp(lp - log1mF(z))
        return y * a - (1 - y) * b, torch.exp(2 * lp - logF(z) - log1mF(z))
    if LINK == 'cloglog':
        ez = torch.exp(z.clamp(max=30)); l1 = log1mF(z); lF = logF(z)
        a = torch.exp(z + l1 - lF)            # f/F, f = exp(z) exp(-exp z)
        return y * a - (1 - y) * ez, torch.exp(2 * z + l1 - lF)
CURV = {'logit': 0.25, 'probit': 1.0, 'cloglog': 1.0}[LINK]
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}; o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < CUT); eu_np = np.repeat(T['e_user'][pe].astype(np.int64), 10)
ru = torch.from_numpy(eu_np); rI = torch.from_numpy(cand[pe].ravel()); ry = torch.from_numpy(yev[pe].ravel().astype(np.float32))
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
k = np.unique(key(hu[m], T['h_item'][m], T['h_ts'][m]))
if MODE == 'ev':
    E = np.load('/home/user/cdev/data/eval.npz'); E = {kk: E[kk] for kk in E.files}
    xu = np.repeat(E['e_user'].astype(np.int64), np.diff(E['h_off'])); xts = np.repeat(E['e_ts'], np.diff(E['h_off'])); mm = E['h_ts'] < xts
    ke = np.unique(key(xu[mm], E['h_item'][mm], E['h_ts'][mm]))
    c1 = T['r_click'] == 1; kl = np.unique(key(T['r_user'][c1], T['r_item'][c1], T['e_ts'][T['r_ev'][c1]]))
    k = np.union1d(k, np.setdiff1d(ke, np.union1d(k, kl)))
say(f'mode {MODE} link {LINK} BL {BL} SA {SA} TDF {TDF} BUA {BUA}: events < cut {len(pe):,}, warm-up keys {len(k):,}')
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
RTAU = float(os.environ.get('RTAU', 0)); RFL = float(os.environ.get('RFL', 0))
wts = (k % (1 << 22)) * 60 + T0 - 30 * DAY; AT = np.concatenate([np.repeat(T['e_ts'][pe], 10), wts]); AGE = np.clip((CUT - AT) / 3600.0, 0, None)
AU = torch.cat([ru, wu]); AI = torch.cat([rI, wi]); AY = torch.cat([ry, torch.ones(len(wu))]); AW = torch.ones(len(AU))
V = torch.from_numpy(np.load(os.environ['JSTART']) if MODE == 'c3' else np.load(JOINT)['V']).float(); V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
S0 = torch.zeros(NU, 8).index_add_(0, AU, AY[:, None] * V[AI]); U = S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)
pbar = float(AY.mean()); a = float(np.log(pbar / (1 - pbar))) if LINK == 'logit' else (float(torch.special.ndtri(torch.tensor(pbar))) if LINK == 'probit' else float(np.log(-np.log(1 - pbar))))
nU = torch.zeros(NU).index_add_(0, AU, AW); nI = torch.zeros(NI).index_add_(0, AI, AW)
Lu = BL ** 2 * (CURV * nU + 1e-3); Li = BL ** 2 * (CURV * nI + 1e-3)
def step(U, V, which, a, iters=100):
    X = (U if which == 'u' else V).clone(); Xp = X.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = X + ((tk - 1) / tn) * (X - Xp); tk = tn
        Uc, Vc = (Yb, V) if which == 'u' else (U, Yb)
        r = AW * score_w(a + BL * (Uc[AU] * Vc[AI]).sum(1), AY)[0]
        if which == 'u': g = BL * torch.zeros(NU, 8).index_add_(0, AU, r[:, None] * Vc[AI]); Xn = Yb + g / Lu[:, None]
        else: g = BL * torch.zeros(NI, 8).index_add_(0, AI, r[:, None] * Uc[AU]); Xn = Yb + g / Li[:, None]
        Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True), min=1.0); Xp, X = X, Xn
    return X
CACHE = f'{OUTD}/joint_{LINK}_bl{BL:g}_{MODE}.npz'
if os.path.exists(CACHE):
    _z = np.load(CACHE); U = torch.from_numpy(_z['U']); V = torch.from_numpy(_z['V']); a = float(_z['a']); say('loaded', CACHE)
else:
    for it in range(OUTER):
        U = step(U, V, 'u', a); V = step(U, V, 'v', a)
        for _ in range(20):
            s, w = score_w(a + BL * (U[AU] * V[AI]).sum(1), AY); a += float((AW * s).sum() / (AW * w).sum())
        zz = a + BL * (U[AU] * V[AI]).sum(1); ll = (AY * logF(zz) + (1 - AY) * log1mF(zz)).mean()
        say(f'outer {it}: a {a:.3f}, mean ll {ll:.5f}, mean |u| {U.norm(dim=1).mean():.3f}')
    np.savez(CACHE, U=U.numpy(), V=V.numpy(), a=a)
Vn = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9); Un_ = U / U.norm(dim=1, keepdim=True).clamp(min=1e-9)
nod = (U.norm(dim=1) < 1e-6).numpy(); mu = Un_.numpy().copy(); mu[nod] = rng.standard_normal((nod.sum(), 8)); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
mu_t = torch.from_numpy(mu.astype(np.float32))
_ze = np.log1p(nU.numpy()); _ze = (_ze - _ze.mean()) / _ze.std(); BLu = torch.from_numpy((BL * np.exp(BUA * _ze)).astype(np.float32))
zz = a + BLu[AU] * (mu_t[AU] * Vn[AI]).sum(1); s, w = score_w(zz, AY)
g = torch.zeros(NU, 8).index_add_(0, AU, (BLu[AU] * AW * s)[:, None] * Vn[AI]); trH = torch.zeros(NU).index_add_(0, AU, BLu[AU] ** 2 * AW * w * (Vn[AI] ** 2).sum(1))
kap = np.clip(((g * mu_t).sum(1) + trH / 8).numpy(), 0.5, None) * KS; del zz, s, w
say(f'kappa users median {np.median(kap):.1f}')
def vmf(mu_b, kap_b, n):
    d = 8; mm = len(kap_b); kk = np.repeat(kap_b, n); bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2); w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo)); ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo))); w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0); v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v).reshape(mm, n, d).astype(np.float32)
oa = torch.from_numpy(np.argsort(AU.numpy(), kind='stable')); TW = torch.from_numpy((RFL + (1 - RFL) * np.exp(-AGE / RTAU)).astype(np.float32)) if RTAU > 0 else torch.ones(len(AU)); AUs, AIs, AYs, AWs = AU[oa], AI[oa], AY[oa], (AW * TW)[oa]; off = np.searchsorted(AUs.numpy(), np.arange(NU + 1))
if MODE in ('va', 'c3'):
    PZ = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz' if MODE == 'va' else os.environ.get('C3POOL', '/home/user/work/c3/fakepool_c3.npz')); ri = PZ['va_rowidx']; y = PZ['y_va']
    vu = T['r_user'][ri].astype(np.int64); vi = torch.from_numpy(T['r_item'][ri].astype(np.int64))
else:
    vu = E['r_user'].astype(np.int64); vi = torch.from_numpy(E['r_item'].astype(np.int64))
UTAU = float(os.environ.get('UTAU', 0)); temp_u = np.ones(NU, np.float32)
if UTAU > 0:
    _last = np.full(NU, -1, np.int64); np.maximum.at(_last, T['e_user'][pe].astype(np.int64), T['e_ts'][pe])
    _vts = np.zeros(NU, np.int64)
    if MODE in ('va', 'c3'): _vts[vu] = T['e_ts'][T['r_ev'][ri]]
    else: _vts[E['e_user'].astype(np.int64)] = E['e_ts']
    _d = np.where(_last >= 0, (_vts - _last) / 3600.0, 1e3); temp_u = np.exp(-_d / UTAU).astype(np.float32); say(f'temp_u median {np.median(temp_u[np.unique(vu)]):.3f}')
MIX = float(os.environ.get('MIX', 0)); MIXK = float(os.environ.get('MIXK', 0.3))
need = np.unique(vu); pred = np.zeros(len(vu)); plug = np.zeros(len(vu)); pany = np.zeros(len(vu) // 10)
vo = np.argsort(vu, kind='stable'); vus = vu[vo]; voff = np.searchsorted(vus, np.arange(NU + 1))
for s0 in range(0, len(need), 3000):
    us = need[s0:s0 + 3000]; Sm = torch.from_numpy(vmf(mu[us], kap[us], K))
    loc = np.full(NU, -1); loc[us] = np.arange(len(us))
    rows = np.concatenate([np.arange(off[u], off[u + 1]) for u in us]); lu = torch.from_numpy(loc[AUs.numpy()[rows]])
    eps = rng.standard_t(TDF, (len(us), K)) if TDF > 0 else rng.standard_normal((len(us), K))
    Au = torch.from_numpy((a + SA * eps).astype(np.float32)); Bu = BLu[torch.from_numpy(us)][:, None]
    if MIX:
        Sm2 = torch.from_numpy(vmf(mu[us], np.maximum(kap[us] * MIXK, 0.5), K)); PI = torch.from_numpy(rng.beta(MIX, MIX, (len(us), K)).astype(np.float32))
        lq2 = torch.from_numpy((np.maximum(kap[us] * MIXK, 0.5)).astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', Sm2, mu_t[us])
    zr = Au[lu] + Bu[lu] * torch.einsum('rd,rkd->rk', Vn[AIs[rows]], Sm[lu])
    if MIX:
        zr2 = Au[lu] + Bu[lu] * torch.einsum('rd,rkd->rk', Vn[AIs[rows]], Sm2[lu]); pm = (PI[lu] * Fz(zr) + (1 - PI[lu]) * Fz(zr2)).clamp(1e-7, 1 - 1e-7)
        lli = AYs[rows][:, None] * torch.log(pm) + (1 - AYs[rows])[:, None] * torch.log1p(-pm)
    else:
        lli = AYs[rows][:, None] * logF(zr) + (1 - AYs[rows])[:, None] * log1mF(zr)
    ll = torch.zeros(len(us), K).index_add_(0, lu, AWs[rows][:, None] * lli)
    ll = ll * torch.from_numpy(temp_u[us])[:, None]
    lq = torch.from_numpy(kap[us].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', Sm, mu_t[us])
    lw = ll - lq - (lq2 if MIX else 0); lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
    vr = np.concatenate([vo[voff[u]:voff[u + 1]] for u in us]); lv = torch.from_numpy(loc[vu[vr]])
    zv = Au[lv] + Bu[lv] * torch.einsum('rd,rkd->rk', Vn[vi[vr]], Sm[lv])
    if MIX:
        zv2 = Au[lv] + Bu[lv] * torch.einsum('rd,rkd->rk', Vn[vi[vr]], Sm2[lv]); FV = PI[lv] * Fz(zv) + (1 - PI[lv]) * Fz(zv2)
    else: FV = Fz(zv)
    pred[vr] = (w[lv] * FV).sum(1).numpy()
    evr = vr // 10; ue, ie = np.unique(evr, return_inverse=True); sl = torch.zeros(len(ue), K).index_add_(0, torch.from_numpy(ie), torch.log1p(-FV.clamp(max=1 - 1e-7)))
    pany[ue] = (w[torch.from_numpy(loc[vu[ue * 10]])] * (1 - torch.exp(sl))).sum(1).numpy()
    plug[vr] = Fz(a + BLu[torch.from_numpy(vu[vr])] * (Un_[torch.from_numpy(vu[vr])] * Vn[vi[vr]]).sum(1)).numpy()
lg = lambda p: np.log(p + 1e-9) - np.log(1 - p + 1e-9); std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
tg = os.environ.get('TAG') or f'{LINK}_bl{BL:g}_sa{SA:g}' + (f'_t{TDF:g}' if TDF else '') + (f'_bua{BUA:g}' if BUA else '') + (f'_rt{RTAU:g}_fl{RFL:g}' if RTAU else '') + (f'_ut{os.environ.get("UTAU")}' if float(os.environ.get('UTAU', 0)) else '') + (f'_mix{MIX:g}k{MIXK:g}' if MIX else '') + (f'_s{SEED}' if SEED else '')
np.save(f'{OUTD}/jpp_{tg}_{MODE}.npy', std(lg(pred))); np.save(f'{OUTD}/jany_{tg}_{MODE}.npy', np.repeat(pany, 10).astype(np.float32)); np.save(f'{OUTD}/jraw_{tg}_{MODE}.npy', pred.astype(np.float32))
msg = f'saved {tg}_{MODE}: rows {len(pred):,}, mean p {pred.mean():.4f}'
if MODE in ('va', 'c3'):
    from sklearn.metrics import roc_auc_score as AUC; msg += f'; AUC PP {AUC(y, pred):.5f}, plug {AUC(y, plug):.5f}'
say(msg)
