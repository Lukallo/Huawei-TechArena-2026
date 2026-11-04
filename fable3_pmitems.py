# box4 copy of fable3_pmitems.py @ adarsh-p-p-pushed-that 4596102 (JOB-adarsh-r8-1), run at the repo root as the job says. ONE local change: line ~98 hoists the nested-quote f-string (py3.12 syntax) into _init / _cos0 so it runs on box4's Python 3.9.
#!/usr/bin/env python3
"""Fable round 3: posterior-mean item vectors on the 8-sphere (a new taste basin).

At cutoff c (day d), starting from the production sphere items V0 = sphfit_c{c}_k24_prod.npy:
  users  = Rocchio(V_t): mean of clicked-item vectors (warm-up clicks + train clicks before c) minus
           0.8 * ns/(ns+50) * mean of skipped-item vectors (train impressions before c), unit length
  (beta, c0, gamma) fitted by the 11-way MNL (outside option) on events before c
  V_{t+1} = POSTERIOR MEAN of each item on S^7 (uniform prior) given the users and the other items at V_t:
           exact 11-way MNL likelihood on every pre-cutoff impression + each warm-up click as a forced choice
           against 9 impression-rate companions. Metropolis, vectorised over all items.
Twin v3 (truth known): one step moves item cos 0.834 -> 0.839 (val-weighted 0.875 -> 0.880); the MAP (best
sample) is worse than the start, the posterior mean is what pays.

Writes data/sphfit_c{c}_k24_f3pm{ITER}.npy (unit rows; drop-in for pipeline SPHFIT_TAG=_f3pm{ITER}) and
data/f3pm_c{c}_norm{ITER}.npy (posterior-mean lengths = per-item certainty).

  python fable3_pmitems.py DAY=4 [ITERS=1 IT=2400 SEED=0 OUTTAG=_f3pm]
Leak rule: only events with e_ts < c (labels and impressions) and history clicks with ts < T0 (warm-up) enter.
"""
import numpy as np, sys, time, os
from scipy.optimize import minimize

T0, DAY, NI = 1737331200, 86400, 50000
o = dict(DAY='4', ITERS='1', IT='2400', SEED='0', OUTTAG='_f3pm', INIT='_k24_prod', DATA='data', ALPHA='0.8')
o.update(dict(a.split('=') for a in sys.argv[1:]))
c = T0 + int(o['DAY']) * DAY; DATA = o['DATA']
t00 = time.time()
def log(*a): print(f'[{time.time()-t00:6.0f}s]', *a, flush=True)
def unit(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
rng = np.random.default_rng(int(o['SEED']))

T = np.load(f'{DATA}/train.npz'); E = np.load(f'{DATA}/eval.npz')
NU = int(max(T['e_user'].max(), E['e_user'].max())) + 1
ets = T['e_ts'].astype(np.int64); eu = T['e_user'].astype(np.int64)
ordr = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][ordr].reshape(-1, 10).astype(np.int64); Y = T['r_click'][ordr].reshape(-1, 10).astype(bool); del ordr
pre = np.flatnonzero(ets < c)
assert ets[pre].max() < c
# repeat flags (candidate in the event's own visible history), pre-cutoff events only
hoff = T['h_off'].astype(np.int64); hitem = T['h_item'].astype(np.int64)
nE = len(ets); hev = np.repeat(np.arange(nE, dtype=np.int64), np.diff(hoff))
hk = np.unique(hev * NI + hitem); del hev
C = cand[pre]; Yp = Y[pre]; u = eu[pre]
ck = pre[:, None] * NI + C; j = np.minimum(np.searchsorted(hk, ck), len(hk) - 1); REP = (hk[j] == ck).astype(np.float64); del hk, ck, j
has = Yp.any(1); ci = Yp.argmax(1)
# warm-up clicks: deduplicated (user, item, minute) from all history columns, ts < T0
hu = np.r_[eu[np.repeat(np.arange(nE), np.diff(hoff))], E['e_user'].astype(np.int64)[np.repeat(np.arange(len(E['e_ts'])), np.diff(E['h_off']))]]
hi = np.r_[hitem, E['h_item'].astype(np.int64)]; ht = np.r_[T['h_ts'].astype(np.int64), E['h_ts'].astype(np.int64)]
m = ht < T0; key = np.unique((hu[m] * NI + hi[m]) * 2**22 + (ht[m] - T0 + 2**21 * 60) // 60)
Wu = (key // 2**22) // NI; Wi = (key // 2**22) % NI; del hu, hi, ht, m, key
log(f'cut day {o["DAY"]}: {len(pre):,} events, warm-up clicks {len(Wu):,}')
imp = np.bincount(C.ravel(), minlength=NI).astype(np.float64)
comp = rng.choice(NI, size=(len(Wi), 9), p=imp / imp.sum())
# Rocchio inputs
cu_ = np.r_[Wu, np.repeat(u, 10)[Yp.ravel()]]; ci_ = np.r_[Wi, C.ravel()[Yp.ravel()]]
su_ = np.repeat(u, 10)[~Yp.ravel()]; si_ = C.ravel()[~Yp.ravel()]
nc = np.bincount(cu_, minlength=NU)[:, None]; ns = np.bincount(su_, minlength=NU)[:, None]
def rocchio(V):
    Qa = np.zeros((NU, 8)); np.add.at(Qa, cu_, V[ci_]); Qb = np.zeros((NU, 8)); np.add.at(Qb, su_, V[si_])
    q = Qa / np.maximum(nc, 1) - float(o['ALPHA']) * (ns / (ns + 50)) * Qb / np.maximum(ns, 1)
    return np.where(np.linalg.norm(q, axis=1, keepdims=True) > 1e-9, unit(q), 0.0)
def fit_params(Us, V):
    sub = rng.choice(len(C), min(150000, len(C)), replace=False)
    t = np.einsum('ekd,ed->ek', V[C[sub]], Us[u[sub]]); R = REP[sub]; hs = has[sub]; cs = ci[sub]
    def f(w):
        b, c0, g = w; z = b * t + g * R; mx = np.maximum(z.max(1), c0); e = np.exp(z - mx[:, None]); S = e.sum(1) + np.exp(c0 - mx)
        return -(np.where(hs, z[np.arange(len(z)), cs], c0) - mx - np.log(S)).mean()
    return minimize(f, [5., 3., 0.3], method='Nelder-Mead', options=dict(maxiter=400)).x

V = unit(np.load(f'{DATA}/sphfit_c{c}{o["INIT"]}.npy').astype(np.float64))
for itr in range(int(o['ITERS'])):
    Us = rocchio(V); b, c0, g = fit_params(Us, V); log(f'iter {itr}: beta {b:.2f} c0 {c0:.2f} gamma {g:.2f}')
    Z = b * np.einsum('ekd,ed->ek', V[C], Us[u]) + g * REP; ez = np.exp(Z); S = ez.sum(1) + np.exp(c0)
    f_item = np.r_[C.ravel(), Wi]; f_u = np.r_[np.repeat(u, 10), Wu]
    f_off = np.r_[(g * REP).ravel(), np.zeros(len(Wi))]
    f_lr = np.log(np.r_[(S[:, None] - ez).ravel(), np.exp(b * np.einsum('ekd,ed->ek', V[comp], Us[Wu])).sum(1)])
    f_y = np.r_[Yp.ravel(), np.ones(len(Wi), bool)].astype(np.float64)
    del Z, ez
    srt = np.argsort(f_item, kind='stable')     # item-sorted rows: faster gathers
    f_item, f_off, f_lr, f_y = f_item[srt], f_off[srt], f_lr[srt], f_y[srt]
    Uf = (b * Us[f_u[srt]]).astype(np.float32); del srt, f_u
    def ll(v):
        z = np.einsum('nd,nd->n', Uf, v.astype(np.float32)[f_item]) + f_off
        return np.bincount(f_item, weights=f_y * z - np.logaddexp(z, f_lr), minlength=NI)
    v = V.copy(); cur = ll(v); s = np.full(NI, 0.4); acc = np.zeros((NI, 8)); n = 0; IT = int(o['IT'])
    for it in range(IT):
        prop = unit(v + s[:, None] * rng.standard_normal((NI, 8)) / np.sqrt(8)); new = ll(prop)
        a = np.log(rng.random(NI)) < new - cur; v[a] = prop[a]; cur[a] = new[a]
        if it < IT // 3: s *= np.where(a, 1.02, 0.985)
        else: acc += v; n += 1
        if it % 400 == 0: log(f'  mcmc {it}/{IT} accept {a.mean():.2f}')
    pm = acc / n; seen = np.bincount(f_item, minlength=NI) > 0
    pm[~seen] = V[~seen] * 1e-3                  # never-shown items keep the start direction
    V = unit(pm)
    np.save(f'{DATA}/sphfit_c{c}_k24{o["OUTTAG"]}{itr+1}.npy', V.astype(np.float32))
    np.save(f'{DATA}/f3pm_c{c}_norm{itr+1}.npy', np.linalg.norm(pm, axis=1).astype(np.float32))
    _init = o["INIT"]; _cos0 = (V * unit(np.load(f"{DATA}/sphfit_c{c}{_init}.npy").astype(np.float64))).sum(1).mean()   # box4: py3.9 f-string fix
    log(f'saved iter {itr+1}: mean |pm| {np.linalg.norm(pm, axis=1).mean():.3f}, cos to start {_cos0:.4f}')
log('PMITEMS_OK')
