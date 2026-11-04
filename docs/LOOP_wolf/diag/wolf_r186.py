#!/usr/bin/env python3
"""R186 structural pre-test (wolf): impression-aware item concentration in the postF vMF posterior predictive.
Item concentration kappa_i = sc * (icl_i + R * imp_i), icl = pre-cut clicks (click log incl. warm-ups), imp = pre-cut train impressions.
Stage 1 (fit, leak-free): state at C3, all train events in [C3, C4), 11-way slate NLL (no-click option), grid over sc per R.
Stage 2 (read): state at C4, val pool rows (va_rowidx): global / within AUC of postF_pclick, rare-item (icl<3) and cold-user (<3 clicks) slices.
Other params are the shipped POST_FIT ones (beta 4.61, skip 0.029, gamma 0.167, c0 2.77). Vectors: sphfit K24 r10 at the cutoff.
Writes std(logit postF_pclick) columns per arm on the pool rows: r186_postF_<arm>_va.npy."""
import os, time, numpy as np
from scipy.special import ive
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
T0, DAY, NI = 1737331200, 86400, 50000; C3, C4 = T0 + 3 * DAY, T0 + 4 * DAY; D = 8
OUT = os.environ.get('OUT', '/home/user/work/r186'); os.makedirs(OUT, exist_ok=True)
VEC = {C3: '/home/user/work/vavg/sphfit_c1737590400_k24_r10.npy', C4: '/home/user/work/sphfit_c1737676800_k24_r10.npy'}
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}; E = np.load('/home/user/cdev/data/eval.npz'); E = {k: E[k] for k in E.files}
NU = int(max(T['e_user'].max(), E['e_user'].max())) + 1
T['r_ts'] = T['e_ts'][T['r_ev']]
us, its, tss = [], [], []
for X in (T, E):
    us.append(np.repeat(X['e_user'], np.diff(X['h_off']))); its.append(X['h_item']); tss.append(X['h_ts'])
m = T['r_click'] == 1; us.append(T['r_user'][m]); its.append(T['r_item'][m]); tss.append(T['r_ts'][m])
u_ = np.concatenate(us).astype(np.int64); i_ = np.concatenate(its).astype(np.int64); ts_ = np.concatenate(tss); m0 = ts_.min() // 60
key = np.unique(((u_ * NI + i_) << 17) | (ts_ // 60 - m0)); Lts = ((key & ((1 << 17) - 1)) + m0) * 60; ui = key >> 17; o = np.argsort(Lts, kind='stable')
Lu, Li, Lts = ui[o] // NI, ui[o] % NI, Lts[o]
def log_cd(k):
    k = np.maximum(k, 1e-6); return (D / 2 - 1) * np.log(k) - (np.log(ive(D / 2 - 1, k)) + k)
A = lambda k: ive(D / 2, np.maximum(k, 1e-6)) / ive(D / 2 - 1, np.maximum(k, 1e-6))
bt, wsk, gam, c0 = 4.61, 0.029, 0.167, 2.77
def state(c):
    k = np.searchsorted(Lts, c); lu, li = Lu[:k], Li[:k]
    V = np.load(VEC[c]).astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True).clip(1e-9)
    mr = T['r_ts'] < c; sk = mr & (T['r_click'] == 0)
    Qs = np.zeros((NU, D)); np.add.at(Qs, lu, V[li]); Qk = np.zeros((NU, D)); np.add.at(Qk, T['r_user'][sk], V[T['r_item'][sk]])
    Mk = bt * (Qs - wsk * Qk)
    return dict(V=V, Mk=Mk, kap=np.linalg.norm(Mk, axis=1), icl=np.bincount(li, minlength=NI).astype(float),
                imp=np.bincount(T['r_item'][mr], minlength=NI).astype(float), ucl=np.bincount(lu, minlength=NU))
def rep_of(X, evs, items):
    hk = np.unique(np.repeat(np.arange(len(X['e_ts'])), np.diff(X['h_off'])).astype(np.int64) * NI + X['h_item'])
    q = np.repeat(evs, 10).astype(np.int64) * NI + items; p = np.clip(np.searchsorted(hk, q), 0, len(hk) - 1); return (hk[p] == q).astype(float)
def zf(S, uu, items, rep, sc, R):
    Vi = S['V'] * A(sc * (S['icl'] + R * S['imp']))[:, None]
    a = np.einsum('ij,ij->i', S['Mk'][uu], Vi[items]); nb = np.linalg.norm(Vi[items], axis=1); kp = S['kap'][uu]
    return (log_cd(kp) - log_cd(np.sqrt(np.maximum(kp ** 2 + (bt * nb) ** 2 + 2 * bt * a, 1e-12))) + gam * rep).reshape(-1, 10)
def nll(Z, y):
    mx = np.maximum(Z.max(1), c0); den = np.exp(Z - mx[:, None]).sum(1) + np.exp(c0 - mx); has = y.sum(1) > 0
    return float((mx + np.log(den) - np.where(has, (Z * y).sum(1), c0)).mean())
def pclick(Z):
    mx = np.maximum(Z.max(1, keepdims=True), c0); ez = np.exp(Z - mx); return ez / (ez.sum(1, keepdims=True) + np.exp(c0 - mx))
o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10).astype(float)
ARMS = [float(x) for x in os.environ.get('ARMS', '0,0.02,0.05,0.1').split(',')]; SC = [1.0, 1.5, 2.0, 2.55, 3.0, 4.0, 6.0]
# stage 1: fit sc per R on [C3, C4)
S3 = state(C3); fe = np.flatnonzero((T['e_ts'] >= C3) & (T['e_ts'] < C4)); fu = np.repeat(T['e_user'][fe].astype(np.int64), 10)
frep = rep_of(T, fe, cand[fe].ravel()); say(f'fit events {len(fe):,}')
best = {}
for R in ARMS:
    nl = [nll(zf(S3, fu, cand[fe].ravel(), frep, sc, R), yev[fe]) for sc in SC]; j = int(np.argmin(nl))
    # 1-d refine around the grid min
    lo, hi = SC[max(j - 1, 0)], SC[min(j + 1, len(SC) - 1)]; g = np.linspace(lo, hi, 9); nl2 = [nll(zf(S3, fu, cand[fe].ravel(), frep, sc, R), yev[fe]) for sc in g]
    best[R] = float(g[int(np.argmin(nl2))]); say(f'R {R}: NLL grid ' + ' '.join(f'{s}:{v:.5f}' for s, v in zip(SC, nl)) + f' -> sc {best[R]:.3f} NLL {min(nl2):.5f}')
best['ship'] = 2.55
# stage 2: read on the val pool at C4
S4 = state(C4); del S3
PZ = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = PZ['va_rowidx']; y = PZ['y_va'].astype(int)
vu = T['r_user'][ri].astype(np.int64); vi = T['r_item'][ri].astype(np.int64); vev = T['r_ev'][ri][::10]
vrep = rep_of(T, vev, vi); yy = y.reshape(-1, 10); hc = (yy.sum(1) > 0) & (yy.sum(1) < 10)
rare = S4['icl'][vi] < 3; cold = S4['ucl'][vu] < 3
say(f'pool rows {len(ri):,}; rare-item rows {rare.mean():.3f}, cold-user rows {cold.mean():.3f}')
def within(s):
    s = s.reshape(-1, 10); idx = np.flatnonzero(hc)
    return np.mean([AUC(yy[i], s[i]) for i in idx[:30000]])
for tag, R, sc in [('ship', 0.0, 2.55), ('off', 0.0, 1e4)] + [(f'r{R:g}', R, best[R]) for R in ARMS]:
    p = pclick(zf(S4, vu, vi, vrep, sc, R)).ravel(); lg = np.log(p / (1 - p))
    col = ((lg - lg.mean()) / lg.std()).astype(np.float32); np.save(f'{OUT}/r186_postF_{tag}_va.npy', col)
    say(f'{tag:6s} R {R:<5g} sc {sc:.3f}: global {AUC(y, p):.5f} within {within(p):.5f} rare {AUC(y[rare], p[rare]):.5f} cold {AUC(y[cold], p[cold]):.5f} warm {AUC(y[~cold], p[~cold]):.5f}')
