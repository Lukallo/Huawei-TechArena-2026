# R6 GENERATOR FORM shoot-out on REAL held-out events (magpie, 3 Nov).
# Item vectors fixed: production sphfit K24 at C4 (unit 8-D). History = the user's deduped clicks with ts < C4 (logged
# history + slate clicks of events < C4), each with its latest click time. Events = first event per user in [C4, C7)
# (days 4-6), all of them (clicked and no-click). Choice model per event, 11-way with outside option:
#   z_j = beta * f(u, v_j) + gamma * rep_j (+ form-specific item terms),  z_0 = c0 + c1 * logit(user has-click rate < C4)
# f is the only thing that changes between forms. Scalars fitted by ML on one half of the events, NLL (per event) on the
# other half, 2-fold. Also: within-slate AUC of f alone on single-click events.
import os, sys, time, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, DAY, T0, NU, NI, unit, first_events, rep_flags
C4 = int(os.environ.get('CUT', C4)); END_ = C4 + 3 * DAY   # R30: harness at another cutoff (default C4 = day 4, events days 4-6)
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:4.0f}s]', *a, flush=True)
K_ = int(os.environ.get('K', 24)); HMAX = int(os.environ.get('HMAX', 100))
T = np.load('data/train.npz'); o = np.argsort(T['r_ev'], kind='stable')
C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64); hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts'].astype(np.int64)
_vf = os.environ.get('VFILE', f'data/sphfit_c{C4}_k{K_}_lw.npy'); V = unit((np.load(_vf)['V'] if _vf.endswith('.npz') else np.load(_vf)).astype(np.float64)); D = V.shape[1]
REP, _ = rep_flags(C, hoff, hitem)
# ---- history < C4 with latest timestamps
pre = np.flatnonzero(ets < C4); hu = np.repeat(eu, np.diff(hoff)); ok = hts < C4
cu = np.r_[hu[ok], np.repeat(eu[pre], 10)[Y[pre].ravel()]]; ci = np.r_[hitem[ok], C[pre][Y[pre]]]
ct = np.r_[hts[ok], np.repeat(ets[pre], 10)[Y[pre].ravel()]]
key = cu * NI + ci; oo = np.lexsort((-ct, key)); first = np.r_[True, key[oo][1:] != key[oo][:-1]]
cu, ci, ct = cu[oo][first], ci[oo][first], ct[oo][first]
oo = np.lexsort((-ct, cu)); cu, ci, ct = cu[oo], ci[oo], ct[oo]          # per user, newest first
rank_in_u = np.arange(len(cu)) - np.searchsorted(cu, cu); keep = rank_in_u < HMAX
cu, ci, ct = cu[keep], ci[keep], ct[keep]
uptr = np.searchsorted(cu, np.arange(NU + 1)); nclk = np.diff(uptr)
nev = np.bincount(eu[pre], minlength=NU).astype(float); nhc = np.bincount(eu[pre], weights=Y[pre].any(1), minlength=NU)
r0 = nhc.sum() / nev.sum(); rate = (nhc + 5 * r0) / (nev + 5); chat = np.log(rate / (1 - rate))
ni = np.bincount(ci, minlength=NI).astype(float)
# ---- held-out events
E = first_events(eu, ets, C4, END_); E = E[nclk[eu[E]] > 0]          # users with a history (taste defined)
nE = len(E); Ue = eu[E]; Ce = C[E]; Ye = Y[E]; Re = REP[E].astype(float); has = Ye.any(1); single = Ye.sum(1) == 1
fold = np.arange(nE) % 2
log(f'events {nE:,} (has-click {has.mean():.4f}); history cells {len(cu):,}; HMAX {HMAX}')
# ragged pairs: (event, slot) x user's history items
cnt = nclk[Ue]; pe = np.repeat(np.arange(nE), cnt)
ph = np.concatenate([np.arange(uptr[u], uptr[u + 1]) for u in Ue])
age = (ets[E][pe] - ct[ph]) / 3600.                                          # hours before the event
SIM = np.einsum('pkd,pd->pk', V[Ce[pe]], V[ci[ph]])                          # (pairs, 10) cos(candidate, history item)
off = np.r_[0, np.cumsum(cnt)[:-1]]
log(f'pairs {len(pe):,}')

def red_sum(X, w=None):
    X = X if w is None else X * w[:, None]
    return np.add.reduceat(X, off, axis=0)

def wauc(S):
    s, y = S[single], Ye[single]; sp_ = s[y][:, None]
    return float((((s < sp_) & ~y).sum(1) + 0.5 * ((s == sp_) & ~y).sum(1)).mean() / 9)

def fit_eval(F, extra=None, name=''):
    """F: (nE, 10) taste term. extra: list of (nE, 10) slot features with free coefficients."""
    X = [F, Re] + (extra or []); X = np.stack(X, 2); Xo = np.c_[np.ones(nE), chat[Ue]]
    yo = (~has).astype(float)
    def nll(th, idx):
        b, c = th[:X.shape[2]], th[X.shape[2]:]
        z = X[idx] @ b; z0 = Xo[idx] @ c; m = np.maximum(z.max(1), z0)
        lse = m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m))
        ll = (z * Ye[idx]).sum(1) + z0 * yo[idx] - lse
        return -ll.mean()
    out = np.zeros(nE); ths = []
    for f in (0, 1):
        tr = np.flatnonzero(fold != f); te = np.flatnonzero(fold == f)
        th = minimize(nll, np.r_[np.ones(X.shape[2]), 0.5, 1.0], args=(tr,), method='L-BFGS-B').x; ths.append(th)
        b, c = th[:X.shape[2]], th[X.shape[2]:]
        z = X[te] @ b; z0 = Xo[te] @ c; m = np.maximum(z.max(1), z0)
        out[te] = -((z * Ye[te]).sum(1) + z0 * yo[te] - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m))))
    return out, np.mean(ths, 0)

RES = {}
def run(name, F, extra=None):
    nl, th = fit_eval(F, extra, name); RES[name] = nl
    d = '' if 'a mean dir' not in RES else f" dNLL vs (a) {(nl - RES['a mean dir']).mean():+.5f} (SE {(nl - RES['a mean dir']).std() / np.sqrt(nE):.5f})"
    log(f'{name:34s} NLL {nl.mean():.5f}{d} | within AUC(f) {wauc(F):.5f} | beta {th[0]:.3f} gamma {th[1]:.3f}')

# (a) single mean user vector
Qs = red_sum(V[ci[ph]]) if False else None
Hsum = np.zeros((nE, D)); np.add.at(Hsum, pe, V[ci[ph]])
qa = unit(Hsum); Fa = np.einsum('nkd,nd->nk', V[Ce], qa)
run('a mean dir', Fa)
Fa2 = np.einsum('nkd,nd->nk', V[Ce], Hsum / cnt[:, None]); run('a2 mean vec (length kept)', Fa2)
# (d) distance utility -|u - v|^2 with u = mean vector (|v| = 1): = 2 u.v - |u|^2 - 1; |u|^2 shifts the inside options
un2 = (Hsum / cnt[:, None]) ** 2; un2 = un2.sum(1)
run('d distance -|u-v|^2', 2 * Fa2 - un2[:, None])
# (b) multi-interest, soft: f = (1/t) log mean_h exp(t * cos(v, h)), t fitted by grid
for tt in (2.0, 5.0, 10.0, 20.0):
    m_ = np.full((nE, 10), -np.inf); np.maximum.at(m_, pe, tt * SIM)
    S_ = np.zeros((nE, 10)); np.add.at(S_, pe, np.exp(tt * SIM - m_[pe]))
    run(f'b soft-max over history t={tt:g}', (m_ + np.log(S_ / cnt[:, None])) / tt)
Fmax = np.full((nE, 10), -np.inf); np.maximum.at(Fmax, pe, SIM); run('b max over history (t=inf)', Fmax)
# (b) multi-interest, K centroids by spherical k-means on the user's history (per event user), f = max / size-weighted LSE
def kmeans_cent(Kc, iters=8, seed=0):
    rng = np.random.default_rng(seed); Hv = V[ci[ph]]
    # init: centroid j = history item at position floor(j * cnt / Kc) (newest-first order spreads them in time)
    cen = np.stack([Hv[off + np.minimum((j * cnt) // Kc, cnt - 1)] for j in range(Kc)], 1)   # (nE, Kc, D)
    for _ in range(iters):
        a = np.argmax(np.einsum('pd,pkd->pk', Hv, cen[pe]), 1)
        S = np.zeros((nE, Kc, D)); np.add.at(S, (pe, a), Hv); w = np.zeros((nE, Kc)); np.add.at(w, (pe, a), 1)
        cen = np.where(w[..., None] > 0, unit(S.reshape(-1, D)).reshape(nE, Kc, D), cen)
    return cen, w / cnt[:, None]
for Kc in (2, 3, 4):
    cen, w = kmeans_cent(Kc); Sc = np.einsum('nkd,ncd->nkc', V[Ce], cen)
    Sc = np.where(w[:, None, :] > 0, Sc, -9)
    run(f'b k-means K={Kc} max', Sc.max(2))
    for tt in (5.0, 10.0):
        lw = np.log(np.maximum(w, 1e-9))[:, None, :]; z_ = tt * Sc + lw; mm = z_.max(2, keepdims=True)
        run(f'b k-means K={Kc} LSE t={tt:g} size-weighted', ((mm + np.log(np.exp(z_ - mm).sum(2, keepdims=True)))[..., 0]) / tt)
# (c) free item norms: sharpness as a fitted function of item evidence + item intercept (pre-C4 shrunk CTR)
lni = np.log1p(ni)[Ce]
pre_imp = np.bincount(C[pre].ravel(), minlength=NI).astype(float); pre_clk = np.bincount(C[pre].ravel(), weights=Y[pre].ravel(), minlength=NI)
r0i = pre_clk.sum() / pre_imp.sum(); ictr = (pre_clk + 20 * r0i) / (pre_imp + 20); lictr = np.log(ictr / (1 - ictr))[Ce]
run('c item norm = a + b log1p(n_i)', Fa, [Fa * lni])
run('c item intercept (pre-C4 CTR)', Fa, [lictr])
run('c both', Fa, [Fa * lni, lictr])
# (e) recency-weighted centroid, half-life h
for hl in (6., 24., 72., 168.):
    w_ = 0.5 ** (age / hl); Hw = np.zeros((nE, D)); np.add.at(Hw, pe, V[ci[ph]] * w_[:, None])
    run(f'e recency half-life {hl:g}h', np.einsum('nkd,nd->nk', V[Ce], unit(Hw)))
log('done')
