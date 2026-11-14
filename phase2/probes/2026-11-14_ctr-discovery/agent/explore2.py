"""Screening on the INNER split only (first 80 % of the fit part -> last 20 % of the fit part), splits A and B.
Held-out test events are never touched here. usage: explore2.py A|B"""
import sys, numpy as np
from lib import *; from est import *
split = sys.argv[1]; d = Data(); e, i, y, u = d.e, d.i, d.y, d.u
cut = d.cut(split); inner = int(cut * 0.8); fit = e < inner; te = d.test_rows(inner, cut)
print(f'== split {split} INNER: fit events {inner}, eval clicked slates {len(np.unique(e[te]))}')
c20 = d.ctr(fit); base = c20[i[te]]; ee, h = d.acc(base, te); print('ctr20', h.mean())
for pn in (5, 50, 100, 200): d.rep(f'ctr pn={pn}', d.ctr(fit, pn)[i[te]], base, te)
print('-- conditional share: clk / (imp_clicked + w0 * imp_unclicked)')
for w0 in (0, .1, .3, 1, 3):
    for pn in (2, 5, 10, 20, 50): d.rep(f'cond w0={w0} pn={pn}', cond_share(d, fit, w0, pn)[i[te]], base, te)
print('-- Bradley-Terry / MNL without outside option, clicked slates')
for lam in (1, 2, 5, 10, 20): d.rep(f'bt lam={lam}', bt(d, fit, lam)[i[te]], base, te)
print('-- is "a click happens" item-driven? (eval: all inner-eval slates)')
al = np.flatnonzero((e >= inner) & (e < cut)); s = np.bincount(e[al] - inner, weights=c20[i[al]], minlength=cut - inner); hc = d.has[inner:cut]
q = np.quantile(s, np.linspace(0, 1, 6)); b = np.clip(np.searchsorted(q, s, 'right') - 1, 0, 4)
print('  click rate by quintile of slate sum(ctr20):', [round(hc[b == k].mean(), 4) for k in range(5)], 'corr', np.corrcoef(s, hc)[0, 1].round(4))
print('-- segments')
V, Q, M = vectors(d, fit); nclk = np.asarray(M.sum(1)).ravel()
un = np.bincount(d.ev_u[:inner], minlength=d.nU); uc = np.bincount(d.ev_u[:inner], weights=d.has[:inner], minlength=d.nU)
rate = uc / np.maximum(un, 1); seg = np.digitize(rate, np.quantile(rate, [1 / 3, 2 / 3]))
for m in (10, 30, 100): d.rep(f'propensity-tercile seg m={m}', seg_ctr(d, fit, seg, m)[seg[u[te]], i[te]], base, te)
for K in (2, 4, 8, 16):
    sg = np.full(d.nU, -1); w = np.flatnonzero(nclk > 0); sg[w] = kmeans(Q[w], K)
    for m in (5, 20, 60): d.rep(f'taste-kmeans K={K} m={m}', seg_ctr(d, fit, sg, m)[sg[u[te]], i[te]], base, te)
    rng = np.random.default_rng(1); sp_ = sg.copy(); sp_[w] = rng.permutation(sg[w])
    d.rep(f'  control K={K} m=20 seg shuffled', seg_ctr(d, fit, sp_, 20)[sp_[u[te]], i[te]], base, te)
aff = (Q[u[te]] * V[i[te]]).sum(1); d.rep('taste aff alone', aff, base, te)
for w_ in (.05, .1, .2, .4, .8): d.rep(f'log ctr20 + {w_} * aff', np.log(base) + w_ * aff, base, te)
print('-- neighbour pooling (click-vector kNN prior mean)')
for k in (10, 50):
    for m in (10, 30, 100):
        sc, pm = nb_prior(d, fit, V, k=k, m=m); d.rep(f'nb prior k={k} m={m}', sc[i[te]], base, te)
d.rep('nb prior mean alone k=50', pm[i[te]], base, te)
