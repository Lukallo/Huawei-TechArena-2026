"""Confirming test for PREREG.md (H1 additive-excess appeal, H2 selection-aware shrinkage, H3 conditional share).
usage: confirm.py A|B"""
import sys, numpy as np
from lib import *; from est import *
split = sys.argv[1]; d = Data(); e, i, y, u = d.e, d.i, d.y, d.u; kk = np.minimum(d.kidx[e], 19)
def additive(fit, pn, weighted=True, user=False, kperm=None, iperm=None, m_u=20.0):
    """score_i = sum(w_k (y - p_k)) / (sum(w_k) + pn) over fit impressions of item i."""
    r = np.flatnonzero(fit); k = kk[r]; it = i[r]; yy = y[r].astype(float)
    if kperm is not None: k = k[kperm.permutation(len(r))]
    if iperm is not None: it = iperm[it]
    # FIX after run 1 (run1_bug/): an index bin with a handful of fit impressions and 0 clicks gave p_k = 0 -> w = inf -> NaN scores.
    # p_k is now shrunk to the global rate with 50 pseudo-impressions and clipped; not tuned on any held-out number.
    g0 = yy.mean(); pk = (np.bincount(k, weights=yy, minlength=20) + 50 * g0) / (np.bincount(k, minlength=20) + 50); p = np.clip(pk[k], 0.01, 0.9)
    if user:                                                         # additive per-user offset, shrunk
        ru = np.bincount(u[r], weights=yy - p, minlength=d.nU) / (np.bincount(u[r], minlength=d.nU) + m_u); p = np.clip(p + ru[u[r]], 0.005, 0.9)
    w = 1 / (p * (1 - p)) if weighted else np.ones(len(r)); w = w / w.mean()
    return np.bincount(it, weights=w * (yy - p), minlength=d.nI) / (np.bincount(it, weights=w, minlength=d.nI) + pn)
cut = d.cut(split); inner = int(cut * 0.8)
# ---- choose pn on the inner split
fi = e < inner; ti = d.test_rows(inner, cut); bi = d.ctr(fi)[i[ti]]; best = {}
print(f'== split {split}: inner selection (fit {inner} events)')
for nm, kw in (('a', dict(weighted=False)), ('b', dict()), ('c', dict(user=True))):
    sc = {pn: (d.acc(additive(fi, pn, **kw)[i[ti]], ti)[1].mean()) for pn in (10, 20, 40, 80, 160)}; best[nm] = max(sc, key=sc.get)
    print(f'  H1({nm}) inner slate_acc by pn: {({k: round(v, 4) for k, v in sc.items()})} -> pn {best[nm]}   (ctr20 {d.acc(bi, ti)[1].mean():.4f})')
# ---- held-out test
fit = e < cut; te = d.test_rows(cut, d.nE); base = d.ctr(fit)[i[te]]
ee, h = d.acc(base, te); print(f'TEST: fit events {cut}, one-click test slates {len(ee)}; smoothed CTR (prior 20) slate_acc {h.mean():.4f} +- {boot(h, d.ev_u[ee]):.4f}')
print('H1 additive-excess appeal')
d.rep(f'H1(a) subtract only pn={best["a"]}', additive(fit, best['a'], weighted=False)[i[te]], base, te)
sb = additive(fit, best['b']); d.rep(f'H1(b) subtract + IVW pn={best["b"]} [prereg]', sb[i[te]], base, te)
d.rep(f'H1(c) (b) + user offset pn={best["c"]}', additive(fit, best['c'], user=True)[i[te]], base, te)
d.rep('  control: index labels permuted', additive(fit, best['b'], kperm=np.random.default_rng(1))[i[te]], base, te)
d.rep('  control: item ids permuted', additive(fit, best['b'], iperm=np.random.default_rng(2).permutation(d.nI))[i[te]], base, te)
d.rep('  ref: ctr pn=same as H1(b)', d.ctr(fit, best['b'])[i[te]], base, te)
print('H3 conditional-on-click share')
d.rep('H3 cond w0=0.3 pn=50', cond_share(d, fit, 0.3, 50)[i[te]], base, te)
d.rep('H3 cond w0=0 pn=20', cond_share(d, fit, 0, 20)[i[te]], base, te)
d.rep('H3 Bradley-Terry lam=20', bt(d, fit, 20)[i[te]], base, te)
d.rep('  control: BT item ids permuted', bt(d, fit, 20, perm=np.random.default_rng(2).permutation(d.nI))[i[te]], base, te)
print('H2 selection: held-out outcome of the top-N items (win share in clicked test slates; CTR over all test slates)')
tm = e >= cut; hs = d.has[e]
def top_rows(score, N, clicked):
    S = np.zeros(d.nI, bool); S[np.argsort(-score, kind='stable')[:N]] = True; return np.flatnonzero(tm & S[i] & (hs if clicked else True))
def paired(sa, sb_, N, clicked, B=1000):
    ra, rb = top_rows(sa, N, clicked), top_rows(sb_, N, clicked); rng = np.random.default_rng(0)
    f = lambda r: (np.bincount(u[r], weights=y[r], minlength=d.nU), np.bincount(u[r], minlength=d.nU).astype(float))
    (ya, na), (yb, nb) = f(ra), f(rb); k = rng.integers(0, d.nU, (B, d.nU))
    dd = ya[k].sum(1) / np.maximum(na[k].sum(1), 1) - yb[k].sum(1) / np.maximum(nb[k].sum(1), 1)
    return y[ra].mean(), y[rb].mean(), y[ra].mean() - y[rb].mean(), dd.std(), len(ra), len(rb)
c20 = d.ctr(fit)
for nm, sc in (('ctr pn=200', d.ctr(fit, 200)), ('ctr pn=50', d.ctr(fit, 50)), ('H1(b)', sb), ('click count', d.counts(fit)[1]),
               ('ctr pn=200, item ids permuted', d.ctr(fit, 200)[np.random.default_rng(2).permutation(d.nI)])):
    for N in (20, 50, 100, 200):
        a, b, df, se, n1, n2 = paired(sc, c20, N, True); a2, b2, df2, se2, m1, m2 = paired(sc, c20, N, False)
        print(f'  {nm:<30} N={N:<3} win|click {a:.3f} vs ctr20 {b:.3f}: {df:+.3f} +- {se:.3f} (z {df/se:+.1f}; n {n1}/{n2}) | ctr {a2:.3f} vs {b2:.3f}: {df2:+.4f} +- {se2:.4f} (z {df2/se2:+.1f})')
