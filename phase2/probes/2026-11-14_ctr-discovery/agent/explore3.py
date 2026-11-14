"""Screening on the INNER split only. (a) SELECTION metric: serving offers the argmax over the catalogue, not the best of 3
random items, so score each estimator by the held-out outcome of its top-N items. (b) drift: time-halves vs
user-parity-halves reliability. (c) item-only ceiling by simulation. usage: explore3.py A|B"""
import sys, numpy as np
from lib import *; from est import *
split = sys.argv[1]; d = Data(); e, i, y, u = d.e, d.i, d.y, d.u
cut = d.cut(split); inner = int(cut * 0.8); fit = e < inner; ev = (e >= inner) & (e < cut)
print(f'== split {split} INNER: fit events {inner}, eval events {cut - inner}')
imp, clk = d.counts(fit); g = clk.sum() / imp.sum()
def topn_eval(score, N, rows_mask):
    """held-out: (win share of top-N items in clicked slates, CTR over all slates), per-row arrays for bootstrap"""
    S = np.zeros(d.nI, bool); S[np.argsort(-score, kind='stable')[:N]] = True
    r = np.flatnonzero(rows_mask & S[i]); return r
def show(name, score, Ns=(20, 50, 100, 200, 500)):
    out = []
    for N in Ns:
        r = topn_eval(score, N, ev); rc = r[d.has[e[r]]]
        out.append(f'N={N}: win|click {y[rc].mean():.3f} (n={len(rc)}) ctr {y[r].mean():.3f} (n={len(r)})')
    print(f'  {name:<22}' + ' | '.join(out), flush=True)
rc_all = np.flatnonzero(ev & d.has[e]); print('  eval base rates: win|click', y[rc_all].mean().round(3), 'ctr', y[ev].mean().round(4))
print('-- (a) top-N selection, held-out outcome of the selected items')
for pn in (5, 20, 50, 100, 200, 500): show(f'ctr pn={pn}', d.ctr(fit, pn))
show('excess clicks', clk - g * imp); show('click count (pop)', clk + 1e-6 * imp)
a_, b_ = None, None
for k in (0.5, 1.0, 2.0):
    al = clk + 20 * g; be = imp - clk + 20 * (1 - g); m = al / (al + be); sd = np.sqrt(m * (1 - m) / (al + be + 1)); show(f'LCB pn=20 k={k}', m - k * sd)
for w0 in (0, .3): show(f'cond w0={w0} pn=20', cond_share(d, fit, w0, 20))
print('-- (b) drift: correlation of raw item CTR between halves, items with >=15 imp in each half')
day = (d.t - d.t.min()) / 86400.; tmid = np.median(d.t[fit])
def cor(m1, m2):
    i1, c1 = d.counts(m1); i2, c2 = d.counts(m2); m = (i1 >= 15) & (i2 >= 15); return np.corrcoef(c1[m] / i1[m], c2[m] / i2[m])[0, 1], m.sum()
par = u % 2 == 0; early = d.t < tmid
print('  user-parity halves (same time):', cor(fit & par, fit & ~par))
print('  time halves (early vs late):   ', cor(fit & early, fit & ~early))
print('  cross: early-even vs late-odd  ', cor(fit & early & par, fit & ~early & ~par), ' same-time: early-even vs early-odd', cor(fit & early & par, fit & early & ~par), ' late-even vs late-odd', cor(fit & ~early & par, fit & ~early & ~par))
print('-- (c) ceiling of ANY item-only estimator (simulation matched to the fit counts)')
# beta prior by method of moments on items with imp >= 20
m = imp >= 20; p = clk[m] / imp[m]; v = p.var() - (g * (1 - g) / imp[m]).mean(); pn_mom = g * (1 - g) / max(v, 1e-9) - 1
print(f'  MoM prior strength pn = {pn_mom:.1f}, true-appeal sd = {np.sqrt(max(v, 0)):.4f}, g = {g:.4f}')
rng = np.random.default_rng(0); res = []
for rep in range(20):
    ptrue = rng.beta(g * pn_mom, (1 - g) * pn_mom, d.nI); c = rng.binomial(imp.astype(int), ptrue); est = (c + 20 * g) / (imp + 20)
    S = rng.integers(0, d.nI, (20000, 3)); S = S[(imp[S] > 0).all(1)]; w = ptrue[S] / (1 - ptrue[S]); pc = w / w.sum(1, keepdims=True)   # MNL with outside option: P(i|click) prop. to odds
    res.append([(pc[np.arange(len(S)), (est[S] + rng.uniform(0, 1e-9, S.shape)).argmax(1)]).mean(), pc.max(1).mean()])
res = np.array(res); print(f'  simulated slate_acc: smoothed CTR {res[:, 0].mean():.4f}, TRUE appeal known {res[:, 1].mean():.4f}  (gap {res[:, 1].mean() - res[:, 0].mean():+.4f})')
