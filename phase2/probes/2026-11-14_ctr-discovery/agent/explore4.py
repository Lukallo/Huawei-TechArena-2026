"""Diagnostic on the fit part only (inner split): why does real slate_acc (0.52) exceed the beta-binomial 'true appeal known'
ceiling (0.47)? Look at relative dispersion of item appeal by the viewer's event-index band, and at the choice sharpness."""
import sys, numpy as np
from lib import *; from est import *
split = sys.argv[1]; d = Data(); e, i, y, u = d.e, d.i, d.y, d.u
cut = d.cut(split); inner = int(cut * 0.8); fit = e < inner; te = d.test_rows(inner, cut); k = d.kidx[e]
base = d.ctr(fit)[i[te]]; print(f'== split {split} inner; eval idx range', k[te].min(), k[te].max(), 'mean', k[te].mean().round(1))
for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 20)):
    m = fit & (k >= lo) & (k < hi); imp, clk = d.counts(m); g = clk.sum() / imp.sum(); ok = imp >= 8
    v = (clk[ok] / imp[ok]).var() - (g * (1 - g) / imp[ok]).mean(); z = ((clk[ok] - g * imp[ok]) / np.sqrt(g * (1 - g) * imp[ok])).var()
    print(f'  idx [{lo},{hi}): rows {m.sum()} g {g:.4f} zvar {z:.2f} true sd {np.sqrt(max(v,0)):.4f} CV {np.sqrt(max(v,0))/g:.3f}', end=' ')
    d.rep(f'| ctr20 from this band only', d.ctr(m)[i[te]], base, te)
# sharpness of the choice given a click, by the fit CTR gap (inner-eval; uses eval labels of the INNER split only)
ee = e[te]; c = d.ctr(fit)[i[te]]
o = np.lexsort((-c, ee)); first = np.r_[True, ee[o][1:] != ee[o][:-1]]; sz = d.size[ee[o]]
top = np.flatnonzero(first & (sz == 3)); r1, r2, r3 = c[o][top], c[o][top + 1], c[o][top + 2]; win = y[te][o][top]
share = r1 / (r1 + r2 + r3); q = np.quantile(share, np.linspace(0, 1, 6)); b = np.clip(np.searchsorted(q, share, 'right') - 1, 0, 4)
print('  top-ctr item: predicted share (ctr-proportional) vs actual win rate by quintile:', [(round(share[b == j].mean(), 3), round(win[b == j].mean(), 3)) for j in range(5)])
# calibrate a power: P(i|click) prop. to ctr^gamma, max likelihood on inner eval
R = np.log(np.stack([r1, r2, r3], 1)); Y = np.stack([y[te][o][top], y[te][o][top + 1], y[te][o][top + 2]], 1)
for gam in (0.5, 1, 1.5, 2, 3, 4, 6): 
    P = np.exp(gam * R); P /= P.sum(1, keepdims=True); print(f'    gamma {gam}: mean loglik {np.log((P * Y).sum(1)).mean():.4f}', end=';')
print()
