"""Descriptives on the FIT part only (split A train = first 80 % of events) + headroom. No test labels used except the
clearly-labelled ORACLE line (a ceiling, not a candidate)."""
import numpy as np
from lib import *
d = Data(); e, i, y, u = d.e, d.i, d.y, d.u
cut = d.cut('A'); tr = e < cut; te = d.test_rows(cut, d.nE)
print('events', d.nE, 'items', d.nI, 'cutA', cut, 'cutB', d.cut('B'), 'test clicked A', len(np.unique(e[te])))
print('in catalogue:', (d.cpos >= 0).mean(), ' test-row items unseen in fit:', (d.counts(tr)[0][i[te]] == 0).mean())
base = d.ctr(tr)[i[te]]
ee, h = d.acc(base, te); print('CTR20 slate_acc A', h.mean(), '+-', boot(h, d.ev_u[ee]))
# ceiling: CTR from ALL data incl. test (leaky oracle) and from test period only
d.rep('ORACLE all-data ctr20 (leaky)', d.ctr(np.ones(len(e), bool))[i[te]], base, te)
d.rep('ORACLE test-only ctr20 (leaky)', d.ctr(~tr)[i[te]], base, te)
# reliability: split-half of train by user parity
for pn in (20,):
    a = d.ctr(tr & (u % 2 == 0), pn); b = d.ctr(tr & (u % 2 == 1), pn); imp, clk = d.counts(tr)
    m = imp >= 20; print('split-half corr of ctr20 (items imp>=20):', np.corrcoef(a[m], b[m])[0, 1], 'n', m.sum())
imp, clk = d.counts(tr)
print('imp quantiles', np.quantile(imp, [0, .1, .25, .5, .75, .9, .99, 1]), 'clk q', np.quantile(clk, [.1, .25, .5, .75, .9, .99, 1]))
# does exposure predict appeal?  ctr by imp decile (pooled)
q = np.quantile(imp[imp > 0], np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, imp, 'right') - 1, 0, 9)
print('pooled CTR by imp decile:', [round(clk[(b == k) & (imp > 0)].sum() / imp[(b == k) & (imp > 0)].sum(), 4) for k in range(10)])
# catalogue attributes
dur = (d.vt - d.vf) / 3600; ok = ~np.isnan(dur)
print('validity duration h quantiles', np.nanquantile(dur, [0, .1, .25, .5, .75, .9, 1]), 'valid_from uniq', len(np.unique(d.vf[ok])))
q = np.nanquantile(dur, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, dur, 'right') - 1, 0, 9)
print('pooled CTR by duration decile:', [round(clk[(b == k) & ok].sum() / max(imp[(b == k) & ok].sum(), 1), 4) for k in range(10)])
print('pooled CTR in-catalogue vs not:', clk[ok].sum() / imp[ok].sum(), clk[~ok].sum() / max(imp[~ok].sum(), 1), 'n not', (~ok).sum())
vfh = (d.vf - np.nanmin(d.vf)) / 3600
q = np.nanquantile(vfh, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, vfh, 'right') - 1, 0, 9)
print('valid_from h quantiles', q.round(1)); print('pooled CTR by valid_from decile:', [round(clk[(b == k) & ok].sum() / max(imp[(b == k) & ok].sum(), 1), 4) for k in range(10)])
# slate structure: do co-shown pairs repeat? are co-shown items similar in appeal?
c20 = d.ctr(tr); r = np.flatnonzero(tr & (d.size[e] == 3)); I3 = i[r].reshape(-1, 3)
print('corr of ctr20 between co-shown items (slot0 vs slot1):', np.corrcoef(c20[I3[:, 0]], c20[I3[:, 1]])[0, 1])
pk = np.minimum(I3[:, 0], I3[:, 1]) * d.nI + np.maximum(I3[:, 0], I3[:, 1]); _, c = np.unique(pk, return_counts=True)
print('co-shown pair (slot0,slot1) repeat counts: uniq', len(c), 'of', len(pk), 'max', c.max(), 'mean', c.mean())
print('corr log imp between co-shown:', np.corrcoef(np.log(imp[I3[:, 0]]), np.log(imp[I3[:, 1]]))[0, 1])
# click share within clicked slates vs CTR
hs = d.has[e]; impc, _ = d.counts(tr & hs)
print('corr(imp-in-clicked-slates share, ctr):', np.corrcoef((impc / np.maximum(imp, 1))[imp >= 20], (clk / np.maximum(imp, 1))[imp >= 20])[0, 1])
# item first-seen time, impression time profile
ts = d.t[tr]; t0 = ts.min(); first = np.full(d.nI, np.inf); np.minimum.at(first, i[tr], (ts - t0) / 3600.)
print('first-seen h quantiles', np.quantile(first[imp > 0], [0, .5, .9, .99, 1]).round(1))
# per-day item CTR stability and trend
day = (d.t - t0) // 86400
for a_, b_ in ((0, 1), (1, 2), (0, 2)):
    ia, ca = d.counts(day == a_); ib, cb = d.counts(day == b_); m = (ia >= 10) & (ib >= 10)
    print(f'day{a_} vs day{b_} raw ctr corr', np.corrcoef(ca[m] / ia[m], cb[m] / ib[m])[0, 1].round(3), 'n', m.sum(), 'imp corr', np.corrcoef(ia, ib)[0, 1].round(3))
# user segments: click propensity distribution (fit part)
un = np.bincount(d.ev_u[:cut], minlength=d.nU); uc = np.bincount(d.ev_u[:cut], weights=d.has[:cut], minlength=d.nU)
print('user click-rate quantiles', np.quantile(uc[un > 0] / un[un > 0], [0, .1, .25, .5, .75, .9, 1]).round(3))
print('click rate by event idx', [round(d.has[:cut][d.kidx[:cut] == k].mean(), 3) for k in range(20)])
print('events per day', np.bincount(((d.ev_t - t0) // 86400).astype(int)), 'ev idx mean per day', [d.kidx[((d.ev_t - t0) // 86400) == k].mean().round(1) for k in range(3)])
