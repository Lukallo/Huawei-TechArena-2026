# Discoverer round 10: item supply vs appeal. Does an item's CTR fall when it is shown more than usual in a time
# bucket (real), as against twin v3 where item weights are static? Fresh rows only, label-on-label.
#   dispersion of item counts per bucket (Pearson chi2/df vs Poisson given the item's total and the bucket total)
#   corr(item-bucket CTR residual, item-bucket share residual), elasticity (weighted LS), by bucket size 24h / 6h
#   persistence of the share residual (does the previous bucket predict it?) and of the CTR residual
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *
R = load_real(); cand, Yr, eu, ets, hoff, hitem = (R[k] for k in ('cand', 'Y', 'eu', 'ets', 'hoff', 'hitem')); del R
REPr, _ = rep_flags(cand, hoff, hitem); del hitem, hoff
TW = np.load('data/twin_v3/twin.npz')
W = {'real': (cand, Yr.astype(bool), REPr), 'twin': (TW['C'], TW['y'].astype(bool), TW['rep'])}; del TW
lgt = lambda c, n: np.log((c + 0.5) / (n - c + 0.5))
for wn, (C, Y, REP) in W.items():
    fr = ~REP.ravel(); fi = C.ravel()[fr]; fy = Y.ravel()[fr].astype(float); ft = np.repeat(ets, 10)[fr]
    ok = ft >= T0; fi, fy, ft = fi[ok], fy[ok], ft[ok]
    for bh in (24, 6):
        b = ((ft - T0) // (bh * 3600)).astype(np.int64); NB = int(b.max()) + 1
        n = np.bincount(fi * NB + b, minlength=NI * NB).reshape(NI, NB).astype(float)
        c = np.bincount(fi * NB + b, weights=fy, minlength=NI * NB).reshape(NI, NB)
        nt, ct, nb = n.sum(1), c.sum(1), n.sum(0)
        E = nt[:, None] * nb[None] / nb.sum()
        big = nt >= 200
        disp = ((n[big] - E[big]) ** 2 / E[big]).sum() / (big.sum() * (NB - 1))
        # residuals per (item, bucket) with enough rows; leave-bucket-out CTR baseline
        rs, ss, ws = [], [], []
        for k in range(NB):
            mm = big & (n[:, k] >= 30) & (nt - n[:, k] >= 100)
            r = lgt(c[mm, k], n[mm, k]) - lgt(ct[mm] - c[mm, k], nt[mm] - n[mm, k])
            s = np.log(n[mm, k] / E[mm, k])
            r -= np.average(r, weights=n[mm, k]); s -= np.average(s, weights=n[mm, k])
            rs.append(r); ss.append(s); ws.append(n[mm, k])
        r, s, w = np.concatenate(rs), np.concatenate(ss), np.concatenate(ws)
        cw = np.cov(r, s, aweights=w); corr = cw[0, 1] / np.sqrt(cw[0, 0] * cw[1, 1]); slope = cw[0, 1] / cw[1, 1]
        # null slope from binomial noise alone: permute the share residual within bucket
        rng = np.random.default_rng(0); nulls = []
        for _ in range(20):
            sp_ = np.concatenate([x[rng.permutation(len(x))] for x in ss]); cv = np.cov(r, sp_, aweights=w); nulls.append(cv[0, 1] / cv[1, 1])
        # persistence: share residual of bucket k vs k-1 (items in both)
        pr = []
        for k in range(1, NB):
            mm = big & (n[:, k] >= 30) & (n[:, k - 1] >= 30)
            pr.append(np.corrcoef(np.log(n[mm, k] / E[mm, k]), np.log(n[mm, k - 1] / E[mm, k - 1]))[0, 1])
        print(f'{wn} {bh}h buckets: items {big.sum():,}, dispersion {disp:.3f}; pairs {len(r):,}; '
              f'corr(CTR res, share res) {corr:+.4f}; elasticity dlogitCTR/dlogshare {slope:+.3f} (perm null sd {np.std(nulls):.3f}); '
              f'share-res lag-1 corr {np.nanmean(pr):+.3f}; sd share res {np.sqrt(cw[1, 1]):.3f}', flush=True)
        # split by item size: is it a small-count artefact?
        for lo, hi in ((200, 1000), (1000, 5000), (5000, 1e9)):
            it_ = np.concatenate([np.flatnonzero(big & (n[:, k] >= 30) & (nt - n[:, k] >= 100)) for k in range(NB)])
            mm = (nt[it_] >= lo) & (nt[it_] < hi)
            if mm.sum() > 100:
                cv = np.cov(r[mm], s[mm], aweights=w[mm]); print(f'     items with {lo}-{hi:g} imps: pairs {mm.sum():,} elasticity {cv[0, 1] / cv[1, 1]:+.3f} sd share {np.sqrt(cv[1, 1]):.3f}')
log('done')
