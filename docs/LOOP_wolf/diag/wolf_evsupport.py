#!/usr/bin/env python3
"""Eval-side support check for a member / offset column (Marsellus 13:43): VA (pool va_rowidx order) vs EV (eval.npz row order).
Per delay day since the side's cut (val 0-2, eval 0-6): mean, within-slate sd, event-mean sd, Spearman with P5 (val: box2_PROBE_P5_va;
eval: box2_PROBE_P5.csv mapped by rowid), within-event Spearman with P5. KS va vs ev on raw values and on within-demeaned values (on
probit-rank-normalised columns per side, so scale conventions can't fake a shift).   python wolf_evsupport.py VA.npy EV.npy [EVORDER]"""
import sys, numpy as np, pandas as pd
from scipy.stats import ks_2samp, spearmanr, norm, rankdata
T0, DAY = 1737331200, 86400
va, ev = np.load(sys.argv[1]).astype(float).ravel(), np.load(sys.argv[2]).astype(float).ravel()
T = np.load('/home/user/cdev/data/train.npz'); E = np.load('/home/user/cdev/data/eval.npz')
ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; assert len(va) == len(ri) and len(ev) == len(E['r_rowid'])
pr = lambda v: norm.ppf(rankdata(v) / (len(v) + 1))
dv = ((T['e_ts'][T['r_ev'][ri]] - (T0 + 4 * DAY)) // DAY).astype(int); de = ((E['e_ts'][E['r_ev']] - (T0 + 7 * DAY)) // DAY).astype(int)
P5v = np.load('/home/user/br/box2_PROBE_P5_va.npy').astype(float)
c = pd.read_csv('/home/user/br/cand/box2_PROBE_P5.csv'); m = dict(zip(c.iloc[:, 0].astype(str), c.iloc[:, 1].astype(float)))
P5e = np.array([m[r] for r in E['r_rowid']])
zv, ze = pr(va), pr(ev)
def grp(z, P, d, evid, days, tag):
    o = np.argsort(evid, kind='stable'); zg = z[o].reshape(-1, 10); pg = P[o].reshape(-1, 10); dg = d[o].reshape(-1, 10)[:, 0]
    out = []
    for k in days:
        s = dg == k; a = zg[s]; b = pg[s]
        if s.sum() < 50: continue
        wsd = a.std(1).mean(); esd = a.mean(1).std(); rho = spearmanr(a.ravel(), b.ravel()).correlation
        wr = np.nanmean([spearmanr(a[i], b[i]).correlation for i in range(min(len(a), 3000))])
        out.append(f'd{k} n{s.sum()} mean {a.mean():+.3f} wsd {wsd:.3f} esd {esd:.3f} rhoP5 {rho:.3f} wrhoP5 {wr:.3f}')
    print(f'{tag}: ' + ' | '.join(out), flush=True)
grp(zv, P5v, dv, T['r_ev'][ri], range(3), 'VAL ')
grp(ze, P5e, de, E['r_ev'], range(7), 'EVAL')
dm = lambda z, evid: z - pd.Series(z).groupby(evid).transform('mean').values
print(f"KS va vs ev (probit-rank per side): raw {ks_2samp(zv, ze).statistic:.4f}; within-demeaned {ks_2samp(dm(zv, T['r_ev'][ri]), dm(ze, E['r_ev'])).statistic:.4f}; "
      f"day-0 only raw {ks_2samp(zv[dv == 0], ze[de == 0]).statistic:.4f}", flush=True)
print(f'overall Spearman with P5: val {spearmanr(va, P5v).correlation:.4f}, eval {spearmanr(ev, P5e).correlation:.4f}')
