import sys, numpy as np, pandas as pd
from score_r import prep, sig
for Td in sys.argv[1:]:
    te, rr, co = prep(Td)
    x = te[(te.item == te.ours) & (te.on_slate == 1)].copy()
    r = x.rowid.values; ex = np.exp(x.v.values); Sa = rr.S_act.reindex(r).values; na = rr.n.reindex(r).values
    a = co['b0'] + co['Iu'] * np.log(rr.Su) + sum(co[f] * rr[f] for f in ['lhclk', 'noclk_ever', 'ctr_all', 'ctr_pool', 'lgap', 'n24', 'lfreeze']); ar = a.reindex(r).values
    x['pw'] = sig(ar + co['I'] * np.log(Sa) + co['ln'] * np.log(na))
    x['pwo'] = sig(ar + co['I'] * np.log(np.maximum(Sa - ex, 1e-3)) + co['ln'] * np.log(np.maximum(na - 1, 1)))
    for nm, m in [('we-added past click (f<=.5)', (x.f_pool <= 0.5) & (x.nclk > 0)), ('we-added never clicked (f<=.5)', (x.f_pool <= 0.5) & (x.nclk == 0)), ('duplicate (f>.5)', x.f_pool > 0.5)]:
        y = x[m]; print(Td, nm, 'n', len(y), 'actual click %.3f  model with ours %.3f  model without ours %.3f' % (y.clicked.mean(), y.pw.mean(), y.pwo.mean()))
        if nm.startswith('we-added past'):
            y = y.assign(b=pd.qcut(y.pw - y.pwo, 4, duplicates='drop'))
            print('   by predicted lift quartile (lift, actual, with, without):', ' | '.join('%.2f %.2f %.2f %.2f' % tuple(t) for t in y.assign(l=y.pw - y.pwo).groupby('b', observed=True)[['l', 'clicked', 'pw', 'pwo']].mean().values))
    al = sig(a + co['I'] * np.log(rr.S_act) + co['ln'] * np.log(rr.n)); print(Td, 'all test rows: actual click %.3f model %.3f' % (rr.clicked.mean(), al.mean()))
