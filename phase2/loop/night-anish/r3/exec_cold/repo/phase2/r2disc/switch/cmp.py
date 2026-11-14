import sys, os, numpy as np, pandas as pd
import ev
pd.set_option('display.width', 250)
ALL = ('past_hi', 'past_lo', 'never', 'shown_hi', 'shown_lo')
pols = {f'cur d={d}': dict(elig=ALL, delta=d) for d in [0, .05, .1, .15, .2, .3]}
pols.update({f'lo+nv d={d}': dict(elig=('past_lo', 'never'), delta=d) for d in [.05, .1]})
out = []
for T in sys.argv[2:]:
    os.chdir(sys.argv[1]); d = ev.load(T); os.chdir('..')
    on = d[d.on_slate == 1]; pn = on.p / on.groupby('rowid').p.transform('sum')  # on-slate renormalised loglik proxy
    ex = np.exp(on.v); ll = np.log((ex / ex.groupby(on.rowid).transform('sum'))[on.y == 1]).mean()
    print(sys.argv[1], T, 'true-slate test loglik per clicked row (items known to user only)', round(ll, 4), 'top1 acc', round((on.loc[on.v.groupby(on.rowid).idxmax()].y.mean()), 4))
    for k, kw in pols.items():
        r = ev.score(ev.policy(d, **kw)); r.update(pol=k, T=T); out.append(r)
print(pd.DataFrame(out).set_index(['T', 'pol']).round(2).drop(columns=['EST']).to_string())
