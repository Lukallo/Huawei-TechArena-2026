# per-candidate calibration: won / predicted p by candidate category, on rows where outcome is exact
import sys, numpy as np, pandas as pd
pd.set_option('display.width', 250)
for T in sys.argv[1:]:
    d = pd.read_pickle(f'd_T{T}.pkl'); d = d[d.warm]
    d['isarg'] = d.p.values == d.groupby('rowid').p.transform('max').values
    s = (d.nclk + d.last_clk / 1e10).where(d.nclk > 0, -1); d['isship'] = s.values == s.groupby(d.rowid).transform('max').values
    on = d[d.on_slate == 1]
    segs = {
     'ADDED past (ours, f=0)': on.io & (on.f_pool == 0) & (on.cat == 'past'),
     'ADDED past (ours, 0<f<=.5)': on.io & (on.f_pool > 0) & (on.f_pool <= .5) & (on.cat == 'past'),
     'ADDED shown-noclk (ours, f<=.5)': on.io & (on.f_pool <= .5) & (on.cat == 'shown'),
     'ADDED never-shown (ours)': on.io & (on.cat == 'never'),
     'never-shown on slate, not ours': ~on.io & (on.cat == 'never'),
     'rival past f>.5': ~on.io & (on.f_pool > .5) & (on.cat == 'past'),
     'rival past f<=.5 (on slate anyway)': ~on.io & (on.f_pool <= .5) & (on.cat == 'past'),
     'rival shown-noclk f>.5': ~on.io & (on.f_pool > .5) & (on.cat == 'shown'),
     'rival shown-noclk f<=.5': ~on.io & (on.f_pool <= .5) & (on.cat == 'shown'),
    }
    for nm, m in segs.items():
        for sub, mm in [('all', m), ('argmax', m & on.isarg), ('argmax&notship', m & on.isarg & ~on.isship), ('ship', m & on.isship)]:
            x = on[mm]
            if len(x) < 15: continue
            se = np.sqrt(x.y.var() / x.user.nunique()) / max(x.p.mean(), 1e-9)
            bins = ''
            if sub == 'all' and len(x) > 300:
                g = x.groupby(pd.cut(x.p, [0, .1, .25, .5, .75, 1.0]), observed=True).agg(p=('p', 'mean'), w=('y', 'mean'), n=('y', 'size'))
                bins = ' '.join('%.2f/%.2f(%d)' % tuple(r) for r in g.values)
            print(f'T{T} {nm:36s} {sub:15s} n {len(x):5d} users {x.user.nunique():4d} p {x.p.mean():.3f} won {x.y.mean():.3f} c {x.y.mean()/x.p.mean():.2f} (~se {se:.2f}) {bins}')
