# Score emu_res.pkl: each policy vs mode 4 on the targeted segment's clicked rows; user-bootstrap SEs (300).
import sys, numpy as np, pandas as pd
pd.set_option('display.width', 250)
rng = np.random.default_rng(5)
res = pd.read_pickle('emu_res.pkl')
segsel = sys.argv[1] if len(sys.argv) > 1 else 'all'
out = []
for Td, (d, nall) in res.items():
    if segsel != 'all': d = d[d.seg == segsel]
    b = d[d.pol == 'mode4'].set_index('rowid')
    for pol in d.pol.unique():
        if pol == 'mode4': continue
        x = d[d.pol == pol].set_index('rowid').join(b[['item', 'on', 'y', 'est']], rsuffix='_b')
        for hv in ['all', 0, 1]:
            z = x if hv == 'all' else x[x.half == hv]
            ch = z.item != z.item_b; both = ch & (z.on == 1) & (z.on_b == 1)
            z = z.assign(dl=z.y - z.y_b, de=z.est - z.est_b, dh=np.where(both, z.y - z.y_b, 0), nb=both.astype(int))
            g = z.groupby('u')[['dl', 'de', 'dh', 'nb']].sum(); g['n'] = z.groupby('u').size(); G = g.values
            bs = np.array([(lambda s: (s[0] / s[4], s[1] / s[4], s[2] / max(s[3], 1)))(G[rng.integers(0, len(G), len(G))].sum(0)) for _ in range(300)]).std(0) * 100
            nchg = ch.sum()
            out.append(dict(T=Td, pol=pol, half=hv, n=len(z), chg=nchg, on=z.on.mean() * 100, on_b=z.on_b.mean() * 100,
                            LB=z.y.mean() * 100, dLB=z.dl.mean() * 100, seLB=bs[0], h2h_n=int(both.sum()),
                            h2h=z.dl[both].mean() * 100 if both.any() else np.nan, se_h2h=bs[2],
                            EST=z.est.mean() * 100, EST_b=z.est_b.mean() * 100, dEST=z.de.mean() * 100, seEST=bs[1],
                            dEST_chg=z.de[ch].mean() * 100 if nchg else np.nan, pts_total=z.de.sum() / nall * 100 * (2 if hv != 'all' else 1)))
o = pd.DataFrame(out).round(2)
print(o.to_string())
