# Score emu_res.pkl with explicit calibration scenarios; every policy vs mode 4 on the targeted rows' clicked rows.
# EST: on-slate rows exact. Off-slate FRESH hit (user never clicked it before T): r0[kind] (other user half, measured
# hit win share on clicked slates at prior displays 0-1, shrunk) x DEC[m] for the m-th display (m = real prior displays +
# our earlier offers). Off-slate other picks (mode 4): c x p (model prob), c = 'br' (bestresp harness value) or 'seg'
# (measured in this segment on mode-4 picks equal to our round-1 offer, which are on the slate because we added them).
import sys, numpy as np, pandas as pd
pd.set_option('display.width', 250)
rng = np.random.default_rng(5)
res = pd.read_pickle('emu_res.pkl')
CF = {1.0: 0.86, 2.0: 0.86, 3.0: 0.93, 4.0: 0.91}
DEC = {'chain': [1, 0.84, 0.76, 0.65], 'flat2': [1, 1, 0.25, 0.25]}   # research2 Markov chain / measured m0~m1, warm-ratio after
# in-segment c: pooled over T
a = pd.concat([d[(d.pol == 'mode4') & (d.seg == 'one') & (d.on == 1) & d.isours & ~(d.ishit & (d.uclk == 0))] for d, _, _ in res.values()])
CSEG = a.y.sum() / a.p.sum(); print(f'in-segment c for mode-4 added picks: n {len(a)} p {a.p.mean():.3f} y {a.y.mean():.3f} -> c {CSEG:.2f}')
pols = sys.argv[1].split(',') if len(sys.argv) > 1 else None
out = []
for Td, (d, nall, cal) in res.items():
    r0 = {(h, k): (lambda z: (z.y.sum() + 10 * cal[cal.m <= 1].y.mean()) / (len(z) + 10))(cal[(cal.half == h) & (cal.kind == k) & (cal.m <= 1)])
          for h in (0, 1) for k in ('one', 'nohist')}
    for dec in DEC:
        for cm in ('br', 'seg'):
            fresh = d.ishit & (d.uclk == 0)
            hv = np.array([r0[(1 - h, k)] for h, k in zip(d.half, d.seg)]) * np.array(DEC[dec])[d.m.clip(0, 3).values]
            c = CF[Td] if cm == 'br' else CSEG
            dd = d.assign(est=np.where(d.on == 1, d.y, np.where(fresh, hv, c * d.p.fillna(0))))
            b = dd[dd.pol == 'mode4'].set_index('rowid')
            for pol in dd.pol.unique():
                if pol == 'mode4' or (pols and pol not in pols): continue
                x = dd[dd.pol == pol].set_index('rowid').join(b[['item', 'on', 'y', 'est']], rsuffix='_b')
                for hvv in ['all', 0, 1]:
                    z = x if hvv == 'all' else x[x.half == hvv]
                    ch = z.item != z.item_b; both = ch & (z.on == 1) & (z.on_b == 1)
                    z = z.assign(dl=z.y - z.y_b, de=z.est - z.est_b, dh=np.where(both, z.y - z.y_b, 0), nb=both.astype(int))
                    g = z.groupby('u')[['dl', 'de', 'dh', 'nb']].sum(); g['n'] = z.groupby('u').size(); G = g.values
                    bs = np.array([(lambda s: (s[0] / s[4], s[1] / s[4], s[2] / max(s[3], 1)))(G[rng.integers(0, len(G), len(G))].sum(0)) for _ in range(200)]).std(0) * 100
                    out.append(dict(T=Td, dec=dec, c=cm, pol=pol, half=hvv, n=len(z), chg=int(ch.sum()), on=z.on.mean() * 100, on_b=z.on_b.mean() * 100,
                                    dLB=z.dl.mean() * 100, seLB=bs[0], h2h_n=int(both.sum()), h2h=z.dl[both].mean() * 100 if both.any() else np.nan,
                                    se_h2h=bs[2], EST=z.est.mean() * 100, EST_b=z.est_b.mean() * 100, dEST=z.de.mean() * 100, seEST=bs[1],
                                    pts=z.de.sum() / nall * 100 * (2 if hvv != 'all' else 1)))
o = pd.DataFrame(out).round(2)
o.to_pickle('score2.pkl')
print(o.to_string())
