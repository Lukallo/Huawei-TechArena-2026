# Round-1 replay metrics (exact where on the real slate) for the sim.py policies vs mode 2 and vs current mode 4.
# EST: on-slate exact; off-slate = cfac * p0 (p0 = current mode-4 decision probability, cfac measured as in bestresp/est.py).
import sys, numpy as np, pandas as pd
from sim import prep, dec_p
rng = np.random.default_rng(11)
for T in sys.argv[1:]:
    te, e_new = prep(T); te['p0'] = dec_p(te, e_new, [(1, 0, 0, 0, 0)])
    x = te.set_index(['rowid', 'item'])
    picks = pd.read_pickle(f'picks_T{T}.pkl')
    def tab(pk):
        d = x.loc[list(zip(pk.index, pk.values)), ['user', 'half', 'on_slate', 'y', 'p0', 'io', 'f_pool', 'nclk']].reset_index()
        return d
    m4 = tab(picks['mode4 current (q=0)']); add = m4[(m4.f_pool <= .5) & m4.io & (m4.nclk > 0)]; cfac = add.y.sum() / add.p0.sum()
    T_ = {k: tab(v).assign(est=lambda d: np.where(d.on_slate == 1, d.y, cfac * d.p0)) for k, v in picks.items()}
    print(f'===== T={T} cfac {cfac:.3f} (n={len(add)})')
    out = []
    for k, a in T_.items():
        r = dict(policy=k, onsl=a.on_slate.mean() * 100, os_score=a.y.sum() / a.on_slate.sum() * 100, LB=a.y.mean() * 100, EST=a.est.mean() * 100)
        for nm, b in (('m2', T_['mode2 shipped (most-clicked)']), ('m4', T_['mode4 current (q=0)'])):
            both = ((a.on_slate == 1) & (b.on_slate == 1) & (a.item != b.item)).values
            dl = (a.y - b.y).values; de = (a.est - b.est).values
            g = pd.DataFrame(dict(u=a.user, dl=dl, de=de, dh=np.where(both, dl, 0), nb=both, n=1)).groupby('u').sum().values
            bs = np.array([(lambda s: (s[0] / s[4], s[1] / s[4], s[2] / max(s[3], 1)))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(300)]).std(0) * 100
            h = a.half.values
            r.update({f'dLB_{nm}': f'{dl.mean()*100:+.2f}({bs[0]:.2f})', f'dEST_{nm}': f'{de.mean()*100:+.2f}({bs[1]:.2f}) h {de[h==0].mean()*100:+.2f}/{de[h==1].mean()*100:+.2f}',
                      f'h2h_{nm}': f'n={both.sum()} {dl[both].mean()*100 if both.sum() else 0:+.1f}({bs[2]:.1f})'})
        out.append(r)
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
    print(pd.DataFrame(out).round(2).to_string(index=False))
