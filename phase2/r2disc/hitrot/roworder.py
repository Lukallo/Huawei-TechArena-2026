# Row-order effect: rotation ('rot') vs one-hit-all-rows ('one') paired on the same rows; and per-exposure measured rates.
import numpy as np, pandas as pd
rng = np.random.default_rng(9)
res = pd.read_pickle('emu_res.pkl')
DEC = {'chain': [1, 0.84, 0.76, 0.65], 'flat2': [1, 1, 0.25, 0.25]}
for Td, (d, nall, cal) in res.items():
    r0 = {(h, k): (lambda z: (z.y.sum() + 10 * cal[cal.m <= 1].y.mean()) / (len(z) + 10))(cal[(cal.half == h) & (cal.kind == k) & (cal.m <= 1)]) for h in (0, 1) for k in ('one', 'nohist')}
    for a_, b_ in (('rot', 'one'), ('rot_new', 'one_new')):
        for dec in DEC:
            fresh = d.ishit & (d.uclk == 0)
            hv = np.array([r0[(1 - h, k)] for h, k in zip(d.half, d.seg)]) * np.array(DEC[dec])[d.m.clip(0, 3).values]
            dd = d.assign(est=np.where(d.on == 1, d.y, np.where(fresh, hv, 0.86 * d.p.fillna(0))))
            A = dd[dd.pol == a_].set_index('rowid'); B = dd[dd.pol == b_].set_index('rowid')
            j = A.join(B[['item', 'on', 'y', 'est', 'm']], rsuffix='_o'); dif = j.item != j.item_o
            both = dif & (j.on == 1) & (j.on_o == 1)
            line = []
            for hv_ in (0, 1):
                z = j[dif & (j.half == hv_)]; de = (z.est - z.est_o)
                g = de.groupby(z.u).sum().values; se = np.std([g[rng.integers(0, len(g), len(g))].sum() / len(z) for _ in range(300)]) * 100 if len(z) else np.nan
                line.append(f'half{hv_}: rows differ {len(z)} dEST {de.mean()*100:+.1f} ({se:.1f})')
            print(f'T={Td} {a_} vs {b_} [{dec}]', ' | '.join(line), f'| exact both-on-slate n {both.sum()} d {(j.y[both]-j.y_o[both]).mean()*100 if both.any() else float("nan"):+.0f}',
                  '| exposure index of rot pick on differing rows', j[dif].m.value_counts().sort_index().to_dict())
