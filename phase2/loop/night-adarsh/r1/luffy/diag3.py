# Reinforcement test: does the consensus item (past click rivals offered most, F) gain on the default pick P as the round goes on?
import sys; sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/luffy')
from lib import *
for Td in [1.0, 2.0, 3.0]:
    R, C, T = load(Td)
    C['fp'] = C.f_pool.fillna(0) + C.n * 1e-4 + C['last'] * 1e-14
    F = C.loc[C.groupby('rowid').fp.idxmax()].set_index('rowid')
    R['F'] = R.rowid.map(F.item); R['fF'] = R.rowid.map(F.f_pool)
    fP = C.set_index(['rowid', 'item']).f_pool; R['fP'] = [fP.get((a, b), np.nan) for a, b in zip(R.rowid, R.r3t)]
    R['wP'] = R.r3t == R.click; R['wF'] = R.F == R.click
    R['onF'] = [a in s for a, s in zip(R.F, R.slate)]; R['onP'] = [a in s for a, s in zip(R.r3t, R.slate)]
    x = R[(R.F != R.r3t) & (R.r3 == R.r3t)]
    for lo, hi in [(0, 0.5), (0.5, 1.01)]:
        z = x[(x.fF - x.fP.fillna(0) > lo) & (x.fF - x.fP.fillna(0) <= hi)]; g = z.groupby('sd')
        print(f'T={Td} F!=P, f_pool gap ({lo},{hi}]: {len(z)}')
        print(pd.DataFrame(dict(n=g.size(), winP=g.wP.mean()*100, winF=g.wF.mean()*100, onP=g.onP.mean()*100, onF=g.onF.mean()*100)).round(1).to_string())
