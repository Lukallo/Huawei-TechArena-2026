# Day-aware kernels: does the best count/recency trade-off depend on the row's own timestamp?
import sys; sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/luffy')
from lib import *
res = []
for Td in [1.0, 2.0]:
    R, C, T = load(Td); print(f'=== T={Td} rows {len(R)}')
    sw = R.r3 != R.r3t   # rival-switched rows: keep r3
    keep = lambda pk: pk.where(~pk.index.isin(R.rowid[sw]), R.set_index('rowid').r3)
    base = argmax_pick(C, C.n + C.dsum * 1e-3 + C['last'] * 1e-13)
    print('  reproduce r3t:', np.mean(base.reindex(R.rowid).values == R.r3t.values))
    evalp(R, keep(base), name='repro r3 (should be 0)')
    rng = np.random.default_rng(1)
    tsh = dict(zip(R.rowid, rng.permutation(R.ts.values)))           # shuffled row timestamps (control)
    C['ts_sh'] = C.rowid.map(tsh)
    def kern(tcol, d, c):
        t = C[tcol].values
        return np.array([sum(((tt - x) / DAY + c) ** -d for x in xs) for tt, xs in zip(t, C.cts.values)])
    for d in [0.25, 0.5, 1.0, 2.0]:
        for c in [0.25, 1.0]:
            sc = kern('ts', d, c); o, _ = evalp(R, keep(argmax_pick(C, sc + C['last'] * 1e-13)), name=f'power d={d} c={c}')
            scs = kern('ts_sh', d, c); oc, _ = evalp(R, keep(argmax_pick(C, scs + C['last'] * 1e-13)), name=f'   control shuffled-ts')
            # within-count-tie only (keeps count primary, kernel breaks ties): day-aware tie-break
            o2, _ = evalp(R, keep(argmax_pick(C, C.n * 1e6 + sc + C['last'] * 1e-13)), name=f'   tie-break only')
            o3, _ = evalp(R, keep(argmax_pick(C, C.n * 1e6 + scs + C['last'] * 1e-13)), name=f'   tie-break shuffled-ts')
            res += [(Td, 'power', d, c, o['dLB'], o['SE'], oc['dLB'], o2['dLB'], o2['SE'], o3['dLB'])]
pd.DataFrame(res, columns='T fam d c dLB SE ctrl dLB_tie SE_tie ctrl_tie'.split()).to_csv(
    'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/luffy/exp1.csv', index=False)
