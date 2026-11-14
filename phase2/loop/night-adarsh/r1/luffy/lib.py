import numpy as np, pandas as pd
O = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/luffy/'
R0 = 1736380800; DAY = 86400; B = 300
def load(Td):
    R = pd.read_pickle(O + f'rows_T{Td}.pkl'); C = pd.read_pickle(O + f'cand_T{Td}.pkl')
    T = R0 + int(Td * DAY); R['s'] = (R.ts - T) / DAY; R['sd'] = R.s.astype(int)
    C = C.merge(R[['rowid', 'ts', 's', 'r3', 'r3t']], on='rowid')
    return R, C, T
def boot(users, x, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.DataFrame(dict(u=users, x=x.astype(float))).groupby('u').x.agg(['sum', 'size']).values
    bs = [(lambda s: s[0] / s[1])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]
    return np.std(bs) * 100
def evalp(R, pk, base='r3', name='', quiet=False):
    """pk: Series rowid->item. returns dict with LB, dLB, SE, differ, h2h."""
    it = R.rowid.map(pk).where(lambda x: x.notna(), R[base]).values
    won = it == R.click.values; bw = R[base].values == R.click.values
    on = np.array([i in s for i, s in zip(it, R.slate)]); bon = np.array([i in s for i, s in zip(R[base].values, R.slate)])
    U = R.u.values; d = won.astype(float) - bw
    both = on & bon & (it != R[base].values)
    out = dict(name=name, LB=won.mean() * 100, dLB=d.mean() * 100, SE=boot(U, d), differ=np.mean(it != R[base].values) * 100,
               onsl=on.mean() * 100, h2h_n=int(both.sum()), h2h=(won[both].mean() - bw[both].mean()) * 100 if both.sum() else 0)
    if not quiet:
        print(f"  {name:34s} LB {out['LB']:.2f} dLB {out['dLB']:+.2f} (SE {out['SE']:.2f}) z {out['dLB']/max(out['SE'],1e-9):+.1f} differ {out['differ']:.1f}% onsl {out['onsl']:.2f} h2h n={out['h2h_n']} {out['h2h']:+.1f}", flush=True)
    return out, won
def argmax_pick(C, score):
    C = C.assign(_s=score)
    i = C.groupby('rowid')._s.idxmax()
    return C.loc[i].set_index('rowid').item
