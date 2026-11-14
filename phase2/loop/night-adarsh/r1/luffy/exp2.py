# Time-aware conditional logit over the user's valid past clicks: features include the row's own timestamp
# (days since history end s, item age at row time, time to expiry, recency at row time) and s-interactions.
# Fit on frame A's test rows (click among candidates), apply to frame B; pair vs r3. Controls: no-s model, shuffled-ts model.
import sys; sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/luffy'); sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin')
from lib import *
from bestresp_r3 import _clogit
def feats(C, T, tcol, inter):
    t = C[tcol].values; s = (t - T) / DAY
    X = dict(ln=np.log1p(C.n), rel=C.n / C.groupby('rowid').n.transform('max'), top=(C.n == C.groupby('rowid').n.transform('max')).astype(float),
             dsum=C.dsum, rec=np.log1p((t - C['last'].values) / DAY), lfirst=np.log1p((t - C['first'].values) / DAY),
             iage=np.log1p(np.maximum(t - C.vf.values, 0) / DAY), ttl=np.log1p(np.maximum(C.vt.values - t, 0) / DAY),
             fp=C.f_pool.fillna(0), lsh=np.log1p(C.nshow), p=C.p.fillna(0))
    if inter:
        for k in ['ln', 'top', 'dsum', 'rec', 'lfirst', 'iage', 'ttl', 'fp', 'p']: X[k + '_s'] = X[k] * s
    return pd.DataFrame(X).values.astype(float)
F = {}
for Td in [1.0, 2.0]:
    R, C, T = load(Td); C = C.sort_values(['rowid', 'item']).reset_index(drop=True)
    rng = np.random.default_rng(3); tsh = dict(zip(R.rowid, rng.permutation(R.ts.values))); C['ts_sh'] = C.rowid.map(tsh)
    F[Td] = (R, C, T)
for A, Bt in [(1.0, 2.0), (2.0, 1.0)]:
    print(f'=== fit on T={A}, test on T={Bt}')
    for name, tcol, inter in [('time-aware', 'ts', True), ('no s-interaction', 'ts', False), ('shuffled-ts', 'ts_sh', True)]:
        R, C, T = F[A]; ok = C.groupby('rowid').y.transform('max') == 1; Ct = C[ok]
        w, mu, sd = _clogit(feats(Ct, T, tcol, inter), Ct.y.values.astype(float), Ct.rowid.factorize()[0])
        R2, C2, T2 = F[Bt]; v = ((feats(C2, T2, tcol, inter) - mu) / sd) @ w
        pk = argmax_pick(C2, v); sw = R2.r3 != R2.r3t
        pk = pk.where(~pk.index.isin(R2.rowid[sw]), R2.set_index('rowid').r3)
        o, won = evalp(R2, pk, name=name)
        R2['_w'] = won
        if name == 'time-aware': print('   by stale day LB:', R2.groupby('sd')._w.mean().mul(100).round(2).to_dict(), ' r3:', (R2.r3 == R2.click).groupby(R2.sd).mean().mul(100).round(2).to_dict())
