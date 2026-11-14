# Drift test: among rows where the most-recent past click (L) differs from the r3 default pick (P),
# does the click move from P to L as days since history end grow? Also 2nd-ranked item and non-past clicks.
import sys; sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/luffy')
from lib import *
for Td in [1.0, 2.0, 3.0]:
    R, C, T = load(Td)
    L = C.loc[C.groupby('rowid')['last'].idxmax()].set_index('rowid').item
    sc = C.n + C.dsum * 1e-3 + C['last'] * 1e-13; C['sc'] = sc
    C2 = C[C.item != C.rowid.map(R.set_index('rowid').r3t)]
    S = C2.loc[C2.groupby('rowid').sc.idxmax()].set_index('rowid').item   # 2nd-ranked
    R['L'] = R.rowid.map(L); R['S'] = R.rowid.map(S)
    R['wP'] = R.r3t == R.click; R['wL'] = R.L == R.click; R['wS'] = R.S == R.click
    R['onP'] = [a in s for a, s in zip(R.r3t, R.slate)]; R['onL'] = [a in s for a, s in zip(R.L, R.slate)]; R['onS'] = [a in s for a, s in zip(R.S, R.slate)]
    x = R[(R.L != R.r3t) & (R.r3 == R.r3t)]
    g = x.groupby('sd'); print(f'T={Td} rows L!=P: {len(x)} of {len(R)}')
    print(pd.DataFrame(dict(n=g.size(), winP=g.wP.mean()*100, winL=g.wL.mean()*100, onP=g.onP.mean()*100, onL=g.onL.mean()*100)).round(1).to_string())
    y = R[R.S.notna() & (R.r3 == R.r3t)]; g = y.groupby('sd')
    print(pd.DataFrame(dict(n=g.size(), winP=g.wP.mean()*100, winS=g.wS.mean()*100, onS=g.onS.mean()*100)).round(1).to_string())
