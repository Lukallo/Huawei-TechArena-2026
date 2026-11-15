# Jotaro r6 frame 2: real round-2 start, early36 rows, e36 (p_e36) vs p_r3 split by user depth (round-1 events). Output -> j2.out
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
from replay import R, metrics
ev = pd.read_pickle('C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/ev.pkl')
n1 = {u: sum(1 for e in E if e[3]) for u, E in ev.items()}
d = R.user.map(n1).fillna(0).values; e = R.early36.values.astype(bool)
print('early36 rows', e.sum(), '; users >=10 r1 events among early rows', (e & (d >= 10)).sum(), ' <10', (e & (d < 10)).sum())
pd.set_option('display.width', 250); out = []
for nm, msk in [('all rows', np.ones(len(R), bool)), ('early all', e), ('early deep >=10', e & (d >= 10)), ('early shallow <10', e & (d < 10)),
                ('early deep >=15', e & (d >= 15)), ('early 1-9', e & (d >= 1) & (d < 10)), ('early 0 r1 ev', e & (d == 0)),
                ('late deep >=10', ~e & (d >= 10))]:
    r = metrics('p_e36', 'p_r3', mask=msk); r['frame'] = nm; out.append(r)
print(pd.DataFrame(out).set_index('frame')[['rows', 'differ', 'd_off', 'se_off', 'd_off_h0', 'd_off_h1', 'd_real', 'se_real']].round(3).to_string())
# round-1 events are 15 per round-1 user (degenerate split) -> split by total history events (pre-round + round-1) and past clicks
nt = R.user.map({u: len(E) for u, E in ev.items()}).fillna(0).values
nc = R.user.map({u: sum(1 for x in E if x[2] is not None) for u, E in ev.items()}).fillna(0).values
w = e & (nt > 0); qs = np.quantile(nt[w], [0.5]); qc = np.quantile(nc[w], [0.5])
print('\nr1 events per user values:', sorted(set(d.astype(int)))[:5], '; early rows with history: total events median', qs[0], ', past clicks median', qc[0])
out = []
for nm, msk in [(f'early total ev > {qs[0]:.0f}', w & (nt > qs[0])), (f'early total ev <= {qs[0]:.0f}', w & (nt <= qs[0])),
                ('early total ev >= 40', w & (nt >= 40)), (f'early past clicks > {qc[0]:.0f}', w & (nc > qc[0])), (f'early past clicks <= {qc[0]:.0f}', w & (nc <= qc[0]))]:
    r = metrics('p_e36', 'p_r3', mask=msk); r['frame'] = nm; out.append(r)
print(pd.DataFrame(out).set_index('frame')[['rows', 'differ', 'd_off', 'se_off', 'd_off_h0', 'd_off_h1', 'd_real', 'se_real']].round(3).to_string())
