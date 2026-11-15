# Step 2b/3: raw (off-slate = 0) vs corrected scores of each round-3 candidate, paired vs p_r3, user bootstrap (300) and halves.
import numpy as np, pandas as pd
S = 'C:/ta/scratch/robin/'
import sys; sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
from replay import R
C = pd.read_pickle(S + 'cand.pkl'); I = pd.read_pickle(S + 'ins.pkl').set_index(['e', 'item'])
assert (C.rowid.values == R.rowid.values).all()
u = pd.factorize(C.user)[0]; nu = u.max() + 1; h = C.half.values; ck = C.clicked.values; n = len(C)
def se(x, den, B=300):
    g = np.bincount(u, weights=x, minlength=nu); rng = np.random.default_rng(0)
    return np.std([g[rng.integers(0, nu, nu)].sum() / den for _ in range(B)]) * 100
VAR = ['raw', 'q_keep', 'q_simple', 'q_swap']
def sc(col):
    p = C[col].values; out = {}
    on = np.array([x in s for x, s in zip(p, C.slate)])
    qon = np.array([d.get(x, 0.0) for x, d in zip(p, R.q)]); won = np.array([c is not None and x == c for x, c in zip(p, C.click)], float)
    for v in VAR:
        if v == 'raw': qx = np.zeros(n)
        else: qx = np.array([I[v].get((e, x), 0.0) if not o else 0.0 for e, x, o in zip(C.event_id, p, on)])
        out[v] = (np.where(on, won, qx), np.where(on, qon, qx))   # realised (clicked rows used), official (all rows)
    return out, on
base, _ = sc('p_r3'); rows = []
for k in ['p_r3', 'p_e36', 'p_r3_alt', 'p_e36_alt', 'p_m0.05', 'p_m0.15', 'p_ratio_a0b6']:
    a, on = sc(k)
    for v in VAR:
        dr = np.where(ck, a[v][0] - base[v][0], 0); do = a[v][1] - base[v][1]
        rows.append(dict(cand=k, var=v, real=a[v][0][ck].mean() * 100, off=a[v][1].mean() * 100,
                         d_real=dr.sum() / ck.sum() * 100, se_real=se(dr, ck.sum()), d_off=do.sum() / n * 100, se_off=se(do, n),
                         h0=do[h == 0].sum() / (h == 0).sum() * 100, h1=do[h == 1].sum() / (h == 1).sum() * 100,
                         d_off_clicked_part=np.where(ck, do, 0).sum() / n * 100))
T = pd.DataFrame(rows); T['z_off'] = T.d_off / T.se_off
pd.set_option('display.width', 250); print(T.round(3).to_string(index=False))
T.to_csv('C:/ta/night-adarsh/phase2/loop/night-adarsh/r5/robin/corrected.csv', index=False)
# e36 gain over +0.14: correction share
for v in VAR[1:]:
    x = T[(T.cand == 'p_e36')]; print('e36 official', v, 'minus raw', round(x[x['var'] == v].d_off.iat[0] - x[x['var'] == 'raw'].d_off.iat[0], 3))
# ranking per variant
for v in VAR: print(v, 'official rank:', ' > '.join(T[T['var'] == v].sort_values('d_off', ascending=False).cand.str[2:]))
for v in VAR: print(v, 'realised rank:', ' > '.join(T[T['var'] == v].sort_values('d_real', ascending=False).cand.str[2:]))
