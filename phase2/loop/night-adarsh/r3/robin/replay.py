# Fast metrics on the round-2 replay table. Import: from replay import R, metrics
#   metrics(alt, base='p_r3') -> dict: realised and official score of alt and base, paired diffs with user-bootstrap SE
#   (300), halves, rows differing. alt / base = column name of R or a dict / Series rowid -> item.
# Realised = share of clicked rows where pick == click. Official = mean over ALL rows of q[pick] (q = modelled
# P(item chosen | slate, click), off-slate pick = 0). Run as script: prints the reproduction table.
import numpy as np, pandas as pd
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'
R = pd.read_pickle(H + 'replay_r2.pkl')
_U = pd.factorize(R.user)[0]; _NU = _U.max() + 1


def _picks(a):
    if isinstance(a, str): return R[a].values
    return R.rowid.map(pd.Series(a)).values          # rows missing from the dict score 0


def scores(p):
    won = np.array([c is not None and i == c for i, c in zip(p, R.click)], float)
    q = np.array([d.get(i, 0.0) for i, d in zip(p, R.q)])
    return won, q


def _se(x, den, B=300, seed=0):
    g = np.bincount(_U, weights=x, minlength=_NU); rng = np.random.default_rng(seed)
    return np.std([g[rng.integers(0, _NU, _NU)].sum() / den for _ in range(B)]) * 100


def metrics(alt, base='p_r3', mask=None):
    pa, pb = _picks(alt), _picks(base)
    if mask is None: mask = np.ones(len(R), bool)
    wa, qa = scores(pa); wb, qb = scores(pb); ck = R.clicked.values & mask; m = mask
    dr = np.where(ck, wa - wb, 0); do = np.where(m, qa - qb, 0); h = R.half.values
    return dict(rows=int(m.sum()), differ=int(((pa != pb) & m).sum()),
                real=wa[ck].mean() * 100, real_base=wb[ck].mean() * 100, d_real=dr.sum() / ck.sum() * 100, se_real=_se(dr, ck.sum()),
                off=qa[m].mean() * 100, off_base=qb[m].mean() * 100, d_off=do.sum() / m.sum() * 100, se_off=_se(do, m.sum()),
                d_off_h0=do[h == 0].sum() / (m & (h == 0)).sum() * 100, d_off_h1=do[h == 1].sum() / (m & (h == 1)).sum() * 100)


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    rows = []
    for k in ['p_r2ad', 'p_m2', 'p_nu', 'p_r3', 'p_e36', 'p_r3_alt', 'p_e36_alt']:
        d = metrics(k, 'p_r2ad'); d['pick'] = k; rows.append(d)
    for k in ['p_e36', 'p_e36_alt', 'p_r3_alt']:
        d = metrics(k, 'p_r3'); d['pick'] = k + ' vs r3'; rows.append(d)
    print(pd.DataFrame(rows).set_index('pick').round(2).to_string())
