"""probe1.py - bomb finder r1: per-row-position (time within round) and per-user rotation policies vs missdecay.
Leak-free: a pick uses only (a) the pre-round history h (frozen at round start), (b) the row's own timestamp and
(c) the user's OTHER x_pred row timestamps (known at x_pred time). No label outcome enters any pick.
Usage: python probe1.py [diag|h1|h2|confirm]
"""
import sys
sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import numpy as np, pandas as pd
import score_warm as sw

pd.set_option('display.width', 250)
D = sw.data()
X = pd.read_parquet(f'{sw.R2IN}/x_pred.parquet')
X = X.sort_values(['user_id', 'timestamp'])
X['k'] = X.groupby('user_id').cumcount() + 1                     # row position within the user's round (1..15)
X['gap'] = X.groupby('user_id').timestamp.diff().fillna(1e9)     # seconds since the user's previous x_pred row
X['sess'] = (X.gap > 1800).groupby(X.user_id).cumsum()           # session index (30-min gap) from x_pred times only
K = {(u, t): (k, s) for u, t, k, s in zip(X.user_id, X.timestamp, X.k, X.sess)}


def ranked(h, ts, valid, m=0.1, d=0.1):
    out = []
    for it, (c, s, since, lt, lj) in h.stats.items():
        if c <= 0 or not valid(it, ts):
            continue
        num = c - m * (s - c)
        out.append(((num / (1.0 + d * since) if num > 0 else num, lj), it, c, lj))
    out.sort(reverse=True)
    return out


def lastclick(h, ts, valid):
    r = ranked(h, ts, valid)
    return max(r, key=lambda x: x[3])[1] if r else None


def run(name, fn, splits=('select d1-3',)):
    res = sw.score(fn)
    r = res.loc[list(splits), ['rows', 'differ', 'onslate', 'LB', 'LB_ref', 'dLB', 'seLB', 'z', 'h2h_n', 'h2h_d', 'se_h2h']]
    print(f'--- {name}'); print(r.to_string()); sys.stdout.flush()
    return res


def diag():
    """Descriptive only (uses labels to DESCRIBE, never to pick): hit by row position for fixed rules."""
    w = D['warm'].copy(); H, V = D['hist'], D['valid']
    w['k'] = [K[(u, t)][0] for u, t in zip(w.user_id, w.timestamp)]
    w = w[w.day <= 3]
    rk = [ranked(H[u], t, V) for u, t in zip(w.user_id, w.timestamp)]
    w['p1'] = [r[0][1] for r in rk]
    w['p2'] = [r[1][1] if len(r) > 1 else None for r in rk]
    w['lc'] = [max(r, key=lambda x: x[3])[1] for r in rk]
    w['h1'] = (w.p1 == w.ci); w['h2'] = (w.p2 == w.ci); w['hl'] = (w.lc == w.ci)
    w['kb'] = pd.cut(w.k, [0, 1, 2, 4, 8, 15])
    print(w.groupby('kb', observed=True)[['h1', 'h2', 'hl']].agg(['mean', 'size']).round(3).to_string())
    # does the user's winner persist between consecutive clicked rows? (descriptive: the ceiling of in-round state)
    w = w.sort_values(['user_id', 'timestamp'])
    w['prevci'] = w.groupby('user_id').ci.shift()
    m = w.prevci.notna()
    print('P(winner = previous clicked row winner)', round((w.ci[m] == w.prevci[m]).mean(), 3),
          ' P(winner = p1)', round(w.h1[m].mean(), 3))
    # per-user constant oracle vs per-row oracle among top-2 (how much can a per-user choice gain at most?)
    g = w.groupby('user_id')
    best_user = g.apply(lambda d: max(d.h1.sum(), d.h2.sum())).sum() / len(w)
    print('per-user best of {p1 for all rows, p2 for all rows} (leaky ceiling):', round(best_user * 100, 2),
          ' p1 always:', round(w.h1.mean() * 100, 2))


# ---- H1: time-within-round. Early rows (k <= K0 or first session) -> most recent valid click; later rows -> missdecay
def h1(K0, only_first_session=False):
    def f(h, ts, valid):
        k, s = K[(h_user[id(h)], ts)]
        if (s == 1) if only_first_session else (k <= K0):
            return lastclick(h, ts, valid)
        return None
    return f


# ---- H2: per-user rotation across rows between missdecay's top-2 when they are close (ratio >= rho)
def h2(rho, period=2, phase=0):
    def f(h, ts, valid):
        r = ranked(h, ts, valid)
        if len(r) < 2 or r[0][0][0] <= 0:
            return None
        if r[1][0][0] / r[0][0][0] < rho:
            return None
        k, s = K[(h_user[id(h)], ts)]
        return r[1][1] if (k + phase) % period == 0 else None
    return f


h_user = {id(h): u for u, h in D['hist'].items()}

if __name__ == '__main__':
    what = sys.argv[1:] or ['diag', 'h1', 'h2']
    if 'diag' in what:
        diag()
    if 'h1' in what:
        for K0 in (1, 2, 3):
            run(f'H1 lastclick on rows k<={K0}', h1(K0))
        run('H1 lastclick on first session', h1(0, True))
    if 'h2' in what:
        for rho in (0.9, 0.7, 0.5):
            run(f'H2 rotate top-2 every 2nd row, ratio>={rho}', h2(rho))
        run('H2 rotate top-2 every 3rd row, ratio>=0.7', h2(0.7, 3))
    print('DONE')
