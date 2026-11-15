# Zoro r6: e36 changed rows by miss era; PREV-round-only variant. Output -> z3.out
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
from replay import R
pd.set_option('display.width', 250)
T0 = time.time()
D = 'C:/ta/data/'; R1 = 1736380800; S = 1736812800; DAY = 86400
fb = pd.read_parquet(D + 'r2in/feedback_long.parquet', columns=['event_id', 'user_id', 'timestamp', 'itemID', 'clicked'])
cat = pd.read_parquet(D + 'r2in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
lab = pd.read_csv(D + 'r2lab/phase-2-round-2-labels.csv.gz', usecols=['event_id', 'user_id', 'timestamp', 'itemID', 'clicked'])
lab = lab[(lab.timestamp >= S) & (lab.timestamp < S + 5 * DAY)]
vf = dict(zip(cat.itemID, cat.valid_from)); vt = dict(zip(cat.itemID, cat.valid_to))
def events(df):
    g = df.groupby('event_id', sort=False); e = g.agg(user=('user_id', 'first'), t=('timestamp', 'first'), items=('itemID', tuple))
    c = df[df.clicked == 1].drop_duplicates('event_id').set_index('event_id').itemID; e['click'] = c.reindex(e.index); return e
E = pd.concat([events(fb), events(lab)]); del fb, lab
evu = {}
for u, t, it, c in zip(E.user, E.t, E['items'], E.click):
    evu.setdefault(u, []).append((t, it, c if isinstance(c, str) else None))
for u in evu: evu[u].sort(key=lambda e: e[0])
del E

def state(Ev, cut):
    cnt = {}; lastc = {}; since = {}; mt = {}; c1 = set()
    for j, (t, ds, cc) in enumerate(Ev):
        if t >= cut: break
        for ci in set(ds):
            if ci != cc:
                mt.setdefault(ci, []).append(t)
                if ci in lastc: since[ci] = since.get(ci, 0) + 1
        if cc is not None:
            cnt[cc] = cnt.get(cc, 0) + 1; lastc[cc] = j; since[cc] = 0
            if R1 <= t < S: c1.add(cc)
    mt = {k: np.array(v, float) for k, v in mt.items()}
    return cnt, lastc, since, mt, c1

def pick(st, t, m_old, m_cur, d=0.1):
    cnt, lastc, since, mt, _ = st
    val = [ci for ci in cnt if ci in vf and vf[ci] <= t < vt[ci]]
    if not val: return None
    def sc(ci):
        pen = 0.0
        if ci in mt:
            a = mt[ci]; pen = m_old * (a < S).sum() + m_cur * (a >= S).sum()
        num = cnt[ci] - pen
        return ((num / (1 + d * since.get(ci, 0))) if num > 0 else num, lastc[ci])
    return max(val, key=sc)

def era(st, it):
    a = st[3].get(it)
    if a is None or len(a) == 0: return 'none'
    s = [n for n, k in (('pre', (a < R1).sum()), ('r1', ((a >= R1) & (a < S)).sum()), ('r2', (a >= S).sum())) if k]
    return '+'.join(s)

users = R.user.values; ts = R.ts.values; qd = R.q.values; clk = R.click.values; half = R.half.values
pe36 = R.p_e36.values; U = pd.factorize(R.user)[0]; NU = U.max() + 1
def boot(x, den, B=300):
    g = np.bincount(U, weights=x, minlength=NU); rng = np.random.default_rng(0)
    n = len(g); return np.std([g[rng.integers(0, n, n)].sum() / den for _ in range(B)]) * 100
def score(p):
    q = np.array([d.get(i, 0.0) for i, d in zip(p, qd)]); w = np.array([c is not None and i == c for i, c in zip(p, clk)], float)
    return q, w
hasclk = np.array([c is not None for c in clk])

def frame(cut, rlo, rhi):
    m = (ts >= rlo) & (ts < rhi); idx = np.where(m)[0]; t_early = ts[idx].min() + 36 * 3600
    P = {k: pe36.copy() for k in ('OFF', 'ON', 'PREV')}; cls = {}; cache = {}
    for i in idx:
        u = users[i]
        if u not in cache: cache[u] = state(evu.get(u, []), cut)
        st = cache[u]
        if not st[0]: continue
        po = pick(st, ts[i], 0.1, 0.1)
        if po is None: continue
        P['OFF'][i] = po
        if ts[i] < t_early:
            P['ON'][i] = pick(st, ts[i], 0.2, 0.2); P['PREV'][i] = pick(st, ts[i], 0.2, 0.1)
        else:
            P['ON'][i] = po; P['PREV'][i] = po
        if P['ON'][i] != po:
            pr = P['ON'][i]
            cls[i] = ('dem:' + era(st, po), 'pro:' + era(st, pr), 'proclick_r1' if pr in st[4] else 'pro_no_r1click')
    return m, P, cls

def dline(m, qa, qb, wa, wb, sub=None):
    sub = m if sub is None else (m & sub)
    do = np.where(sub, qa - qb, 0); dr = np.where(sub & hasclk, wa - wb, 0); ck = m & hasclk
    r = dict(rows=int(sub.sum()), off=do.sum() / m.sum() * 100, se=boot(do, m.sum()))
    for h in (0, 1):
        mh = m & (half == h); r[f'h{h}'] = do[mh].sum() / mh.sum() * 100
    r['real'] = dr.sum() / ck.sum() * 100; r['se_r'] = boot(dr, ck.sum())
    return r

FR = [('A real r2 start', S, S, S + 5 * DAY), ('B1 cut d2', S + 2 * DAY, S + 2 * DAY, S + 4 * DAY),
      ('B2 cut d3', S + 3 * DAY, S + 3 * DAY, S + 5 * DAY), ('C stale', S, S + 3 * DAY, S + 5 * DAY)]
out = {}
for nm, cut, lo, hi in FR:
    m, P, cls = frame(cut, lo, hi)
    if nm.startswith('A'):
        print('A sanity OFF==p_r3', round((P['OFF'] == R.p_r3.values)[m].mean() * 100, 3), '% ; ON==p_e36', round((P['ON'] == pe36)[m].mean() * 100, 3), '%')
    sc = {k: score(P[k]) for k in P}; qb, wb = sc['OFF']
    print(f'\n==== {nm}: rows {m.sum()}, ON changed {len(cls)}, PREV changed {int(((P["PREV"] != P["OFF"]) & m).sum())}, PREV!=ON {int(((P["PREV"] != P["ON"]) & m).sum())}')
    rows = {}
    for k in ('ON', 'PREV'):
        rows[k + ' vs OFF'] = dline(m, sc[k][0], qb, sc[k][1], wb)
    print(pd.DataFrame(rows).T.round(2).to_string())
    tabs = {}
    keys = [('demoted era', lambda v: v[0]), ('promoted era', lambda v: v[1]), ('pro clicked r1', lambda v: v[2]),
            ('dem has same-round r2 miss', lambda v: 'yes' if 'r2' in v[0] else 'no'), ('full class', lambda v: ' '.join(v))]
    for key, fn in keys:
        g = pd.Series({i: fn(v) for i, v in cls.items()}, dtype=object); res = {}
        for val, n in g.value_counts().items():
            if n < 25 and key == 'full class': continue
            sub = np.zeros(len(R), bool); sub[g.index[g == val].values.astype(int)] = True
            res[val] = dline(m, sc['ON'][0], qb, sc['ON'][1], wb, sub)
        t = pd.DataFrame(res).T.round(2); tabs[key] = t; print(f'-- ON vs OFF by {key}'); print(t.to_string())
    out[nm] = (rows, tabs)
    sys.stdout.flush()
pd.to_pickle(out, 'C:/ta/scratch/zoro/z3_tables.pkl')
print('done', round(time.time() - T0), 's')
