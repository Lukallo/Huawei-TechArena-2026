# Zoro r5 Q2: missdecay miss penalty by miss era / age. See PREREG.md. Output -> z1.out (run from this folder).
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
print('events loaded', round(time.time() - T0), 's', flush=True)

# variants: name -> (m_old, m_recent, H_days or None)
V = {'base m0.1': (0.1, 0.1, None),
     'm0.05': (0.05, 0.05, None), 'm0.075': (0.075, 0.075, None), 'm0.15': (0.15, 0.15, None),
     'old0.05/rec0.1': (0.05, 0.1, None), 'old0.1/rec0.2': (0.1, 0.2, None),
     'old0.1/rec0.05': (0.1, 0.05, None), 'old0.2/rec0.1': (0.2, 0.1, None),
     'age H3 m0.1': (0.1, 0.1, 3.0), 'age H7 m0.1': (0.1, 0.1, 7.0), 'age H3 m0.2': (0.2, 0.2, 3.0)}
EARLY = (0.2, 0.2, None)

def state(Ev, cut, rec_lo):
    cnt = {}; lastc = {}; since = {}; mt = {}; mr = {}   # mt: item -> list of miss times; mr: list of is-recent flags
    for j, (t, ds, cc) in enumerate(Ev):
        if t >= cut: break
        for ci in set(ds):
            if ci != cc:
                mt.setdefault(ci, []).append(t); mr.setdefault(ci, []).append(t >= rec_lo)
                if ci in lastc: since[ci] = since.get(ci, 0) + 1
        if cc is not None:
            cnt[cc] = cnt.get(cc, 0) + 1; lastc[cc] = j; since[cc] = 0
    mt = {k: np.array(v, float) for k, v in mt.items()}; mr = {k: np.array(v, bool) for k, v in mr.items()}
    return cnt, lastc, since, mt, mr

def pick(st, t, par, d=0.1):
    cnt, lastc, since, mt, mr = st; mo, mrec, H = par
    val = [ci for ci in cnt if ci in vf and vf[ci] <= t < vt[ci]]
    if not val: return None
    def sc(ci):
        c = cnt[ci]
        if ci in mt:
            w = np.ones(len(mt[ci])) if H is None else 0.5 ** ((t - mt[ci]) / DAY / H)
            pen = mo * w[~mr[ci]].sum() + mrec * w[mr[ci]].sum()
        else: pen = 0.0
        num = c - pen
        return ((num / (1 + d * since.get(ci, 0))) if num > 0 else num, lastc[ci])
    return max(val, key=sc)

users = R.user.values; ts = R.ts.values; qd = R.q.values; clk = R.click.values; half = R.half.values
pe36 = R.p_e36.values; U = pd.factorize(R.user)[0]; NU = U.max() + 1

def boot(x, den, msk=None, B=300):
    g = np.bincount(U, weights=x, minlength=NU); rng = np.random.default_rng(0)
    if msk is not None:
        keep = np.zeros(NU, bool); keep[U[msk]] = True; g = g[keep]
    n = len(g); return np.std([g[rng.integers(0, n, n)].sum() / den for _ in range(B)]) * 100

def frame(name, cut, rec_lo, rlo, rhi, early_h=36.0):
    m = (ts >= rlo) & (ts < rhi); idx = np.where(m)[0]
    t_early = ts[idx].min() + early_h * 3600 if early_h else -1
    keys = list(V) + ['best-noearly']
    P = {k: pe36.copy() for k in list(V) + ['base-noearly']}
    cache = {}; warm = np.zeros(len(R), bool); early = ts < t_early
    for i in idx:
        u = users[i]
        if u not in cache: cache[u] = state(evu.get(u, []), cut, rec_lo)
        st = cache[u]
        if not st[0]: continue
        for k, par in V.items():
            p = pick(st, ts[i], EARLY if early[i] else par)
            if p is None: break
            warm[i] = True; P[k][i] = p
        if warm[i]: P['base-noearly'][i] = pick(st, ts[i], V['base m0.1'])
    return m, warm, early, P, cache

def score(p):
    q = np.array([d.get(i, 0.0) for i, d in zip(p, qd)]); w = np.array([c is not None and i == c for i, c in zip(p, clk)], float)
    return q, w

def report(name, m, P, base_key, extra=None):
    qb, wb = score(P[base_key]); ck = m & np.array([c is not None for c in clk]); rows = []
    for k in P:
        if k == base_key: continue
        qa, wa = score(P[k]); do = np.where(m, qa - qb, 0); dr = np.where(ck, wa - wb, 0); r = dict(variant=k)
        r['off'] = qa[m].mean() * 100; r['d_off'] = do.sum() / m.sum() * 100; r['se'] = boot(do, m.sum())
        for h in (0, 1):
            mh = m & (half == h); r[f'h{h}'] = do[mh].sum() / mh.sum() * 100; r[f'se{h}'] = boot(np.where(mh, do, 0), mh.sum(), mh)
        r['d_real'] = dr.sum() / ck.sum() * 100; r['se_real'] = boot(dr, ck.sum())
        r['changed'] = int(((P[k] != P[base_key]) & m).sum()); rows.append(r)
    print(f'\n== {name}: rows {m.sum()}  (vs {base_key})'); print(pd.DataFrame(rows).set_index('variant').round(2).to_string(), flush=True)
    return pd.DataFrame(rows).set_index('variant')

out = {}
# A: real round-2 start
m, warm, early, P, _ = frame('A', S, R1, S, S + 5 * DAY)
chk = (P['base m0.1'] == pe36)[warm].mean(); print('A sanity: baseline == p_e36 on', warm.sum(), 'warm rows:', round(chk * 100, 3), '%; early warm rows', (warm & early).sum())
chk2 = (P['base-noearly'] == R.p_r3.values)[warm].mean(); print('A sanity: base-noearly == p_r3 on warm rows:', round(chk2 * 100, 3), '%')
out['A'] = report('A real round-2 start, all rows', m, P, 'base m0.1')
for nm, cutd, lo, hi in [('B1 cut day 2, rows days 2-4', 2, 2, 4), ('B2 cut day 3, rows days 3-5', 3, 3, 5), ('C stale: cut day 0, rows days 3-5', 0, 3, 5)]:
    rec = S if cutd > 0 else R1
    m, warm, early, P, _ = frame(nm, S + cutd * DAY, rec, S + lo * DAY, S + hi * DAY)
    print(nm, 'warm rows', (warm & m).sum(), 'early warm', (warm & early & m).sum())
    out[nm] = report(nm, m, P, 'base m0.1')
pd.to_pickle(out, 'C:/ta/scratch/zoro/z1_tables.pkl')
print('done', round(time.time() - T0), 's')
