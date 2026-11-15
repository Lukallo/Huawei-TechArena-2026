# a2: conditional-logit choice model on pooled game slates (fit within-input, apply blind) + policy evaluation.
# PRE-WRITTEN BAR: bomb = >= +1.0 share pt/row vs baseline (most recent valid past click; cold = most-clicked) on blind r2 labels,
# z>=3 (user bootstrap), both user halves positive, shuffled control ~0. lever = >= +0.3 at z>=2. On-slate-only (lower bound, off-slate=0)
# and model-valued (off-slate valued by p_add from the choice model) both reported; PASS requires the lower-bound number to clear.
import pandas as pd, numpy as np
from scipy.optimize import minimize
R = 'C:/Users/reddy/OneDrive/Desktop/Huawei/work/disc12/shared/venue_data/round-2/'
I = R + 'phase-2-round-2-input/'
fb = pd.read_parquet(I + 'feedback_long.parquet'); L = pd.read_parquet('labels2.parquet'); cat = pd.read_parquet(I + 'catalog.parquet')
G0 = 1736380800; T2 = 1736812800; CUT = G0 + 3 * 86400
FE = ['mr', 'lastg', 'lgc', 'llc', 'lgm', 'llm', 'rec', 'clicked_any', 'nshown', 'gpop', 'gctr', 'lpop']


def feats(hist):
    h = hist.copy(); h['g'] = (h.timestamp >= G0).astype(int); h['gc'] = h.g * h.clicked; h['lc'] = (1 - h.g) * h.clicked
    h['ct'] = np.where(h.clicked == 1, h.timestamp, np.nan)
    f = h.groupby(['user_id', 'itemID']).agg(gshow=('g', 'sum'), shows=('g', 'size'), gc=('gc', 'sum'), lc=('lc', 'sum'), lastc=('ct', 'max')).reset_index()
    f['rr'] = f.groupby('user_id').lastc.rank(ascending=False, method='first')
    hc = h[(h.clicked == 1) & (h.g == 1)].sort_values('timestamp'); gl = hc.groupby('user_id').itemID.last()
    f['lastg'] = (f.itemID == f.user_id.map(gl)).astype(float)
    it = h.groupby('itemID').agg(gs=('g', 'sum'), gcl=('gc', 'sum'), lcl=('lc', 'sum'), s=('g', 'size')).reset_index()
    ng = max(h[h.g == 1].event_id.nunique(), 1)
    it['gpop'] = np.log((it.gcl + 1) / ng); it['gctr'] = (it.gcl + 1) / (it.gs + 5); it['lpop'] = np.log((it.lcl + 1) / max(h.lc.sum(), 1))
    return f, it[['itemID', 'gpop', 'gctr', 'lpop']], ng


def design(d, f, it, ng):
    d = d.merge(f, how='left', on=['user_id', 'itemID']).merge(it, how='left', on='itemID')
    d['gpop'] = d.gpop.fillna(np.log(1 / ng)); d['gctr'] = d.gctr.fillna(.2); d['lpop'] = d.lpop.fillna(it.lpop.min())
    d['nshown'] = d.shows.isna().astype(float)
    for c in ['gshow', 'shows', 'gc', 'lc', 'lastg']: d[c] = d[c].fillna(0)
    d['mr'] = (d.rr == 1).astype(float); d['lgc'] = np.log1p(d.gc); d['llc'] = np.log1p(d.lc)
    d['lgm'] = np.log1p(d.gshow - d.gc); d['llm'] = np.log1p(d.shows - d.gshow - d.lc)
    d['clicked_any'] = ((d.gc + d.lc) > 0).astype(float)
    d['since'] = ((d.timestamp - d.lastc) / 86400).clip(lower=0); d['rec'] = (1 / (1 + d.since)).fillna(0)
    return d


def fit(d):
    d = d.sort_values('event_id'); X = d[FE].values; y = d.clicked.values.astype(float)
    mu = X.mean(0); sd = X.std(0) + 1e-9; Z = (X - mu) / sd
    g = pd.factorize(d.event_id)[0]; ne = g.max() + 1

    def nll(w):
        s = Z @ w; m = np.full(ne, -1e9); np.maximum.at(m, g, s); e = np.exp(s - m[g]); den = np.bincount(g, e, ne); p = e / den[g]
        return -(y * np.log(p + 1e-12)).sum() / ne + 1e-4 * (w @ w), (Z.T @ (p - y)) / ne + 2e-4 * w
    r = minimize(nll, np.zeros(len(FE)), jac=True, method='L-BFGS-B'); w = r.x / sd
    print('fit nll', round(r.fun, 4), 'uniform', round(np.mean(np.log(np.bincount(g))), 4)); print(dict(zip(FE, np.round(r.x, 3))))
    return w


def clicked_slates(t):
    t = t.copy(); t['ec'] = t.groupby('event_id').clicked.transform('sum'); return t[t.ec > 0].drop(columns='ec')


def boot(v, u, nb=300, seed=0):
    s = pd.DataFrame({'v': v, 'u': u}).groupby('u').v.agg(['sum', 'size']); rng = np.random.default_rng(seed); a = s.values
    k = rng.integers(0, len(a), (nb, len(a))); return (a[k, 0].sum(1) / a[k, 1].sum(1)).std()


def evaluate(hist, test, w, tag, catv, shuffle=False):
    print('\n#####', tag)
    f, it, ng = feats(hist); t = clicked_slates(test)
    if shuffle:  # control: give each user another user's history
        us = f.user_id.unique(); rng = np.random.default_rng(7); mp = dict(zip(us, rng.permutation(us))); f = f.assign(user_id=f.user_id.map(mp))
    d = design(t, f, it, ng); d['s'] = d[FE].values @ w; d['e'] = np.exp(d.s)
    ev = d.groupby('event_id').agg(user_id=('user_id', 'first'), timestamp=('timestamp', 'first'), n=('itemID', 'size'), S=('e', 'sum')).reset_index()
    top = it.sort_values('gpop', ascending=False).itemID.head(15).tolist() + it.sort_values('lpop', ascending=False).itemID.head(15).tolist()
    c1 = ev[['event_id', 'user_id', 'timestamp']].merge(f[['user_id', 'itemID']], on='user_id')
    c2 = ev[['event_id', 'user_id', 'timestamp']].merge(pd.DataFrame({'itemID': list(dict.fromkeys(top))}), how='cross')
    c = pd.concat([c1, c2]).drop_duplicates(['event_id', 'itemID'])
    c = c.merge(catv, on='itemID'); c = c[(c.valid_from <= c.timestamp) & (c.timestamp < c.valid_to)].drop(columns=['valid_from', 'valid_to'])
    c = design(c, f, it, ng); c['s'] = c[FE].values @ w
    key = d[['event_id', 'itemID', 'clicked']].rename(columns={'clicked': 'won'})
    c = c.merge(key, how='left', on=['event_id', 'itemID']); c['on'] = c.won.notna(); c['won'] = c.won.fillna(0)
    c = c.merge(ev[['event_id', 'S', 'n']], on='event_id'); c['padd'] = np.exp(c.s) / (c.S + np.exp(c.s))

    def pol(score):
        cc = c.assign(sc=score).sort_values('sc').drop_duplicates('event_id', keep='last')
        return cc.set_index('event_id')[['itemID', 'on', 'won', 'padd', 'user_id', 'clicked_any']]
    mrs = 1e6 + c.lastc.fillna(0) / 1e3
    P = {}
    P['BASE mostrecent'] = pol(np.where(c.clicked_any > 0, mrs, c.lpop))
    P['lastgame>mr'] = pol(np.where(c.lastg > 0, 2e9, np.where(c.clicked_any > 0, mrs, c.lpop)))
    P['maxgc,tie rec'] = pol(np.where(c.clicked_any > 0, 1e6 + c.gc * 1e4 + c.lc * 1e2 + c.rec, c.lpop))
    P['model argmax'] = pol(c.s)
    P['model, warm only'] = pol(np.where(c.clicked_any > 0, 1e3 + c.s, c.lpop))
    P['BASE warm; cold=gpop'] = pol(np.where(c.clicked_any > 0, mrs, c.gpop))
    P['BASE warm; cold=model'] = pol(np.where(c.clicked_any > 0, mrs, c.s))
    base = P['BASE mostrecent']; idx = base.index
    h = (pd.util.hash_pandas_object(base.user_id, index=False).values % 2).astype(bool)
    dd = d.merge(ev[['event_id', 'S']], on='event_id'); dd['pr'] = dd.e / dd.S
    print('calibration (on-slate items, pred bin -> actual):')
    print(dd.groupby(pd.qcut(dd.pr, 8, duplicates='drop')).agg(pred=('pr', 'mean'), act=('clicked', 'mean'), n=('pr', 'size')).round(3).T.to_string())
    print('warm-user share of clicked slates', round(float(base.clicked_any.mean()), 4))
    print(f"{'policy':24s} on-rate  win|on   LB(off=0)  +-SE    modelval  dLB vs base +-SE (z) [h1,h2]   dMV +-SE  differ")
    for k, p in P.items():
        p = p.loc[idx]; lb = p.won.values; mv = np.where(p.on, p.won, p.padd); dl = lb - base.won.values; dm = mv - np.where(base.on, base.won, base.padd)
        se = boot(dl, p.user_id.values); sem = boot(dm, p.user_id.values)
        print(f"{k:24s} {p.on.mean():.3f}   {p.won[p.on].mean():.3f}   {lb.mean():.4f}  {boot(lb, p.user_id.values):.4f}  {mv.mean():.4f}   {dl.mean():+.4f} {se:.4f} ({dl.mean() / (se + 1e-12):+.1f}) [{dl[h].mean():+.4f},{dl[~h].mean():+.4f}]  {dm.mean():+.4f} {sem:.4f}  {(p.itemID.values != base.itemID.values).mean():.3f}")
    return c, d, ev, P


if __name__ == '__main__':
    catv = cat[['itemID', 'valid_from', 'valid_to']]
    f, it, ng = feats(fb[fb.timestamp < CUT]); dtr = design(clicked_slates(fb[fb.timestamp >= CUT]), f, it, ng); w = fit(dtr)
    np.save('w_within.npy', w)
    c, d, ev, P = evaluate(fb, L[L.timestamp >= T2], w, 'BLIND: fit within-input, hist=all r2 input, test=r2 game labels', catv)
    c.to_parquet('c_blind.parquet'); d.to_parquet('d2_blind.parquet')
    evaluate(fb, L[L.timestamp >= T2], w, 'SHUFFLED CONTROL (users get another user history)', catv, shuffle=True)
