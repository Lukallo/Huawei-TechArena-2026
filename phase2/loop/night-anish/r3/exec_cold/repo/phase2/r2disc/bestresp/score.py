# Decision rules on top of the choice model; compare with shipped rule (most-clicked valid past click, tie recent).
import sys, numpy as np, pandas as pd
pd.set_option('display.width', 250)
rng = np.random.default_rng(7)


def decide(te, e_new, alpha=1.0, cand='past', delta=0.0, fpow=1.0, gamma=1.0, q0=0.3, ret_all=False):
    """returns per-rowid picked item. cand: 'past' = only valid past clicks; 'known' = all known items; 'all' = + hits/cons."""
    d = te
    f = d.f_pool.values ** fpow if fpow != 1.0 else d.f_pool.values
    ev_ = np.exp(alpha * d.v.values)
    tot = pd.Series(f * ev_).groupby(d.rowid.values).transform('sum').values
    fs = pd.Series(f).groupby(d.rowid.values).transform('sum').values
    others = tot - f * ev_
    resid = np.maximum(0, d.sbar.values - 1 - (fs - f)) * (e_new ** alpha)
    p = ev_ / (ev_ + others + resid)
    np0 = d.groupby('rowid').f_pool.transform('max').values == 0
    q = np.where(np0, q0, np.where(d.f_pool.values > 0.5, 1.0, np.where(d.f_pool.values > 0, 0.08, 0.04)))
    d = d.assign(p=p, q=q, sc=(q + gamma * (1 - q)) * p)
    if ret_all: return d
    shp = shipped(d)
    d = d.assign(is_ship=d.index.isin(d.reset_index().set_index(['rowid', 'item']).index.get_indexer([]) if False else []))
    key = set(zip(shp.index, shp.item))
    d['is_ship'] = [(r, i) in key for r, i in zip(d.rowid.values, d.item.values)]
    if cand.startswith('rival'):
        thr = 0.5
        elig = d.is_ship | ((d.f_pool > thr) & ((d.nclk > 0) if cand == 'rival_past' else True))
    else:
      elig = (d.nclk > 0) if cand == 'past' else ((d.nclk > 0) | (d.f_pool > 0) if cand == 'known' else pd.Series(True, index=d.index))
    s = d.sc.where(elig, -1)
    pick = d.loc[s.groupby(d.rowid).idxmax()].set_index('rowid')
    pick = pick[s.groupby(d.rowid).max() > -1]
    if delta > 0:
        sh = shipped(d)  # uses d with sc
        j = pick.join(sh[['item', 'sc', 'p', 'on_slate', 'y']], rsuffix='_s', how='inner')
        keep = j.sc - j.sc_s < delta
        pick.loc[keep[keep].index, ['item', 'on_slate', 'y', 'p']] = j.loc[keep, ['item_s', 'on_slate_s', 'y_s', 'p_s']].values
    return pick


def shipped(d):
    s = (d.nclk + d.last_clk / 1e10).where(d.nclk > 0, -1)
    pk = d.loc[s.groupby(d.rowid).idxmax()].set_index('rowid')
    return pk[s.groupby(d.rowid).max() > -1]


def compare(a, b, B=300):
    j = a[['user', 'item', 'on_slate', 'y', 'half', 'p']].join(b[['item', 'on_slate', 'y', 'p']], rsuffix='_b', how='inner')
    est = np.where(j.on_slate, j.y, j.p); est_b = np.where(j.on_slate_b, j.y_b, j.p_b)
    both = j.on_slate.astype(bool) & j.on_slate_b.astype(bool) & (j.item != j.item_b)
    j = j.assign(de=est - est_b, dl=j.y - j.y_b, both=both, dh=np.where(both, j.y - j.y_b, 0))
    g = j.groupby('user').agg(dl=('dl', 'sum'), n=('dl', 'size'), dh=('dh', 'sum'), nb=('both', 'sum'), de=('de', 'sum')).values
    bs = []
    for _ in range(B):
        x = g[rng.integers(0, len(g), len(g))].sum(0); bs.append((x[0] / x[1], x[2] / max(x[3], 1), x[4] / x[1]))
    se = np.std(bs, 0) * 100
    return dict(n=len(j), onslate=j.on_slate.mean() * 100, os_score=j.y.sum() / j.on_slate.sum() * 100, LB=j.y.mean() * 100,
                LB_ship=j.y_b.mean() * 100, EST=est.mean()*100, dEST=j.de.mean()*100, seEST=se[2], calib_os_p=j.p[j.on_slate==1].mean()*100, dLB=j.dl.mean() * 100, seLB=se[0], differ=(j.item != j.item_b).mean() * 100,
                h2h_n=int(both.sum()), h2h_new=j.y[both].mean() * 100, h2h_ship=j.y_b[both].mean() * 100,
                h2h_d=(j.y[both].mean() - j.y_b[both].mean()) * 100, se_h2h=se[1],
                LB_h0=j.y[j.half == 0].mean() * 100, LB_h1=j.y[j.half == 1].mean() * 100,
                dLB_h0=j.dl[j.half == 0].mean() * 100, dLB_h1=j.dl[j.half == 1].mean() * 100)


if __name__ == '__main__':
    out = []
    for Td in sys.argv[1:]:
        te = pd.read_pickle(f'te_T{Td}.pkl'); meta = pd.read_pickle(f'meta_T{Td}.pkl')
        sh = shipped(decide(te, meta['e_new'], ret_all=True))
        grid = [dict(alpha=a, cand=c, delta=dl, gamma=1.0) for a in [0.5, 0.7, 1.0, 1.5] for c in ['rival', 'rival_past'] for dl in [0, 0.05, 0.1, 0.15, 0.2]]
        for g in grid:
            pk = decide(te, meta['e_new'], **g)
            r = compare(pk, sh); r.update(g); r['T'] = Td; out.append(r)
    df = pd.DataFrame(out).round(2)
    cols = ['T', 'alpha', 'cand', 'delta', 'gamma', 'n', 'differ', 'onslate', 'os_score', 'LB', 'LB_ship', 'dLB', 'seLB', 'EST', 'dEST', 'seEST', 'calib_os_p', 'h2h_n', 'h2h_new', 'h2h_ship', 'h2h_d', 'se_h2h', 'dLB_h0', 'dLB_h1']
    print(df[cols].sort_values(['T', 'dLB_h0'], ascending=[True, False]).to_string())
    df.to_pickle('grid.pkl')
