# a3: decompose "most game clicks" vs "most recent click" (both-on-slate h2h, only-one-on), rule variants, within-input cut.
import pandas as pd, numpy as np, sys
import a2
from a2 import *
catv = cat[['itemID', 'valid_from', 'valid_to']]
w = np.load('w_within.npy')


def study(hist, test, tag, shuffle=False):
    c, d, ev, P = evaluate(hist, test, w, tag, catv, shuffle=shuffle)
    mrs = 1e6 + c.lastc.fillna(0) / 1e3

    def pol(score):
        cc = c.assign(sc=score).sort_values('sc').drop_duplicates('event_id', keep='last')
        return cc.set_index('event_id')[['itemID', 'on', 'won', 'padd', 'user_id', 'clicked_any', 'gc', 'lc', 'since', 'n']]
    base = pol(np.where(c.clicked_any > 0, mrs, c.lpop)); idx = base.index
    h = (pd.util.hash_pandas_object(base.user_id, index=False).values % 2).astype(bool)
    V = {}
    V['maxgc,tie rec'] = np.where(c.clicked_any > 0, 1e6 + c.gc * 1e4 + c.rec, c.lpop)
    V['max allclicks,tie rec'] = np.where(c.clicked_any > 0, 1e6 + (c.gc + c.lc) * 1e4 + c.rec, c.lpop)
    V['maxgc only if gc>=2'] = np.where(c.clicked_any > 0, np.where(c.gc >= 2, 3e9 + c.gc * 1e4 + c.rec, mrs), c.lpop)
    V['maxgc only if gc>=3'] = np.where(c.clicked_any > 0, np.where(c.gc >= 3, 3e9 + c.gc * 1e4 + c.rec, mrs), c.lpop)
    for m in (0.25, 0.5, 1.0):
        V[f'gc-{m}*gmiss,tie rec'] = np.where(c.clicked_any > 0, 1e6 + (c.gc - m * (c.gshow - c.gc)) * 1e4 + c.rec, c.lpop)
    V['gc+0.5lc-0.5gmiss'] = np.where(c.clicked_any > 0, 1e6 + (c.gc + .5 * c.lc - .5 * (c.gshow - c.gc)) * 1e4 + c.rec, c.lpop)
    V['game win-rate (gc+1)/(gshow+2)'] = np.where(c.clicked_any > 0, 1e6 + (c.gc + 1) / (c.gshow + 2) * 1e4 + c.gc + c.rec, c.lpop)
    print(f"\n{'variant':32s} on-rate win|on  LB      dLB +-SE (z) [h1,h2]            differ | on differing rows: both-on n, base win, new win | only-base n,win | only-new n,win | neither n")
    for k, sc in V.items():
        p = pol(sc).loc[idx]; dl = p.won.values - base.won.values; se = boot(dl, p.user_id.values)
        df = p.itemID.values != base.itemID.values
        bo = df & base.on.values & p.on.values; ob = df & base.on.values & ~p.on.values; on_ = df & ~base.on.values & p.on.values; ne = df & ~base.on.values & ~p.on.values
        print(f"{k:32s} {p.on.mean():.3f}  {p.won[p.on].mean():.3f}  {p.won.mean():.4f}  {dl.mean():+.4f} {se:.4f} ({dl.mean() / (se + 1e-12):+.1f}) [{dl[h].mean():+.4f},{dl[~h].mean():+.4f}]  {df.mean():.3f} | "
              f"{bo.sum()} {base.won.values[bo].mean():.3f} {p.won.values[bo].mean():.3f} | {ob.sum()} {base.won.values[ob].mean():.3f} | {on_.sum()} {p.won.values[on_].mean():.3f} | {ne.sum()}")
        if k == 'maxgc,tie rec':
            # both-on h2h with user bootstrap
            dd = (p.won.values - base.won.values)[bo]; print('   both-on h2h diff %+.4f +- %.4f' % (dd.mean(), boot(dd, p.user_id.values[bo])),
                                                                 ' halves', dd[h[bo]].mean().round(4), dd[~h[bo]].mean().round(4))
            # slate size of only-one-on cases, and split by gc of new pick / hours since base click
            q = pd.DataFrame({'bo': bo, 'gcnew': p.gc.values, 'gcbase': base.gc.values, 'dl': dl, 'df': df, 'n': p.n.values, 'since': base.since.values,
                              'bw': base.won.values, 'pw': p.won.values, 'bon': base.on.values, 'pon': p.on.values})
            q = q[q.df]
            print('   differing rows by (gc of new pick - gc of base pick):')
            print(q.groupby((q.gcnew - q.gcbase).clip(upper=6)).agg(n=('dl', 'size'), base_on=('bon', 'mean'), new_on=('pon', 'mean'), base_win=('bw', 'mean'), new_win=('pw', 'mean')).round(3).to_string())
            print('   both-on rows by gc diff:')
            print(q[q.bo].groupby((q.gcnew - q.gcbase).clip(upper=6)).agg(n=('dl', 'size'), base_win=('bw', 'mean'), new_win=('pw', 'mean')).round(3).to_string())
            print('   both-on rows by days since base (most recent) click:')
            print(q[q.bo].groupby(pd.cut(q.since, [0, 1, 2, 3, 4, 5, 7, 12])).agg(n=('dl', 'size'), base_win=('bw', 'mean'), new_win=('pw', 'mean')).round(3).to_string())


which = sys.argv[1]
if which == 'blind':
    study(fb, L[L.timestamp >= T2], 'BLIND r2 input -> r2 game labels')
elif which == 'within':
    catv = catv.assign(valid_from=0, valid_to=2e10)
    study(fb[fb.timestamp < CUT], fb[fb.timestamp >= CUT], 'WITHIN input <12Jan -> 12-13Jan (note: w fit on this same test, ignore model rows)')
elif which == 'within2':
    catv = catv.assign(valid_from=0, valid_to=2e10)
    C2 = G0 + 2 * 86400
    study(fb[fb.timestamp < C2], fb[(fb.timestamp >= C2)], 'WITHIN input <11Jan -> 11-13Jan')
