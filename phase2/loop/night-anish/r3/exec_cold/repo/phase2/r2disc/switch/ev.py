# policy evaluator. EST: on-slate pick exact; off-slate pick valued c_off[type] * p.
import sys, numpy as np, pandas as pd
pd.set_option('display.width', 280)
COFF = dict(past=0.92, never=0.80, shown=0.60)
def load(T):
    d = pd.read_pickle(f'd_T{T}.pkl'); d = d[d.warm].reset_index(drop=True)
    s = (d.nclk + d.last_clk / 1e10).where(d.nclk > 0, -1)
    ia = s.groupby(d.rowid).idxmax(); d['isA'] = False; d.loc[ia.values, 'isA'] = True
    d['pA'] = d.rowid.map(d.loc[ia.values].set_index('rowid').p)
    d['tt'] = np.where(d.isA, 'A', np.where(d.cat == 'past', np.where(d.f_pool > .5, 'past_hi', 'past_lo'), np.where(d.cat == 'never', 'never', np.where(d.f_pool > .5, 'shown_hi', 'shown_lo'))))
    return d
def policy(d, elig=('past_hi', 'past_lo', 'never', 'shown_hi', 'shown_lo'), delta=0.1, delta5=None, cdec=None, dmap=None):
    """elig: target types allowed; delta: threshold on (score_B - score_A); delta5: threshold when A has >=5 clicks; cdec: dict type->factor used in decision"""
    sc = d.p.values.copy()
    if cdec: sc = sc * d.tt.map(cdec).values
    ok = d.isA.values | d.tt.isin(elig).values
    s = pd.Series(np.where(ok, sc, -1.0), index=d.index)
    ib = s.groupby(d.rowid).idxmax().values
    B = d.loc[ib]; A = d[d.isA].set_index('rowid').loc[B.rowid.values]
    scA = pd.Series(sc, index=d.index)[d.isA.values]; scA.index = d.rowid[d.isA.values].values
    gain = s.loc[ib].values - scA.loc[B.rowid.values].values
    thr = np.full(len(B), delta, float)
    if dmap: thr = B.tt.map(dmap).fillna(delta).values.astype(float)
    if delta5 is not None: thr = np.where(B.nmax.values >= 5, np.maximum(thr, delta5), thr)
    sw = (gain >= thr) & ~B.isA.values
    cols = ['item', 'y', 'on_slate', 'p', 'cat', 'tt']
    R = A[['user', 'half'] + cols].copy()
    for c in cols: R[c + '_n'] = np.where(sw, B[c].values, A[c].values)
    R['sw'] = sw
    return R
def score(R, coff=COFF, B=300, seed=5):
    rng = np.random.default_rng(seed)
    cn = R.cat_n.map(coff).values.astype(float); ca = R.cat.map(coff).values.astype(float)
    on_n = R.on_slate_n.values.astype(int) == 1; on_a = R.on_slate.values == 1
    yn = R.y_n.values.astype(float); ya = R.y.values.astype(float)
    est_n = np.where(on_n, yn, cn * R.p_n.values.astype(float)); est_a = np.where(on_a, ya, ca * R.p.values)
    both = on_n & on_a & R.sw.values
    J = pd.DataFrame(dict(u=R.user.values, de=est_n - est_a, dl=yn - ya, dh=np.where(both, yn - ya, 0), nb=both, n=1.0, h=R.half.values))
    g = J.groupby('u')[['de', 'dl', 'dh', 'nb', 'n']].sum().values
    bs = np.array([(lambda s: (s[0] / s[4], s[1] / s[4], s[2] / max(s[3], 1)))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]).std(0) * 100
    return dict(sw=R.sw.mean() * 100, onsl=on_n.mean() * 100, LB=yn.mean() * 100, dLB=J.dl.mean() * 100, seLB=bs[1], EST=est_n.mean() * 100, dEST=J.de.mean() * 100, seEST=bs[0],
                dEST_h0=J.de[J.h == 0].mean() * 100, dEST_h1=J.de[J.h == 1].mean() * 100, h2h_n=int(both.sum()), h2h=J.dl[both].mean() * 100 if both.any() else np.nan, se_h2h=bs[2])
if __name__ == '__main__':
    Ts = sys.argv[1:]
    data = {T: load(T) for T in Ts}
    ALL = ('past_hi', 'past_lo', 'never', 'shown_hi', 'shown_lo')
    pols = {}
    for dl in [0, .03, .05, .075, .1, .125, .15, .2, .25, .3, .4]:
        pols[f'cur  d={dl}'] = dict(elig=ALL, delta=dl)
        pols[f'lo+nv d={dl}'] = dict(elig=('past_lo', 'never'), delta=dl)
    for dl in [.05, .1]:
        for d5 in [.15, .2, .3, 9]:
            pols[f'lo+nv d={dl} d5={d5}'] = dict(elig=('past_lo', 'never'), delta=dl, delta5=d5)
    for dn in [0, .05]:
        pols[f'lo+nv d=.1 never={dn}'] = dict(elig=('past_lo', 'never'), delta=.1, dmap=dict(never=dn))
    pols['lo only d=.1'] = dict(elig=('past_lo',), delta=.1)
    pols['never only d=.1'] = dict(elig=('never',), delta=.1)
    pols['hi only d=.1'] = dict(elig=('past_hi',), delta=.1)
    pols['shown only d=.1'] = dict(elig=('shown_hi', 'shown_lo'), delta=.1)
    CD = dict(A=1.07, past_lo=0.95, past_hi=0.78, never=0.9, shown_hi=0.6, shown_lo=0.6)
    for dl in [0, .03, .05, .1]:
        pols[f'calib-dec d={dl}'] = dict(elig=ALL, delta=dl, cdec=CD)
    out = []
    for k, kw in pols.items():
        row = dict(pol=k)
        for T in Ts:
            r = score(policy(data[T], **kw))
            for a in ['sw', 'onsl', 'dLB', 'dEST', 'seEST', 'dEST_h0', 'dEST_h1', 'h2h_n', 'h2h', 'se_h2h']: row[f'{a}_{T[0]}'] = r[a]
            r8 = score(policy(data[T], **kw), coff=dict(past=0.80, never=0.7, shown=0.6), B=2); row[f'dEST.8_{T[0]}'] = r8['dEST']
        out.append(row)
    df = pd.DataFrame(out).round(2); print(df.to_string()); df.to_pickle('curve.pkl')
