# Round-2 rival-adaptation simulator. Choice model (bestresp clogit utilities v in te_T*.pkl) used as simulator.
# usage: python sim.py 4.0 [3.0]
import sys, numpy as np, pandas as pd
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
B = S + 'r2disc/bestresp/'
pd.set_option('display.width', 250)
J = pd.read_pickle(S + 'labels_r1/joined.pkl').drop_duplicates('rowid').set_index('rowid')
NDRAW = 6
KSIM = 0.4   # calibrated scale of the unseen-item utility in the SIMULATOR (cal.py: best on both halves, T=4 and T=3)


def prep(T):
    te = pd.read_pickle(B + f'te_T{T}.pkl'); e_new = pd.read_pickle(B + f'meta_T{T}.pkl')['e_new']
    te = te[te.groupby('rowid').nclk.transform('max') > 0].reset_index(drop=True)   # warm rows
    r = te.rowid.values
    s = (te.nclk + te.last_clk / 1e10).where(te.nclk > 0, -1)
    rk = s.groupby(r).rank(ascending=False, method='first')
    te['is_mc'] = (rk == 1) & (te.nclk > 0); te['is_2nd'] = (rk == 2) & (te.nclk > 0)
    lc = te.last_clk.where(te.nclk > 0, -1)
    lr = lc.groupby(r).rank(ascending=False, method='first')
    te['is_rec'] = (lr == 1) & (te.nclk > 0); te['is_rec2'] = (lr == 2) & (te.nclk > 0)
    te['ours'] = te.rowid.map(J.ours_sf); te['io'] = te.item == te.ours
    te['inR0'] = (te.on_slate == 1) & ~(te.io & (te.f_pool <= 0.5))     # rival slate = real slate minus our own (unique) offer
    te['ex'] = np.exp(te.v.values)
    slsz = J.slate.map(len)
    ncand_on = te.groupby('rowid').on_slate.sum()
    ours_unk = (~te.groupby('rowid').io.any()).astype(int) * J.ours_sf.reindex(ncand_on.index).notna().astype(int)
    n_un = (slsz.reindex(ncand_on.index) - ncand_on - ours_unk).clip(lower=0)   # rival items the user never saw
    te['n_un'] = te.rowid.map(n_un).values
    te['n_all_un'] = te.rowid.map(slsz.reindex(ncand_on.index) - ncand_on).values
    te['fullZ'] = (te.ex * te.on_slate).groupby(r).transform('sum') + te.rowid.map(slsz.reindex(ncand_on.index) - ncand_on).values * e_new
    return te, e_new


SCEN = {  # name: (delta = share of rivals' non-history items that vanish, add prob: most-recent, most-clicked, 2nd-most-clicked, 2nd-most-recent)
    'S0 unchanged':            (0.0, 0, 0, 0, 0),
    'S1 +recent, rest stays':  (0.0, 1, 0, 0, 0),
    'S2 +recent(+.5 2nd recent), 50% vanish':  (0.5, 1, 0, 0.0, 0.5),
    'S3 +mostclk, 25% vanish': (0.25, 0, 1, 0, 0),
    'S4 mix rec+mc+.5*2nd-mc, 50% vanish':    (0.5, 1, 1, 0.5, 0),
    'S5 all-in rec+mc+2nd, 75% vanish': (0.75, 1, 1, 1, 0.5),
}
W = dict(S0=.20, S1=.20, S2=.15, S3=.15, S4=.20, S5=.10)


def scen_value(te, e_new, sc, rng):
    """model-simulated P(item wins | rival slate under scenario + item) for every candidate row (MC over slate draws)."""
    dl, ar, am, a2, ar2 = sc; r = te.rowid.values; n = len(te); val = np.zeros(n)
    base = te.inR0.values.astype(float); hist = (te.nclk.values > 0)
    m = np.where(hist, base, base * (1 - dl))
    m = np.maximum(m, ar * te.is_rec.values); m = np.maximum(m, am * te.is_mc.values)
    m = np.maximum(m, a2 * te.is_2nd.values); m = np.maximum(m, ar2 * te.is_rec2.values)
    ex = te.ex.values; nun = te.n_un.values
    starts = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]; gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
    nun_g = nun[starts].astype(int)
    for _ in range(NDRAW):
        inn = rng.random(n) < m
        Z = np.add.reduceat(inn * ex, starts) + rng.binomial(nun_g, 1 - dl) * e_new
        val += ex / (ex + Z[gid] - inn * ex)
    return val / NDRAW


def dec_p(te, e_new, comps, kap=1.0, dom=False):
    """decision probability = weighted mixture of f-models. comps: list of (w, delta, q_rec, q_mc, q_2nd)."""
    r = te.rowid.values; f0 = te.f_pool.values; ex = te.ex.values; hist = te.nclk.values > 0
    fs0 = pd.Series(f0).groupby(r).transform('sum').values
    P = np.zeros(len(te))
    for w, dl, qr, qm, q2 in comps:
        if w == 0: continue
        f = np.where(hist, f0, f0 * (1 - dl))
        f = np.maximum(f, qr * te.is_rec.values); f = np.maximum(f, qm * te.is_mc.values); f = np.maximum(f, q2 * te.is_2nd.values)
        tot = pd.Series(f * ex).groupby(r).transform('sum').values
        resid = np.maximum(0, te.sbar.values - 1 - (fs0 - f0)) * (1 - dl) * e_new * kap
        P += w * ex / (ex + tot - f * ex + resid)
    if dom:   # only items with utility >= the shipped item's may replace it (safe whenever rivals offer the shipped item)
        exA = pd.Series(np.where(te.is_mc.values, ex, 0)).groupby(r).transform('max').values
        P = np.where((ex >= exA) | te.is_mc.values, P, -1)
    return P


def choose(te, p, delta=0.10):
    best = p.groupby(te.rowid.values).idxmax()
    ship = pd.Series(te.index[te.is_mc.values], index=te.rowid.values[te.is_mc.values])
    b = best.reindex(ship.index)
    sw = p.loc[b.values].values - p.loc[ship.values].values >= delta
    return pd.Series(np.where(sw, b.values, ship.values), index=ship.index)   # rowid -> te index of pick


POL = {
    'mode2 shipped (most-clicked)': None,
    'mode4 current (q=0)': [(1, 0, 0, 0, 0)],
    'fix q=.25': [(1, 0, .25, .25, .12)],
    'fix q=.5': [(1, 0, .5, .5, .25)],
    'fix q=.75': [(1, 0, .75, .75, .37)],
    'fix q=1': [(1, 0, 1, 1, .5)],
    'fix qrec=.5 only': [(1, 0, .5, 0, 0)],
    'fix qmc=.5 only': [(1, 0, 0, .5, 0)],
    'fix qrec=1 only': [(1, 0, 1, 0, 0)],
    'mode4 kap=.4': dict(c=[(1, 0, 0, 0, 0)], kap=.4),
    'mode4 kap=.4 qrec=.5': dict(c=[(1, 0, .5, 0, 0)], kap=.4),
    'mode4 dominance-only': dict(c=[(1, 0, 0, 0, 0)], dom=True),
    'mode4 delta=.05': [(1, 0, 0, 0, 0)],
    'mode4 delta=.20': [(1, 0, 0, 0, 0)],
    'fix qrec=.5 delta=.05': [(1, 0, .5, 0, 0)],
    'mix A .4 S0/.2 rec/.2 mc/.2 both': [(.4, 0, 0, 0, 0), (.2, 0, 1, 0, 0), (.2, .25, 0, 1, 0), (.2, .5, 1, 1, .5)],
    'mix B .25/.25/.2/.3': [(.25, 0, 0, 0, 0), (.25, .25, 1, 0, 0), (.2, .25, 0, 1, 0), (.3, .5, 1, 1, .5)],
    'mix C .1/.3/.2/.4': [(.1, 0, 0, 0, 0), (.3, .25, 1, 0, 0), (.2, .25, 0, 1, 0), (.4, .5, 1, 1, .5)],
}

DELTAS = {'mode4 delta=.05': .05, 'mode4 delta=.20': .20, 'fix qrec=.5 delta=.05': .05}

if __name__ == '__main__':
    for T in sys.argv[1:]:
        te, e_new = prep(T); rng = np.random.default_rng(5)
        print(f'===== T={T} warm clicked rows {te.rowid.nunique()} cand rows {len(te)}')
        # --- simulator calibration on REAL slates (exact softmax over the realised slate)
        psim = te.ex / (te.fullZ - (1 - KSIM) * e_new * te.n_all_un)
        on = te[te.on_slate == 1].assign(ps=psim[te.on_slate == 1])
        print('calibration on real slates: mean sum of p per slate (should be 1):', round(on.groupby('rowid').ps.sum().mean(), 3))
        for nm, m in [('all on-slate cands', on.nclk >= 0), ('past clicks', on.nclk > 0), ('most-clicked', on.is_mc), ('most-recent', on.is_rec),
                      ('never clicked', on.nclk == 0), ('our own added (f<=.5)', on.io & (on.f_pool <= .5)),
                      ('our own added, past click', on.io & (on.f_pool <= .5) & (on.nclk > 0))]:
            x = on[m]; print(f'  {nm:28s} n={len(x):6d} sim p {x.ps.mean():.3f} actual {x.y.mean():.3f}')
        kk = on[on.nclk > 0].groupby('rowid').size()
        x = on[on.is_mc]; x = x.assign(k=kk.reindex(x.rowid).clip(upper=5).values)
        print('  most-clicked by #past clicks on slate (k:sim/actual/n):', ' '.join(f'{k}:{g.ps.mean():.2f}/{g.y.mean():.2f}/{len(g)}' for k, g in x.groupby('k')))
        # --- policies
        picks = {}
        for k, comps in POL.items():
            kw = {}
            if comps and isinstance(comps, dict): kw = {a: b for a, b in comps.items() if a != 'c'}; comps = comps['c']
            p = pd.Series(dec_p(te, e_new, comps or [(1, 0, 0, 0, 0)], **kw), index=te.index)
            picks[k] = choose(te, p, delta=1e9 if comps is None else DELTAS.get(k, 0.10))
        pd.to_pickle({k: pd.Series(te.item.values[v.values], index=v.index) for k, v in picks.items()}, f'picks_T{T}.pkl')
        vals = {s: scen_value(te, KSIM * e_new, sc, rng) for s, sc in SCEN.items()}
        half = te.half.values; users = te.user.values
        rows = []
        base = picks['mode4 current (q=0)']; shp = picks['mode2 shipped (most-clicked)']
        for k, pk in picks.items():
            d = dict(policy=k, dif_m2=(pk.values != shp.values).mean() * 100, dif_m4=(pk.values != base.values).mean() * 100)
            for s in SCEN: d[s.split()[0]] = vals[s][pk.values].mean() * 100
            rows.append(d)
        df = pd.DataFrame(rows).set_index('policy')
        df['EXP'] = sum(df[s] * w for s, w in W.items()); df['MIN'] = df[list(W)].min(1)
        df['maxregret'] = (df[list(W)].max(0) - df[list(W)]).max(1)
        print(df.round(2).to_string())
        evv = sum(vals[s] * w for s, w in zip(SCEN, W.values()))
        for k, pk in picks.items():
            out = []
            for ref in (base, shp):
                dd = pd.DataFrame(dict(u=users[pk.values], d=evv[pk.values] - evv[ref.values], h=half[pk.values]))
                g = dd.groupby('u').d.agg(['sum', 'size']).values
                bs = [(lambda x: x[0] / x[1])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(200)]
                out.append(f'{dd.d.mean()*100:+.2f} (SE {np.std(bs)*100:.2f}; halves {dd.d[dd.h==0].mean()*100:+.2f}/{dd.d[dd.h==1].mean()*100:+.2f})')
            print(f'  {k:36s} dEXP vs mode4 {out[0]}   vs mode2 {out[1]}')
