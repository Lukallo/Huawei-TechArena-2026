# Ratio-objective decision rules vs mode 4 and shipped, on ALL test rows (clicked + not clicked).
# Emulated score S = sum N / sum D:
#   pick on the actual slate  : exact  (D = clicked, N = clicked & won)
#   pick off the actual slate : D = clicked + kappa*g (g = modelled P(a no-click row becomes a click) = (Pc'-Pc)/(1-Pc)),
#                               N = D * c * p   (p = mode-4 predicted-slate win prob, c = measured added-item calibration)
import sys, numpy as np, pandas as pd
pd.set_option('display.width', 280)
sig = lambda x: 1 / (1 + np.exp(-x))


def prep(Td):
    D = pd.read_pickle(f'd_T{Td}.pkl'); te = D['te'].reset_index(drop=True); rr = D['rr']; cw = D['cw']; CF = D['CF']; e_new = D['e_new']
    co = dict(zip(['b0'] + CF, cw))
    a = co['b0'] + co['Iu'] * np.log(rr.Su) + sum(co[f] * rr[f] for f in D['SF'])
    r = te.rowid.values; ex = np.exp(te.v.values); f = te.f_pool.values
    tot = pd.Series(f * ex).groupby(r).transform('sum').values; fs = pd.Series(f).groupby(r).transform('sum').values
    cnt = np.maximum(0, te.sbar.values - 1 - (fs - f)); R = tot - f * ex + cnt * e_new
    te['p'] = ex / (ex + R)
    ar = a.reindex(r).values; n_o = 1 + fs - f + cnt
    te['pc'] = sig(ar + co['I'] * np.log(R + ex) + co['ln'] * np.log(n_o))            # predicted click prob if we offer o
    Sa = rr.S_act.reindex(r).values; na = rr.n.reindex(r).values
    pc0 = sig(ar + co['I'] * np.log(Sa) + co['ln'] * np.log(na))
    pc1 = sig(ar + co['I'] * np.log(Sa + ex) + co['ln'] * np.log(na + 1))
    te['g'] = np.where(te.on_slate == 1, 0.0, np.clip((pc1 - pc0) / (1 - pc0), 0, 1))
    te['pc0'] = pc0
    for c in ['clicked', 'user', 'half', 'ours']: te[c] = rr[c].reindex(r).values
    s = (te.nclk + te.last_clk / 1e10).where(te.nclk > 0, -1)
    te['is_ship'] = False; te.loc[s.groupby(r).idxmax(), 'is_ship'] = True
    return te, rr, co


def choose(te, score, delta, gate):
    """argmax of score; keep shipped unless gate-gain >= delta. gate: array giving the comparable gain scale."""
    r = te.rowid.values
    ib = pd.Series(score).groupby(r).idxmax().values
    ish = np.flatnonzero(te.is_ship.values)            # one per row, row order = groupby order (sorted rowid)
    ish = pd.Series(ish, index=r[ish]).sort_index().values
    gain = gate[ib] - gate[ish]
    return te.iloc[np.where(gain >= delta, ib, ish)].set_index('rowid')


def evaluate(pk, kappa=1.0, c=None):
    if c is None:
        add = pk[(pk.clicked == 1) & (pk.f_pool <= 0.5) & (pk.item == pk.ours) & (pk.nclk > 0)]
        c = add.y.sum() / add.p.sum()
    off = pk.on_slate == 0
    D = np.where(off, pk.clicked + (1 - pk.clicked) * kappa * pk.g, pk.clicked)
    N = np.where(off, D * c * pk.p, pk.y)
    return pd.DataFrame(dict(user=pk.user.values, half=pk.half.values, N=N, D=D), index=pk.index), c


def ratio_diff(A, Bm, rng, B=300):
    j = A.join(Bm[['N', 'D']], rsuffix='_b')
    g = j.groupby('user')[['N', 'D', 'N_b', 'D_b']].sum().values
    bs = []
    for _ in range(B):
        x = g[rng.integers(0, len(g), len(g))].sum(0); bs.append(x[0] / x[1] - x[2] / x[3])
    out = [100 * (j.N.sum() / j.D.sum() - j.N_b.sum() / j.D_b.sum()), 100 * np.std(bs)]
    for h in (0, 1):
        k = j[j.half == h]; out.append(100 * (k.N.sum() / k.D.sum() - k.N_b.sum() / k.D_b.sum()))
    return out


def h2h(a, b, rng, B=300):
    j = a[['user', 'item', 'on_slate', 'y', 'clicked', 'half']].join(b[['item', 'on_slate', 'y']], rsuffix='_b')
    j = j[(j.clicked == 1) & (j.on_slate == 1) & (j.on_slate_b == 1) & (j.item != j.item_b)]
    if len(j) < 5: return [len(j), np.nan, np.nan, np.nan, np.nan]
    g = j.assign(d=j.y - j.y_b, n=1).groupby('user')[['d', 'n']].sum().values
    bs = [(lambda x: x[0] / max(x[1], 1))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]
    return [len(j), 100 * (j.y - j.y_b).mean(), 100 * np.std(bs)] + [100 * (j.y - j.y_b)[j.half == h].mean() for h in (0, 1)]


def policies(te, lams=(0.0, 0.3, 0.45, 0.55, 0.65, 0.8), deltas=(0.1,)):
    P = {'shipped': choose(te, te.p.values, 9e9, te.p.values), 'mode4': choose(te, te.p.values, 0.10, te.p.values)}
    pcs = te.pc.values[te.is_ship.values]; r = te.rowid.values
    pc_ship = pd.Series(pcs, index=r[te.is_ship.values]).reindex(r).values
    for lam in lams:
        obj = te.pc.values * (te.p.values - lam)
        for dl in deltas:
            P[f'ratio lam{lam} d{dl}'] = choose(te, obj, dl, obj / pc_ship)
    return P


if __name__ == '__main__':
    for Td in sys.argv[1:]:
        te, rr, co = prep(Td); rng = np.random.default_rng(5)
        P = policies(te, deltas=(0.0, 0.05, 0.1))
        E = {}; out = []
        for k, pk in P.items():
            E[k], c = evaluate(pk); E0, _ = evaluate(pk, kappa=0.0, c=c)
            ck = pk[pk.clicked == 1]
            out.append(dict(pol=k, c=c, differ_m4=100 * (pk.item != P['mode4'].item).mean(), onslate=100 * ck.on_slate.mean(), LB=100 * ck.y.mean(),
                            S_k0=100 * E0.N.sum() / E0.D.sum(), S=100 * E[k].N.sum() / E[k].D.sum(), addD=100 * (E[k].D.sum() / E0.D.sum() - 1),
                            pred_S=100 * (pk.pc * pk.p * c).sum() / pk.pc.sum(), E0=E0))
        for o in out:
            k = o['pol']; e0 = o.pop('E0')
            for ref in ['mode4', 'shipped']:
                d = ratio_diff(E[k], E[ref], rng); o.update({f'dS_{ref}': d[0], f'se_{ref}': d[1], f'h0_{ref}': d[2], f'h1_{ref}': d[3]})
            o['d_i'] = o['S_k0'] - [x['S_k0'] for x in out if x['pol'] == 'mode4'][0]
            o['d_ii'] = o['dS_mode4'] - o['d_i']
            hh = h2h(P[k], P['mode4'], rng); o.update(h2h_n=hh[0], h2h_d=hh[1], h2h_se=hh[2], h2h_h0=hh[3], h2h_h1=hh[4])
        print(f'T={Td} rows {len(rr)} clicked {int(rr.clicked.sum())} mu(I)={co["I"]:.2f}')
        print(pd.DataFrame(out).round(2).to_string())
