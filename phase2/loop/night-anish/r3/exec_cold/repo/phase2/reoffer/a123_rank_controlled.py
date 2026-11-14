"""Issue #90, A1-A3 (see PREREG.md). Rank-controlled re-click / skip multipliers.
  python phase2/reoffer/a123_rank_controlled.py [DATA_DIR] [--stage a1|a2|all]
A1 fits on 6-7 Jan only. A2 applies the frozen fit to 8 Jan clicked slates. A3 is descriptive (all 3 days)."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
D = next((a for a in sys.argv[1:] if not a.startswith('--') and a not in ('a1', 'a2', 'all')),
         os.path.join(HERE, '..', '..', 'data', 'round-1', 'phase-2-round-1-input'))
STAGE = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in sys.argv else 'all'
T0 = 1736121600; DAY = 86400; A = 20
# 6-7 Jan has no event at user rank >= 20 (checked in the first A1 run), so the top bin is 10+ (deviation from
# PREREG, which listed 10-19 and 20+ separately; the 20+ coefficient was unidentified).
BINS = [0, 2, 5, 10, 10**9]; BN = ['0-1', '2-4', '5-9', '10+']
NB = 200


def flags(f, ucol='user_id'):
    f = f.sort_values([ucol, 'timestamp', 'event_id']).reset_index(drop=True)
    ev = f.drop_duplicates('event_id')[[ucol, 'event_id', 'timestamp']].copy()
    ev['rank'] = ev.groupby(ucol).cumcount()
    f = f.merge(ev[['event_id', 'rank']], on='event_id')
    f = f.sort_values([ucol, 'timestamp', 'event_id']).reset_index(drop=True)
    g = f.groupby([ucol, 'itemID'])
    f['k'] = g.cumcount(); f['pc'] = g.clicked.cumsum() - f.clicked
    f['gap_h'] = (f.timestamp - g.timestamp.shift()) / 3600
    f['rc'] = (f.pc > 0).astype(float); f['sk'] = ((f.k > 0) & (f.pc == 0)).astype(float)
    f['rb'] = np.searchsorted(BINS, f['rank'].values, side='right') - 1
    return f


def ctr_loo(fit):
    it = fit.groupby('itemID').clicked.agg(['sum', 'size']); pr = fit.clicked.mean()
    s = fit.itemID.map(it['sum']).values; n = fit.itemID.map(it['size']).values
    return (s - fit.clicked.values + pr * A) / (n - 1 + A), it, pr


def design(s, rank_terms=True, gapbins=None):
    lw = np.log(s.w.values)
    cols = [lw]; names = ['b_logctr']
    if rank_terms:
        for j in range(1, len(BN)):
            cols.append(lw * (s.rb.values == j)); names.append('c_' + BN[j])
    if gapbins is None:
        cols += [s.rc.values, s.sk.values]; names += ['d_reclick', 'e_skip']
    else:
        for j, (lo, hi) in enumerate(gapbins):
            m = (s.gap_h.values > lo) & (s.gap_h.values <= hi)
            cols.append(s.rc.values * m); names.append(f'd_gap{lo}-{hi}')
        cols.append(s.sk.values); names.append('e_skip')
    return np.column_stack(cols), names


def fit_clogit(X, eid, y):
    ne = eid.max() + 1
    def f(b):
        u = X @ b; u = u - u.max(); eu = np.exp(u); den = np.bincount(eid, eu, ne)
        p = eu / den[eid]
        nll = -(np.log(p[y == 1])).sum()
        gr = -(X[y == 1].sum(0) - np.array([np.bincount(eid, p * X[:, j], ne).sum() for j in range(X.shape[1])]))
        return nll, gr
    b0 = np.zeros(X.shape[1]); b0[0] = 1.0
    return minimize(f, b0, jac=True, method='L-BFGS-B').x


def boot_fit(s, X, names, nb=NB, seed=0):
    eid = pd.factorize(s.event_id)[0]; y = s.clicked.values
    b = fit_clogit(X, eid, y)
    # user bootstrap: resample users, weight rows by multiplicity (replicate events)
    users, uix = np.unique(s.user_id.values, return_inverse=True)
    rows_by_u = pd.Series(np.arange(len(s))).groupby(uix).apply(np.array).values
    rng = np.random.default_rng(seed); bs = []
    for r in range(nb):
        pick = rng.integers(0, len(users), len(users))
        parts = []; off = 0; eids = []
        for k, u in enumerate(pick):
            ix = rows_by_u[u]; parts.append(ix); eids.append(eid[ix] + 0)  # event ids made unique below
        ix = np.concatenate(parts)
        rep = np.repeat(np.arange(len(pick)), [len(rows_by_u[u]) for u in pick])
        e2 = pd.factorize(pd.Series(eid[ix]).astype(str) + '_' + pd.Series(rep).astype(str))[0]
        bs.append(fit_clogit(X[ix], e2, y[ix]))
    bs = np.array(bs)
    # also the model-based SE (observed information of the conditional logit)
    u = X @ b; eu = np.exp(u - u.max()); ne = eid.max() + 1; p = eu / np.bincount(eid, eu, ne)[eid]
    mu = np.column_stack([np.bincount(eid, p * X[:, j], ne) for j in range(X.shape[1])])
    Z = X - mu[eid]; I = (Z * p[:, None]).T @ Z
    try:
        hse = np.sqrt(np.diag(np.linalg.pinv(I)))
    except Exception:
        hse = np.full(X.shape[1], np.nan)
    iqr = (np.percentile(bs, 75, 0) - np.percentile(bs, 25, 0)) / 1.349
    print('   bootstrap IQR/1.349 SE:', dict(zip(names, iqr.round(3))), flush=True)
    print('   model-based SE:', dict(zip(names, hse.round(3))), flush=True)
    return b, bs.std(0), bs


def main():
    f = pd.read_parquet(os.path.join(D, 'feedback_long.parquet'))
    f['n'] = f.groupby('event_id').clicked.transform('size'); f['anyc'] = f.groupby('event_id').clicked.transform('max')
    f = flags(f)
    fit = f[f.timestamp < T0 + 2 * DAY].copy()
    fit['w'], it, pr = ctr_loo(fit)
    res = {}
    s = fit[(fit.anyc == 1) & (fit.n >= 2)].copy()
    print(f'A1 fit clicked slates n={s.event_id.nunique()} imps={len(s)} rc imps={int(s.rc.sum())} sk imps={int(s.sk.sum())}'
          f' users={s.user_id.nunique()}', flush=True)
    for tag, rt in (('rank', True), ('norank', False)):
        X, names = design(s, rt)
        b, se, bs = boot_fit(s, X, names)
        res[tag] = dict(zip(names, b.tolist())); res[tag + '_se'] = dict(zip(names, se.tolist()))
        print(tag, ' '.join(f'{k}={v:.3f}±{e:.3f}' for k, v, e in zip(names, b, se)), flush=True)
        print(f'  M=exp(d)={np.exp(b[names.index("d_reclick")]):.2f} [1SE {np.exp(b[names.index("d_reclick")]-se[names.index("d_reclick")]):.2f},'
              f' {np.exp(b[names.index("d_reclick")]+se[names.index("d_reclick")]):.2f}]  S=exp(e)={np.exp(b[names.index("e_skip")]):.2f}'
              f' ±SE(e) {se[names.index("e_skip")]:.3f}', flush=True)
        if tag == 'rank':
            sl = b[0] + b[1:len(BN)]
            print('  slope per rank bin (b+c):', dict(zip(BN, np.r_[b[0], sl].round(3))), flush=True)
            # CTR-scale multiplier at 20+: M^(1/slope)
            dd = b[names.index('d_reclick')]; ds = se[names.index('d_reclick')]
            print(f'  CTR-scale M at rank 10+ (exp(d/slope)): {np.exp(dd / sl[-1]):.2f}; at d-1SE {np.exp((dd - ds) / sl[-1]):.2f}', flush=True)
    json.dump(res, open(os.path.join(HERE, 'a1_fit.json'), 'w'), indent=1)
    if STAGE == 'a1':
        return
    # ------------------------------------------------------------------ A2 (frozen)
    p = res['rank']; names = list(p.keys()); bvec = np.array([p[k] for k in names])
    def score_day3(ff, ucol='user_id'):
        t = ff[(ff.timestamp >= T0 + 2 * DAY) & (ff.timestamp < T0 + 3 * DAY) & (ff.anyc == 1) & (ff.n >= 2)].copy()
        t['w'] = ((t.itemID.map(it['sum']).fillna(0) + pr * A) / (t.itemID.map(it['size']).fillna(0) + A)).values
        X, nm = design(t, True); assert nm == names
        u0 = X[:, :len(BN)] @ bvec[:len(BN)]; u1 = X @ bvec
        t['u0'] = u0; t['u1'] = u1
        out = []
        for col in ('u0', 'u1'):
            mx = t.groupby('event_id')[col].transform('max'); top = pd.Series(np.isclose(t[col], mx), index=t.index)
            nt = top.groupby(t.event_id).transform('sum')
            t['acc_' + col] = (top & (t.clicked == 1)) / nt
        e = t.groupby('event_id').agg(user=(ucol, 'first'), a0=('acc_u0', 'sum'), a1=('acc_u1', 'sum'),
                                      rc=('rc', 'max'), sk=('sk', 'max'))
        return e
    def report(e, label, nb=2000, seed=0):
        out = {}
        for nm, m in (('all', np.ones(len(e), bool)), ('repeat', (e.rc + e.sk).values > 0), ('rc', e.rc.values > 0),
                      ('sk_only', (e.sk.values > 0) & (e.rc.values == 0))):
            x = e[m]; d = (x.a1 - x.a0)
            g = pd.DataFrame({'d': d, 'u': x.user}).groupby('u').d.agg(['sum', 'size'])
            rng = np.random.default_rng(seed); bsv = []
            for _ in range(nb):
                k = rng.integers(0, len(g), len(g)); bsv.append(g['sum'].values[k].sum() / max(g['size'].values[k].sum(), 1))
            se = float(np.std(bsv)); out[nm] = dict(n=int(len(x)), users=int(len(g)), acc0=float(x.a0.mean()),
                                                     acc1=float(x.a1.mean()), gain=float(d.mean()), se=se)
            print(f'{label} {nm}: n={len(x)} users={len(g)} acc base={x.a0.mean():.3f} treat={x.a1.mean():.3f} '
                  f'gain={d.mean():+.4f} ± {se:.4f} ({d.mean()/se if se>0 else 0:+.1f} SE)', flush=True)
        return out
    e = score_day3(f); r2 = report(e, 'A2')
    # control: shuffle user ids across events
    rng = np.random.default_rng(1); ev = f[['event_id', 'user_id']].drop_duplicates('event_id').copy()
    ev['u2'] = rng.permutation(ev.user_id.values)
    h = f[['event_id', 'timestamp', 'itemID', 'clicked', 'n', 'anyc']].merge(ev[['event_id', 'u2']], on='event_id')
    h = flags(h, 'u2'); h['user_id'] = h['u2']
    ec = score_day3(h); rc_ = report(ec, 'A2-control')
    bars = dict(repeat_gain_ge_015=r2['repeat']['gain'] >= 0.15, repeat_ge_2se=r2['repeat']['gain'] >= 2 * r2['repeat']['se'],
                overall_nonneg=r2['all']['gain'] >= 0,
                control_vanishes=rc_['repeat']['gain'] <= 2 * rc_['repeat']['se'])
    print('A2 bars:', bars, 'PASS' if all(bars.values()) else 'FAIL', flush=True)
    res['A2'] = r2; res['A2_control'] = rc_; res['A2_bars'] = bars
    # ------------------------------------------------------------------ A3 gap (all 3 days, rank-controlled)
    a = f[(f.anyc == 1) & (f.n >= 2)].copy()
    itall = f.groupby('itemID').clicked.agg(['sum', 'size']); pra = f.clicked.mean()
    a['w'] = (a.itemID.map(itall['sum']) - a.clicked + pra * A) / (a.itemID.map(itall['size']) - 1 + A)
    GB = [(0, 6), (6, 24), (24, 48), (48, 1e9)]
    X, nm = design(a, True, GB)
    b, se, _ = boot_fit(a, X, nm, nb=100)
    res['A3'] = {}
    for (lo, hi) in GB:
        k = nm.index(f'd_gap{lo}-{hi}'); n_rc = int(((a.rc > 0) & (a.gap_h > lo) & (a.gap_h <= hi)).sum())
        res['A3'][f'{lo}-{hi}'] = dict(d=float(b[k]), se=float(se[k]), M=float(np.exp(b[k])), n_rc_imps=n_rc)
        print(f'A3 gap {lo}-{hi} h: d={b[k]:.3f}±{se[k]:.3f} M={np.exp(b[k]):.2f} [{np.exp(b[k]-se[k]):.2f},{np.exp(b[k]+se[k]):.2f}]'
              f' n rc imps={n_rc}', flush=True)
    json.dump(res, open(os.path.join(HERE, 'a123_results.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
