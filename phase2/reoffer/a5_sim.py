"""Issue #90 A5: pooled-slate decision simulation (h1_sim2.py) at the rank-controlled multiplier.
  python phase2/reoffer/a5_sim.py LANEA_OFFERS_CSV [DATA_DIR] [--rows 8000]
Listener (MNL over the pooled distinct items): w(i) = ctr(i)^s * exp(d * rc_i + e * sk_i), ctr = all-data smoothed CTR
(prior 20), rc = user clicked i before, sk = shown before and never clicked. 14 rivals, 5 rival assumptions (as in
h1_sim2.py). Policies: top = top-CTR valid item; reoffer = best valid past click when d + s*log ctr(past) >
s*log ctr(top), else top; laneA = venue-v2's actual offer. Score = w(ours) / sum of w over the pooled items.
(d, e, s) scenarios come from a1_fit.json: the point estimate and d - 1 SE (user-bootstrap SE and model SE), with
s = slope at user rank 10+ (b + c_10+) and, as a sensitivity, s = 1 with d rescaled to d / slope (CTR-scale M)."""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith('--') and sys.argv[i - 1] != '--rows']
OFF = args[0]
D = args[1] if len(args) > 1 else os.path.join(HERE, '..', '..', 'data', 'round-1', 'phase-2-round-1-input')
NROWS = int(sys.argv[sys.argv.index('--rows') + 1]) if '--rows' in sys.argv else 8000
fit = json.load(open(os.path.join(HERE, 'a123_results.json')))
p, pse = fit['rank'], fit['rank_se']
slope = p['b_logctr'] + p['c_10+']
d, e = p['d_reclick'], p['e_skip']; sd_b = pse['d_reclick']; sd_m = fit.get('rank_model_se', {}).get('d_reclick', 0.357)
SC = {'point s=%.2f' % slope: (d, e, slope), 'd-1SE(boot) s=%.2f' % slope: (d - sd_b, e, slope),
      'd-1SE(model) s=%.2f' % slope: (d - sd_m, e, slope),
      'point s=1': (d / slope, e / slope, 1.0), 'd-1SE(boot) s=1': ((d - sd_b) / slope, e / slope, 1.0)}
f = pd.read_parquet(os.path.join(D, 'feedback_long.parquet')); x = pd.read_parquet(os.path.join(D, 'x_pred.parquet'))
c = pd.read_parquet(os.path.join(D, 'catalog.parquet')); o = pd.read_csv(OFF, dtype=str).set_index('rowid').itemID
PR = f.clicked.mean(); NR = 14
x = x.sample(NROWS, random_state=0).reset_index(drop=True)
items = c.itemID.values; ix = {k: i for i, k in enumerate(items)}; vf = c.valid_from.values; vt = c.valid_to.values; NI = len(items)
g = f.groupby('itemID').clicked.agg(['sum', 'size']); s_ = np.zeros(NI); n_ = np.zeros(NI)
for k, (a1, b1) in zip(g.index, g.values):
    if k in ix: s_[ix[k]] = a1; n_[ix[k]] = b1
rank = {a: (s_ + PR * a) / (n_ + a) for a in (5, 10, 20, 50, 100)}; rank['cnt'] = s_ + 1e-6 * n_; wl = rank[20]; lw = np.log(wl)
ck = f[f.clicked == 1].groupby('user_id').itemID.apply(lambda v: [ix[i] for i in set(v) if i in ix]).to_dict()
mx = f.groupby(['user_id', 'itemID']).clicked.max().reset_index()
skd = mx[mx.clicked == 0].groupby('user_id').itemID.apply(lambda v: set(ix[i] for i in v if i in ix)).to_dict()
top = np.argsort(-wl)[:300]
res = {sc: {k: [] for k in ('clones', 'popular', 'random', 'spread50', 'half_reclick')} for sc in SC}
sw = {sc: 0 for sc in SC}; us = []; r2 = np.random.default_rng(1); nla = 0
for rid, u, t in zip(x.rowid.values, x.user_id.values, x.timestamp.values):
    v = (vf <= t) & (t < vt); vi = np.flatnonzero(v); best = lambda key: vi[np.argmax(key[vi])]
    a = best(wl); mine = [i for i in ck.get(u, []) if v[i]]; bc = max(mine, key=lambda i: wl[i]) if mine else a
    la = ix.get(o.get(rid), a); nla += la in set(ck.get(u, []))
    t50 = [i for i in top if v[i]][:50]; popv = vi[np.argsort(-rank['cnt'][vi])[:14]]
    riv = {'clones': [best(rank[k]) for k in (5, 10, 20, 50, 100, 'cnt')], 'popular': list(r2.choice(popv, NR)),
           'random': list(r2.choice(vi, NR)), 'spread50': list(r2.choice(t50, NR)),
           'half_reclick': list(r2.choice(t50, NR // 2)) + ([bc] * (NR // 2) if mine else list(r2.choice(t50, NR // 2)))}
    cs = set(ck.get(u, [])); ss = skd.get(u, set()); us.append(u)
    for sc, (dd, ee, sl) in SC.items():
        b = bc if (mine and dd + sl * lw[bc] > sl * lw[a]) else a; sw[sc] += (b != a)
        w = lambda i: np.exp(sl * lw[i] + (dd if i in cs else 0.0) + (ee if i in ss else 0.0))
        for k, rv in riv.items():
            out = []
            for pick in (a, b, la):
                pool = set(rv) | {pick}; out.append(w(pick) / sum(map(w, pool)))
            res[sc][k].append(out)
us = np.array(us); summary = {}
print(f'rows {len(x)}; lane A offer is an own past click in {nla / len(x):.3f} of sampled rows', flush=True)
for sc in SC:
    line = []; summary[sc] = {'switched': sw[sc] / len(x)}
    for k, vv in res[sc].items():
        vv = np.array(vv); row = {}
        for nm, dlt in (('reoffer-top', vv[:, 1] - vv[:, 0]), ('reoffer-laneA', vv[:, 1] - vv[:, 2])):
            dd_ = pd.Series(dlt).groupby(us).mean()
            bs = [dd_.sample(len(dd_), replace=True, random_state=i).mean() for i in range(200)]
            row[nm] = (float(dlt.mean()), float(np.std(bs)))
        summary[sc][k] = row
        line.append(f"{k} {row['reoffer-top'][0]:+.4f}±{row['reoffer-top'][1]:.4f} (vs laneA {row['reoffer-laneA'][0]:+.4f})")
    print(f'{sc} (d={SC[sc][0]:.3f}, M=exp(d)={np.exp(SC[sc][0]):.2f}): switched {sw[sc] / len(x):.3f} | ' + ' | '.join(line), flush=True)
json.dump(summary, open(os.path.join(HERE, 'a5_results.json'), 'w'), indent=1)
