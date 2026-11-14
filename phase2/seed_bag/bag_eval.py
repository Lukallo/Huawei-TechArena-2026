"""Issue #115: is lane A's GBDT seed bag real? Fit lane A (venue fit_model path) on round-1 days 6-7 with n_seeds=3,
check member diversity + export file md5s, then compare 1 member (= today's n_seeds=1 model, seed 0) vs the 3-seed
bag on held-out day-8 clicked slates. Paired user bootstrap. Usage: python bag_eval.py [N_SEEDS=3] [SEED0=0]"""
import sys, os, time, hashlib, tempfile, numpy as np, pandas as pd, polars as pl
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [R + '/phase2/offer', R + '/venue/agents', R + '/toolkit', R]
os.environ.setdefault('N_THREADS', '4')
import offer, venue_offer as vo, gbdt
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
S0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
D = R + '/data/round-1/phase-2-round-1-input/'
f = pd.read_csv(D + 'feedback_long.csv'); c = pd.read_csv(D + 'catalog.csv')
items = pd.Index(sorted(set(f.itemID) | set(c.itemID))); n = len(items)
f['i'] = items.get_indexer(f.itemID); f['u'] = f.user_id.astype('category').cat.codes
D6 = 1736121600; DAY = 86400; FE = D6 + 2 * DAY
tr = f[f.timestamp < FE]; te = f[(f.timestamp >= FE) & (f.timestamp < FE + DAY)]
eid = tr.event_id.astype('category').cat.codes
hist = pl.DataFrame({'event_id': eid.values.astype(np.int64), 'user_id': tr.u.values.astype(np.int64),
                     'item_id': tr.i.values.astype(np.int64), 'timestamp': tr.timestamp.values.astype(np.int64),
                     'clicked': tr.clicked.values.astype(np.int8)})
_OM = offer.OfferModel
offer.OfferModel = lambda **kw: _OM(n_seeds=NS, **kw)          # venue fit_model path, only n_seeds changed
t = time.time(); m = vo.fit_model(hist, [], n, max_rounds=3000, device='cpu', seed=S0); offer.OfferModel = _OM
print(f"fit n_seeds={NS} seed0={S0} in {time.time()-t:.0f}s; params {m.gbdt_params}; best_iters {[b[2] for b in m.gbdt_bag]}", flush=True)
print("gbdt is gbdt_bag[0]:", m.gbdt is m.gbdt_bag[0])
# export: file count + md5
with tempfile.TemporaryDirectory() as d:
    vo.export_native(m, d)
    for fn in sorted(x for x in os.listdir(d) if x.startswith('model_gbdt')):
        print('  ', fn, hashlib.md5(open(os.path.join(d, fn), 'rb').read()).hexdigest())
# held-out day-8 clicked slates
g = te[te.groupby('event_id').clicked.transform('sum') > 0]
sl = [(d.u.iat[0], d.i.values, int(np.argmax(d.clicked.values))) for _, d in g.groupby('event_id', sort=False)]
ck = tr[tr.clicked == 1].sort_values('timestamp')
H = {u: list(zip(d.i.values, d.timestamp.values)) for u, d in ck.groupby('u')}
hs = [[(int(i), int(t), 1) for i, t in H.get(u, [])[-50:]] for (u, _, _) in sl]
K = max(len(s[1]) for s in sl); cand = np.full((len(sl), K), -1, np.int64)
for r, (u, it, _) in enumerate(sl): cand[r, :len(it)] = it
us = np.array([s[0] for s in sl])
def ev(P):
    acc = np.empty(len(sl)); auc = np.full(len(sl), np.nan)
    for r, (u, it, ci) in enumerate(sl):
        s = P[r, :len(it)]; top = np.flatnonzero(s == s.max()); acc[r] = (ci in top) / len(top)
        o = np.delete(s, ci)
        if len(o): auc[r] = np.mean((s[ci] > o) + 0.5 * (s[ci] == o))
    return acc, auc
def boot(a, b, B=1000, seed=0):
    rng = np.random.default_rng(seed); dd = a - b; ok = ~np.isnan(dd); dd = dd[ok]
    uq, inv = np.unique(us[ok], return_inverse=True)
    s = np.bincount(inv, weights=dd, minlength=len(uq)); cn = np.bincount(inv, minlength=len(uq))
    bs = [(w * s).sum() / (w * cn).sum() for w in (np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq)) for _ in range(B))]
    return dd.mean(), float(np.std(bs))
bag = m.gbdt_bag; res = {}
for j in range(NS):
    m.gbdt_bag = [bag[j]]; res[f'm{j}'] = ev(np.asarray(m.score(hs, cand), float))
m.gbdt_bag = bag; res['bag'] = ev(np.asarray(m.score(hs, cand), float))
# member diversity on 1000 GBDT rows (raw margins of the scoring matrix)
Xp = m._X(m.st, m._hb(hs[:300]), np.where(cand[:300] >= 0, cand[:300], -1))[:1000]
Z = np.array([gbdt.predict(b, Xp, raw=True) for b in bag])
print(f"slates {len(sl)}; member raw-margin max|diff| vs m0: {[float(np.abs(Z[j]-Z[0]).max()) for j in range(NS)]}; corr {np.corrcoef(Z).round(4).tolist()}")
for k, (a, u) in res.items(): print(f"  {k:4s} slate_acc {a.mean():.4f}  auc {np.nanmean(u):.4f}")
a0, u0 = res['m0']; a1, u1 = res['bag']
print("bag - m0 (today's model): d_acc %+.4f (SE %.4f)  d_auc %+.4f (SE %.4f)" % (*boot(a1, a0), *boot(u1, u0)))
ma = np.mean([res[f'm{j}'][0] for j in range(NS)], 0); mu = np.mean([res[f'm{j}'][1] for j in range(NS)], 0)
print("bag - mean single member:  d_acc %+.4f (SE %.4f)  d_auc %+.4f (SE %.4f)" % (*boot(a1, ma), *boot(u1, mu)))
