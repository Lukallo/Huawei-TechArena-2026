# Apply hits on the real round-2 input on top of mode-4 picks (bestresp r2_picks.pkl key ('model', False)).
import json, time, collections, pandas as pd, hits
D = 'C:/Users/luka/Documents/Huawei/phase-2-round-2-input'
pk = pd.read_pickle('../bestresp/r2_picks.pkl')[('model', False)]
fb = [json.loads(l) for l in open(f'{D}/feedback.jsonl')]
cat = pd.read_csv(f'{D}/catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
xp = list(pd.read_csv(f'{D}/x_pred.csv')[['rowid', 'user_id', 'timestamp']].itertuples(index=False, name=None))
t0 = time.time(); st = hits.hit_scores(fb); t1 = time.time()
print('hit list (item, q, clicked first exposures, wins, validity):'); [print(' ', h) for h in hits.describe(fb, cv)]
R0 = min(x[2] for x in xp); print('round-2 x_pred ts range', R0, max(x[2] for x in xp))
for segs in (('nohist',), ('nohist', 'one')):
    for pol in ('rot', 'one', 'firstk'):
        info = {}; t2 = time.time()
        out = hits.apply_hits(pk, fb, cv, xp, policy=pol, segments=segs, state=st, info=info)
        el = time.time() - t2
        seg = collections.Counter(v[0] for v in info.values())
        chg = collections.Counter((v[0], pk.get(r) is not None and pk.get(r) != v[1]) for r, v in info.items())
        it = collections.Counter((v[0], v[1][-6:]) for v in info.values())
        ex = collections.Counter(min(v[2], 3) for v in info.values())
        print(f'{"+".join(segs)} {pol}: rows overridden {len(info)} {dict(seg)}; of which had a mode-4 pick that differs {dict(chg)}; items {dict(it)}; exposure idx {dict(ex)}; apply {el:.1f}s (+hit list {t1-t0:.1f}s)')
# segment sizes
_, shown, clk, _, _ = st
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))
c = collections.Counter()
for r, u, ts in xp:
    vc = [n for i, n in clk.get(u, {}).items() if valid(i, ts)]; top = max(vc) if vc else 0
    c[('new' if u not in shown else 'nohist') if top == 0 else ('one' if top == 1 else 'warm2+')] += 1
print('round-2 rows by segment', dict(c))
