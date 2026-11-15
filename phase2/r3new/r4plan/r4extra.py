"""Extra round-4 decision numbers from a round's labels (complements r4kit/r3labels.py).
usage: r4extra.py INPUT_DIR LABELS.csv
X1 last-pick rule: on clicked rows, LP = the user's most recent click before the row (feedback or in-round game).
   P(win | LP on slate) overall and by k = unclicked in-round exposures of LP since that click (0,1,2,3+).
X2 consensus: slate-size distribution (warm / cold rows), P(row clicked) by slate size.
X3 cold item: per candidate item, share of cold slates holding it and P(win | on slate, cold row clicked)."""
import sys, json, numpy as np, pandas as pd
inp, lab = sys.argv[1:3]
cfg = json.load(open(inp + '/round_config.json')); W0, W1 = cfg['window']
fb = pd.read_parquet(inp + '/feedback_long.parquet'); cat = set(pd.read_csv(inp + '/catalog.csv').itemID)
try: L = pd.read_csv(lab, engine='pyarrow')
except Exception: L = pd.read_csv(lab)
G = L[(L.timestamp >= W0) & (L.timestamp < W1)].copy()
G = G[~G.event_id.isin(set(fb.event_id))]
print(f'game lines {len(G)}, events {G.event_id.nunique()}')
# all clicks in time order (feedback + game)
C = pd.concat([fb[fb.clicked == 1].assign(g=0), G[G.clicked == 1].assign(g=1)])[['event_id', 'user_id', 'timestamp', 'itemID', 'g']]
ev = G.groupby('event_id').agg(u=('user_id', 'first'), t=('timestamp', 'first'), size=('itemID', 'size'), c=('clicked', 'sum'))
win = G[G.clicked == 1].drop_duplicates('event_id').set_index('event_id').itemID
ev['win'] = win.reindex(ev.index)
ev = ev.reset_index().sort_values(['t', 'event_id'])
# LP before each event: merge_asof on time (strictly before)
Cs = C.sort_values('timestamp').rename(columns={'timestamp': 'tc', 'itemID': 'lp', 'g': 'lp_game', 'user_id': 'u', 'event_id': 'lp_ev'})
ev = pd.merge_asof(ev.sort_values('t'), Cs[['u', 'tc', 'lp', 'lp_game']], left_on='t', right_on='tc', by='u', allow_exact_matches=False)
fbc = fb[(fb.clicked == 1) & fb.itemID.isin(cat)].sort_values('timestamp').groupby('user_id').itemID.last()
ev['cold'] = ~ev.u.isin(fbc.index)
slate = set(zip(G.event_id, G.itemID))
ev['lp_on'] = [isinstance(i, str) and (e, i) in slate for e, i in zip(ev.event_id, ev.lp)]
# k = in-round exposures of LP after its click time, before this event, unclicked
S = G[['user_id', 'timestamp', 'itemID', 'clicked']].rename(columns={'user_id': 'u', 'itemID': 'lp'})
S = S[S.clicked == 0].sort_values('timestamp')
m = ev[['event_id', 'u', 't', 'tc', 'lp']].dropna().merge(S, on=['u', 'lp'])
m = m[(m.timestamp > m.tc) & (m.timestamp < m.t)]
ev['k'] = ev.event_id.map(m.groupby('event_id').size()).fillna(0).astype(int)
ck = ev[ev.c > 0]
q = ck[ck.lp_on]
print(f'\n== X1 LAST-PICK  clicked rows {len(ck)}; LP exists {ck.lp.notna().mean():.3f}; LP on slate {ck.lp_on.mean():.3f}; '
      f'LP from game {ck.lp_game.eq(1).mean():.3f}')
print(f'P(win=LP | LP on slate, clicked) = {(q.win == q.lp).mean():.3f} (n {len(q)}); LP from game: {(q.win == q.lp)[q.lp_game == 1].mean():.3f}, from feedback: {(q.win == q.lp)[q.lp_game == 0].mean():.3f}')
print('   by k misses since LP click: ' + '  '.join(f'k={k}:{v.mean():.3f}(n{len(v)})' for k, v in (q.win == q.lp).groupby(q.k.clip(upper=3))))
print('   by slate size: ' + '  '.join(f's{k}:{v.mean():.3f}(n{len(v)})' for k, v in (q.win == q.lp).groupby(q['size'].clip(upper=6))))
print('   by game day: ' + '  '.join(f'd{int(k)}:{v.mean():.3f}' for k, v in (q.win == q.lp).groupby((q.t - W0) // 86400)))
print('== X2 CONSENSUS  slate size share (warm | cold) and P(row clicked) by size')
for nm, sub in (('warm', ev[~ev.cold]), ('cold', ev[ev.cold])):
    d = sub['size'].clip(upper=6).value_counts(normalize=True).sort_index()
    print(f'   {nm} n={len(sub)} mean {sub["size"].mean():.2f}: ' + ' '.join(f's{k}:{v:.3f}' for k, v in d.items()))
print('   P(clicked) by size: ' + ' '.join(f's{k}:{v:.3f}' for k, v in (ev.c > 0).groupby(ev['size'].clip(upper=6)).mean().items()))
print('== X3 COLD ITEM (cold rows: no valid feedback click)')
cr = ev[ev.cold]; ce = set(cr.event_id); Gc = G[G.event_id.isin(ce)]
top = Gc.itemID.value_counts().head(8); cclk = set(cr[cr.c > 0].event_id)
fbpop = fb[fb.clicked == 1].itemID.value_counts(); rk = {it: i + 1 for i, it in enumerate(fbpop.index)}
for it, n in top.items():
    on = Gc[(Gc.itemID == it) & Gc.event_id.isin(cclk)]
    print(f'   {it[:14]} on {n / len(cr):.3f} of cold slates; P(win | on, clicked) {on.clicked.mean():.3f} (n {len(on)}); fb-click rank {rk.get(it, "-")}')
