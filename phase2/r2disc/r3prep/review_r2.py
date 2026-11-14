"""Labels review of a submitted round: realised score and where it came from.

python review_r2.py LABELS_CSV OURS_CSV ROUND_INPUT [--own-prev OWN_PREV_JSON] [--no-br] [--boot 200]
  LABELS_CSV   the round's labels, long: event_id,user_id,timestamp,itemID,clicked (earlier feedback rows ignored)
  OURS_CSV     our submitted offers rowid,itemID
  ROUND_INPUT  the round's input folder (x_pred.csv, catalog.csv, feedback.jsonl = what the model saw)
  --own-prev   the own_prev.json shipped in that round's zip (round 2: the worktree's round-1 own_prev.json), to
               reproduce the mode-4 switches exactly; --no-br skips bestresp (no switch split)
Score = 100 x P(our item == clicked | the row's event has a click), every row mapped to its event by (user_id, ts).
Splits (user-bootstrap SE): warm (a valid past click at the row's time) vs cold; warm rows where mode 4 switched away
from the mode-2 pick vs not; switched-to item class from the user's earlier POOLED slates: 'added' (never offered by
a rival there, f_pool = 0), 'rival<=50%' and 'rival>50%'; for switched rows also the mode-2 counterfactual (exact
only when the mode-2 item was on the realised slate anyway). Then our hit rate by slate size vs 1/size.
Mode-2 / mode-4 picks are recomputed as solution.py does (mode 2: most-clicked among the user's last 50 clicks
before the row's time, valid at that time, tie -> most recent; mode 4: bestresp.pick(...) if it differs), and the
share of rows where OURS equals that reproduction is printed (round 2 should be ~100 % on warm rows).
"""
import sys, os, json, argparse, collections
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from make_own_prev import read_inputs, map_rows
import bestresp

ap = argparse.ArgumentParser(); ap.add_argument('labels'); ap.add_argument('ours'); ap.add_argument('inp')
ap.add_argument('--own-prev'); ap.add_argument('--no-br', action='store_true'); ap.add_argument('--boot', type=int, default=200)
a = ap.parse_args()
xp, lab, of = read_inputs(a.inp, a.labels, a.ours)
m, labw, slates, n_amb, n_ev = map_rows(xp, lab, of)
clk = labw[labw.clicked == 1].drop_duplicates('event_id').set_index('event_id').itemID
m['clicked'] = m.event_id.map(clk); m['size'] = m.event_id.map(slates.map(len))
m['has_click'] = m.clicked.notna(); m['hit'] = (m.itemID == m.clicked) & m.has_click
m['on_slate'] = [it in slates.get(e, ()) for e, it in zip(m.event_id, m.itemID)]
print(f'rows {len(m)}, mapped to events {m.event_id.notna().sum()}, clicked events {m.has_click.sum()} '
      f'({m.has_click.mean() * 100:.1f} %), our item on its slate {m.on_slate.mean() * 100:.2f} %')

# ---- inputs the model saw
cat = pd.read_csv(f'{a.inp}/catalog.csv', dtype={'itemID': str})
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))
fb = [json.loads(l) for l in open(f'{a.inp}/feedback.jsonl', encoding='utf-8')]
own = json.load(open(a.own_prev)) if a.own_prev else None
hist = collections.defaultdict(list); npool = collections.Counter(); rival = collections.defaultdict(collections.Counter)
for e in sorted(fb, key=lambda e: e['timestamp']):
    u = e['user_id']
    if e.get('clicked_item'):
        hist[u].append((e['timestamp'], e['clicked_item']))
    if e['timestamp'] >= bestresp.POOLED_FROM:
        npool[u] += 1
        ours_e = own.get(e.get('event_id')) if own else None
        for it in e['displayed_items']:
            if it != ours_e:
                rival[u][it] += 1


def mode2(u, ts):
    h = [it for t, it in hist.get(u, []) if t < ts][-50:]
    cnt, last = {}, {}
    for k, it in enumerate(h):
        cnt[it] = cnt.get(it, 0) + 1; last[it] = k
    for it in sorted(cnt, key=lambda i: (cnt[i], last[i]), reverse=True):
        if valid(it, ts):
            return it
    return None


m['m2'] = [mode2(u, t) for u, t in zip(m.user_id, m.timestamp)]
br = {} if a.no_br else (bestresp.pick(fb, cv, list(zip(m.rowid, m.user_id, m.timestamp)), own_prev=own) or {})
m['br'] = m.rowid.map(br)
m['m4'] = [b if isinstance(b, str) and b != p else p for b, p in zip(m.br, m.m2)]
m['warm'] = m.m2.notna() | m.br.notna()
m['switched'] = m.warm & m.br.notna() & (m.br != m.m2)
m['f_pool_br'] = [rival[u][it] / npool[u] if npool[u] and isinstance(it, str) else 0.0 for u, it in zip(m.user_id, m.br)]
m['br_class'] = np.where(~m.switched, '', np.where(m.f_pool_br == 0, 'added',
                                                    np.where(m.f_pool_br <= 0.5, 'rival<=50%', 'rival>50%')))
m['m2_hit'] = (m.m2 == m.clicked) & m.has_click
m['m2_on_slate'] = [isinstance(it, str) and it in slates.get(e, ()) for e, it in zip(m.event_id, m.m2)]
w = m[m.warm]
print(f'reproduction: ours == mode-4 pick on {(w.itemID == w.m4).mean() * 100:.1f} % of warm rows ({len(w)}), '
      f'== mode-2 pick on {(w.itemID == w.m2).mean() * 100:.1f} %; bestresp picks {len(br)}, switches {m.switched.sum()}')

rng = np.random.default_rng(0)
C = m[m.has_click].copy(); users = C.user_id.unique(); uix = {u: i for i, u in enumerate(users)}
C['ui'] = C.user_id.map(uix).values
W = rng.multinomial(len(users), np.full(len(users), 1 / len(users)), size=a.boot) if a.boot else None


def score(mask, col='hit'):
    s = C[mask]
    if not len(s):
        return 'n      0'
    v = s[col].mean() * 100
    if W is None:
        return f'n {len(s):6d}  score {v:6.2f}'
    hits = np.bincount(s.ui, s[col].astype(float), len(users)); n = np.bincount(s.ui, None, len(users))
    bs = (W @ hits) / np.maximum(W @ n, 1) * 100
    return f'n {len(s):6d}  score {v:6.2f} (SE {bs.std():.2f})'


T = pd.Series(True, index=C.index)
print(f'\nREALISED SCORE (clicked rows)          {score(T)}')
print(f'  warm                                 {score(C.warm)}')
print(f'  cold                                 {score(~C.warm)}')
print(f'  warm, mode 4 kept mode 2             {score(C.warm & ~C.switched)}')
print(f'  warm, mode 4 switched                {score(C.switched)}')
for k in ('added', 'rival<=50%', 'rival>50%'):
    print(f'    switched to {k:12s}             {score(C.br_class == k)}')
print(f'  warm, mode-2 pick (any row)          {score(C.warm, "m2_hit")}   <- LB of plain mode 2 (off-slate = loss)')
if C.switched.any():
    s = C[C.switched]; o = s[s.m2_on_slate]
    print(f'  switched rows: mode-2 item still on the realised slate {s.m2_on_slate.mean() * 100:.1f} %; exact on those '
          f'(n {len(o)}): ours {o.hit.mean() * 100:.2f} vs mode 2 {o.m2_hit.mean() * 100:.2f}; '
          f'all switched: ours {s.hit.mean() * 100:.2f} vs mode-2 LB {s.m2_hit.mean() * 100:.2f}')
print('\nby slate size (clicked rows): n, share, our hit %, 100/size, hit x size')
for k, g in C.groupby('size'):
    print(f'  size {int(k):2d}  n {len(g):6d}  {len(g) / len(C) * 100:5.1f} %  hit {g.hit.mean() * 100:6.2f}  '
          f'1/size {100 / k:6.2f}  x{g.hit.mean() * k:4.2f}')
print(f'  mean slate size (clicked rows) {C["size"].mean():.2f}; random-on-slate expectation {(100 / C["size"]).mean():.2f}')
for nm, g in (('warm', C[C.warm]), ('cold', C[~C.warm])):
    if len(g):
        print(f'  {nm}: mean size {g["size"].mean():.2f}, hit {g.hit.mean() * 100:.2f} vs random-on-slate {(100 / g["size"]).mean():.2f}')
