# Error map of the round-3 config (p_r3) on round-2 labels, official scale. Needs replay_r2.pkl.
# Ceilings (all on the official q scale, row-weighted):
#   feas_user : warm segments - ONE past-clicked item per user, chosen in hindsight to maximise the user's summed q;
#               rows where that item is not valid keep the r3 pick (a constant-per-user re-offer: same class as r3).
#   feas_day  : no-history segments - ONE item per (segment, UTC day), chosen in hindsight (valid at the row or q=0).
#   row_past  : per row, best valid past click (oracle within the re-offer class).   slate_max: best item on the slate.
import json, collections, numpy as np, pandas as pd
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'
from replay import R, scores, _se
cat = pd.read_csv(H + 'd_r2/catalog.csv').set_index('itemID'); VF, VT = cat.valid_from.to_dict(), cat.valid_to.to_dict()
val = lambda i, t: VF.get(i, 9e18) <= t < VT.get(i, 0)
hc = collections.defaultdict(set)
for l in open(H + 'd_r2/feedback.jsonl'):
    e = json.loads(l)
    if e.get('clicked_item'): hc[e['user_id']].add(e['clicked_item'])
won, q3 = scores(R.p_r3.values); R['q3'] = q3; R['w3'] = won
R['qmax'] = [max(d.values()) if d else 0 for d in R.q]
R['qrow'] = [max([d.get(i, 0) for i in hc[u] if val(i, t)] + [0]) if hc[u] else np.nan for d, u, t in zip(R.q, R.user, R.ts)]
# per-user hindsight constant past click
fu = np.full(len(R), np.nan)
for u, g in R.groupby('user'):
    if not hc[u]: continue
    best, bv = None, -1
    for i in hc[u]:
        v = sum(d.get(i, 0) if val(i, t) else q for d, t, q in zip(g.q, g.ts, g.q3))
        if v > bv: best, bv = i, v
    fu[g.index] = [d.get(best, 0) if val(best, t) else q for d, t, q in zip(g.q, g.ts, g.q3)]
R['qfu'] = fu
NOH = ['new user', 'seen, never clicked', 'all clicks expired']
fd = np.full(len(R), np.nan)
for (s, dday), g in R[R.seg.isin(NOH)].groupby(['seg', 'day']):
    items = set(i for d in g.q for i in d)
    tot = {i: sum(d.get(i, 0) if val(i, t) else 0 for d, t in zip(g.q, g.ts)) for i in items}
    b = max(tot, key=tot.get); fd[g.index] = [d.get(b, 0) if val(b, t) else 0 for d, t in zip(g.q, g.ts)]
R['qfd'] = fd
R['slate1'] = np.where(R.n_slate == 1, 'one-item slate', 'slate >= 2')
R['early'] = np.where(R.early36, 'first 36 h', 'after 36 h')
R['dayc'] = 'day ' + R.day.astype(str)
R['r3_eq_ad'] = np.where(R.p_r3 == R.p_r2ad, 'r3 = r2ad pick', 'r3 != r2ad pick')
N = len(R); rows = []
for dim in ['seg', 'slate1', 'early', 'dayc', 'r3_eq_ad']:
    for s, g in R.groupby(dim):
        m = (R[dim] == s).values
        ours = g.q3.mean() * 100
        feas = (g.qfd if s in NOH else g.qfu).mean() * 100 if dim == 'seg' else np.nan
        if dim != 'seg':   # cross cuts: feasible = per-row mix of the two
            feas = np.where(g.seg.isin(NOH), g.qfd, g.qfu).mean() * 100
        rows.append(dict(dim=dim, segment=s, rows=len(g), row_share=len(g) / N * 100, click_share=g.clicked.sum() / R.clicked.sum() * 100,
                         realised=g.w3[g.clicked].mean() * 100, ours_off=ours, se=_se(np.where(m, R.q3, 0), m.sum()),
                         feas=feas, row_past=g.qrow.mean() * 100, slate_max=g.qmax.mean() * 100,
                         pts_lost=len(g) / N * (feas - ours), pts_to_slate_max=len(g) / N * (g.qmax.mean() * 100 - ours)))
T = pd.DataFrame(rows).round(2)
pd.set_option('display.width', 250); print(T.to_string())
print('total official r3 %.2f; feasible ceiling %.2f; slate max %.2f' % (R.q3.mean() * 100, np.where(R.seg.isin(NOH), R.qfd, R.qfu).mean() * 100, R.qmax.mean() * 100))
T.to_csv(H + 'errmap_r2.csv', index=False)
R[['rowid', 'qfu', 'qfd', 'qrow', 'qmax']].to_pickle(H + 'ceil_r2.pkl')
