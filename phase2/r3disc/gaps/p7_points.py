"""Probe 7: points-available table on realised round 2 (exact; off-slate = loss).
Policy NEW = top round-1-clicked item valid at the row; WARM = argmax over valid past clicks of n - LAM*miss (tie: most recent); NOPAST = ours."""
import pickle, sys
from cand import *
from rules import *
LAM = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
d = load(); FB = d['FB']; cat = d['cat']
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
RS = pickle.load(open(f'{HERE}/rs_r2.pkl', 'rb'))
g1 = collections.Counter(e[3] for e in FB if e[1] >= R1_0 and isinstance(e[3], str)); order = [i for i, _ in g1.most_common(300)]
hit = lambda t: next(i for i in order if CV[i][0] <= t < CV[i][1])
RL = all_rules(); pm = mk(RL['mode2 (n, recent)']); pa = mk(lambda F: c(F, 'n') - LAM * c(F, 'miss') + tie(F))
if len(sys.argv) > 2 and sys.argv[2] == 'D':   # rule D: (n - LAM*miss) / (1 + 0.1*since)
    pa = mk(lambda F: np.where(c(F, 'n') - LAM * c(F, 'miss') > 0, (c(F, 'n') - LAM * c(F, 'miss')) / (1 + 0.1 * c(F, 'since')), c(F, 'n') - LAM * c(F, 'miss')) + tie(F))
rows = []
for r in RS:
    F = r['F']; seg = r['seg']; w = r['win']
    ours = r['ours'] == w
    if seg == 'warm':
        m2 = pm(r) == w; a = pa(r); new = a == w; on = a in r['slate']
        n = F[:, fi['n']]; srt = np.sort(n[n > 0])[::-1]
        ceil = w in r['cands'] and n[r['cands'].index(w)] > 0
        rows.append(dict(seg=seg, ours=ours, m2=m2, best=new, on=on, ceil=ceil, nclk=min(int(srt.sum()), 8), npast=min(len(srt), 6),
                         margin=min(int(srt[0] - (srt[1] if len(srt) > 1 else 0)), 5), r1=int(F[:, fi['n_last']].sum() > 0)))
    elif seg == 'new':
        h = hit(r['t']); rows.append(dict(seg=seg, ours=ours, m2=ours, best=h == w, on=h in r['slate'], ceil=True))
    else:
        rows.append(dict(seg=seg, ours=ours, m2=ours, best=ours, on=True, ceil=True))
    rows[-1].update(day=int(r['day']), user=r['user'], half=r['half'], ns=min(len(r['slate']), 6))
X = pd.DataFrame(rows); N = len(X); B = Boot(X.user.values)
for _c in ('ours', 'm2', 'best', 'on', 'ceil'): X[_c] = X[_c].astype(float)
X['ridx3'] = pd.Series([0] * N)
print(f'clicked rows {N}. ours {X.ours.mean() * 100:.2f}; mode2 on warm (others as submitted) {X.m2.mean() * 100:.2f}; '
      f'NEW=top hit + WARM=n-{LAM}*miss + NOPAST=ours: LB {X.best.mean() * 100:.2f}')
for nm, col in (('new policy - ours', 'ours'), ('new policy - mode2', 'm2')):
    pt, se = B.diff(X.best.values, X[col].values, np.ones(N)); h0 = (X.best - X[col])[X.half == 0].mean() * 100; h1 = (X.best - X[col])[X.half == 1].mean() * 100
    print(f'  {nm}: {pt:+.2f} ({se:.2f}) total-score points; user halves {h0:+.2f} / {h1:+.2f}')
print('\nPOINTS-AVAILABLE TABLE (all numbers exact on realised slates; pick off-slate = loss).')
print('share = % of clicked rows; ours/mode2/rule = win %; on = rule pick on slate %; gain = share x (rule - ours) in total-score points;')
print('ceiling = share x (class ceiling - ours), class ceiling = winner is a valid past click of the user (warm).')
print(f'{"segment":>26} {"share":>6} {"ours":>6} {"mode2":>6} {"rule":>6} {"on%":>6} {"gain":>6} {"se":>5} {"ceil%":>6} {"ceiling":>7}')
def seg(name, m):
    m = np.asarray(m); g = X[m]
    if not len(g): return
    pt, se = B.ratio((X.best.values.astype(float) - X.ours.values) * m, np.ones(N))
    print(f'{name:>26} {len(g) / N * 100:6.2f} {g.ours.mean() * 100:6.2f} {g.m2.mean() * 100:6.2f} {g.best.mean() * 100:6.2f} {g.on.mean() * 100:6.1f} {pt:+6.2f} {se:5.2f} '
          f'{g.ceil.mean() * 100:6.1f} {len(g) / N * (g.ceil.mean() - g.ours.mean()) * 100:7.2f}')
seg('ALL', np.ones(N, bool))
for s in ('new', 'nopast', 'warm'): seg(s, X.seg == s)
for k in range(5): seg(f'new, day {k}', (X.seg == 'new') & (X.day == k))
W = X.seg == 'warm'
for k in range(5): seg(f'warm, day {k}', W & (X.day == k))
for k in range(1, 9): seg(f'warm, past clicks {k}{"+" if k == 8 else ""}', W & (X.nclk == k))
for k in range(1, 7): seg(f'warm, distinct clicked {k}{"+" if k == 6 else ""}', W & (X.npast == k))
for k in range(0, 6): seg(f'warm, top-click margin {k}{"+" if k == 5 else ""}', W & (X.margin == k))
for k in (0, 1): seg(f'warm, clicked in round 1={k}', W & (X.r1 == k))
for k in range(1, 7): seg(f'slate size {k}{"+" if k == 6 else ""}', X.ns == k)
