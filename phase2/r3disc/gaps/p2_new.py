"""Probe 2a: new-user slates, item level (ids anonymised to rank labels)."""
import pickle
from feat import *
d = load(); R = d['R']; FB = d['FB']; cat = d['cat']; cat1 = d['cat1']
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
H = Hist(FB); X = pickle.load(open(f'{HERE}/p1.pkl', 'rb'))
rank1 = {i: r for r, (i, _) in enumerate(H.gclk1.most_common())}
rankc = {i: r for r, (i, _) in enumerate(H.cold_clk.most_common())}
C = R.loc[X.index]
for seg in ['new', 'nopast']:
    S = C[(X.seg == seg).values]
    pres = collections.Counter(); wins = collections.Counter(); our = collections.Counter(); ourw = collections.Counter()
    byday = collections.defaultdict(lambda: [collections.Counter(), collections.Counter()])
    for r in S.itertuples():
        dd = (r.timestamp - W0) // DAY
        for i in r.items: pres[i] += 1; byday[i][0][dd] += 1
        wins[r.clicked] += 1; byday[r.clicked][1][dd] += 1
        our[r.ours] += 1; ourw[r.ours] += r.ours == r.clicked
    print(f'\n=== {seg}: {len(S)} clicked slates, mean slate {S["items"].map(len).mean():.2f}, distinct items on slates {len(pres)}, distinct winners {len(wins)}')
    print(f'{"r1rank":>6} {"coldrk":>6} {"r1clk":>6} {"r1show":>6} {"vfrom_d":>7} {"vto_d":>6} {"pres":>5} {"wins":>5} {"win|p%":>6} {"ours":>5} {"ourw%":>6}  win|pres by day')
    for i, p in pres.most_common(30):
        vf, vt = CV[i]
        bd = ' '.join(f'{byday[i][1][k] / byday[i][0][k] * 100:3.0f}/{byday[i][0][k]:<4}' if byday[i][0][k] else '   -    ' for k in range(5))
        print(f'{rank1.get(i, -1):6d} {rankc.get(i, -1):6d} {H.gclk1[i]:6d} {H.gshow1[i]:6d} {(vf - W0) / DAY:7.2f} {(vt - W0) / DAY:6.2f} {p:5d} {wins[i]:5d} {wins[i] / p * 100:6.1f} {our[i]:5d} {ourw[i] / max(our[i], 1) * 100:6.1f}  {bd}')
    tot = sum(wins.values()); cum = 0
    print('winners concentration:', [(k, round(sum(v for _, v in wins.most_common(k)) / tot * 100, 1)) for k in (1, 2, 3, 5, 10, 20, 50)])
    # winners outside top-20 presence: characteristics
    top = {i for i, _ in pres.most_common(30)}
    o = [i for i in wins if i not in top]
    print('other winners:', len(o), 'wins', sum(wins[i] for i in o), 'mean r1 rank', np.mean([rank1.get(i, 9999) for i in o]),
          'never shown before', sum(wins[i] for i in o if i not in H.gshow), 'expiring', sum(wins[i] for i in o if CV[i][1] < W1),
          'arriving', sum(wins[i] for i in o if CV[i][0] > W0))
