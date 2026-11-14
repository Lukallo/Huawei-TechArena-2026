# Where do clear-favourite users click when not the favourite?  + small tree search for subsets where alt beats fav
import pandas as pd, numpy as np, collections
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'; O = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r2/luffy/'
R0 = 1736380800; DAY = 86400
ev = pd.read_pickle(H + 'ev.pkl')
for Td in [2.0, 3.0, 4.0]:
    T = R0 + int(Td * DAY)
    d = pd.read_pickle(O + f'cf_T{Td}.pkl')
    hist = {}
    for u in set(d.u):
        cl = collections.Counter(); sh = collections.Counter()
        for e in ev[u]:
            if e[0] >= T: break
            for it in e[1]: sh[it] += 1
            if e[2]: cl[e[2]] += 1
        hist[u] = (cl, sh)
    cat = []
    for r in d.itertuples():
        cl, sh = hist[r.u]
        if r.click == r.fav: c = 'fav'
        elif r.click == r.ru: c = 'runnerup'
        elif cl[r.click] > 0: c = 'other_past_click'
        elif sh[r.click] > 0: c = 'shown_never_clicked'
        else: c = 'never_seen'
        cat.append(c)
    d['dest'] = cat; d['favon'] = [f in s for f, s in zip(d.fav, d.slate)]
    print(f'T={Td} n={len(d)}', (d.dest.value_counts(normalize=True) * 100).round(1).to_dict())
    print('   fav on slate only:', (d[d.favon].dest.value_counts(normalize=True) * 100).round(1).to_dict())
    d.to_pickle(O + f'cf_T{Td}.pkl')
