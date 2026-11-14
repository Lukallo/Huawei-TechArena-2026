"""Probe 1: decomposition of realised round-2 score by segment + winner class."""
import sys, pickle
from feat import *
d = load(); R = d['R']; FB = d['FB']; cat = d['cat']; cat1 = d['cat1']
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
IN1 = set(cat1.itemID)
H = Hist(FB)
top_g = [i for i, _ in H.gclk.most_common()]
rank1 = {i: r for r, (i, _) in enumerate(H.gclk1.most_common())}
C = R[R.clicked.notna()].copy()
rows = []
for r in C.itertuples():
    st, ev = H.user(r.user_id)
    t = r.timestamp
    val = {i: s for i, s in st.items() if i in CV and CV[i][0] <= t < CV[i][1]}
    past = {i: s for i, s in val.items() if s['n'] > 0}
    seg = 'new' if not ev else ('nopast' if not past else 'warm')
    mode = max(past, key=lambda i: (past[i]['n'], past[i]['last'])) if past else None
    rec = max(past, key=lambda i: past[i]['last']) if past else None
    srt = sorted((s['n'] for s in past.values()), reverse=True)
    def cls(i):
        if i == mode: return 'mode'
        if i == rec: return 'recent'
        if i in past: return 'otherpast'
        if i in st and st[i]['n'] > 0: return 'past_invalid?'
        if i in st: return 'shown_noclk'
        if i not in H.gshow: return 'neverseen_any'
        rk = rank1.get(i, 99999)
        return 'hit_top2' if rk < 2 else ('hit_top20' if rk < 20 else ('glob_clicked' if H.gclk[i] else 'glob_shown_noclk'))
    w = r.clicked
    rows.append(dict(seg=seg, wcls=cls(w), ocls=cls(r.ours), win=int(r.ours == w), npast=len(past), nclk=sum(srt),
                     margin=(srt[0] - srt[1]) if len(srt) > 1 else (srt[0] if srt else 0), top=srt[0] if srt else 0,
                     r1clk=int(any(s['n1'] > 0 for s in past.values())), anyr1=int(any(e[0] >= R1_0 for e in ev)),
                     nev=len(ev), everclk=int(any(isinstance(e[2], str) for e in ev)),
                     mode=mode, rec=rec, mode_on=int(mode in r.items) if mode else 0, mode_win=int(mode == w) if mode else 0,
                     nslate=len(r.items), day=(t - W0) // DAY, ridx=r.ridx,
                     slate_cls=tuple(cls(i) for i in r.items), w_new=int(w not in IN1), w_from=CV[w][0] > W0, w_to=CV[w][1] < W1))
X = pd.DataFrame(rows, index=C.index); X['user_id'] = C.user_id.values; X['half'] = C.half.values
pickle.dump(X, open(f'{HERE}/p1.pkl', 'wb'))
B = Boot(X.user_id)
N = len(X)
def tab(key, sub=None, name=None):
    Y = X if sub is None else X[sub]
    print(f'\n--- by {name or key}' + ('' if sub is None else f' (subset n={len(Y)})'))
    print(f'{"value":>14} {"share%":>7} {"ourwin%":>8} {"se":>5} {"modeOn%":>8} {"modeWin|on%":>11} {"mode2 LB%":>9} {"lost pts":>8}')
    for v, g in Y.groupby(key if isinstance(key, str) else key[Y.index]):
        m = np.zeros(N); m[X.index.get_indexer(g.index)] = 1
        pt, se = B.ratio(X.win.values * m, m)
        mo = g.mode_on.mean() * 100; mw = g.mode_win.sum() / max(g.mode_on.sum(), 1) * 100
        print(f'{str(v):>14} {len(g) / N * 100:7.2f} {pt:8.2f} {se:5.2f} {mo:8.1f} {mw:11.1f} {g.mode_win.mean() * 100:9.2f} {len(g) / N * (100 - pt):8.2f}')
print('clicked rows', N, 'ours', X.win.mean() * 100)
tab('seg'); tab('day'); tab('ridx'); tab('nslate')
W = X.seg == 'warm'
tab('day', X.seg == 'new', 'day|new'); tab('day', X.seg == 'nopast', 'day|nopast'); tab('day', W, 'day|warm')
tab(X.nclk.clip(upper=8), W, 'n past clicks'); tab(X.npast.clip(upper=6), W, 'n distinct'); tab(X.margin.clip(upper=5), W, 'margin')
tab(X.top.clip(upper=6), W, 'top count'); tab('r1clk', W, 'clicked in r1'); tab(X.ridx // 3, W, 'ridx//3|warm')
tab('everclk', X.seg == 'nopast', 'nopast: ever clicked'); tab('anyr1', X.seg == 'nopast', 'nopast: seen in r1')
tab(X.nev.clip(upper=10), X.seg == 'nopast', 'nopast: n events')
print('\n--- winner class by segment (share of segment winners %) and our offer class')
print((pd.crosstab(X.seg, X.wcls, normalize='index') * 100).round(1).to_string())
print((pd.crosstab(X.seg, X.ocls, normalize='index') * 100).round(1).to_string())
print('\n--- win rate when present, by class and segment (clicked slates)')
for seg, g in X.groupby('seg'):
    pres = collections.Counter(); wins = collections.Counter()
    for sc, wc in zip(g.slate_cls, g.wcls):
        for c in set(sc): pres[c] += 1
        wins[wc] += 1
    print(seg, len(g), {c: (pres[c], round(wins[c] / pres[c] * 100, 1), round(wins[c] / len(g) * 100, 1)) for c in pres})
print('\n--- our win by our offer class')
print(X.groupby(['seg', 'ocls']).win.agg(['size', 'mean']).round(3).to_string())
print('winner new-in-cat', X.groupby('seg')[['w_new', 'w_from', 'w_to']].mean().round(3).to_string())
