# Fatigue probe: state frozen at round-1 start (like round 2 will be). For each clicked round-1 row: the user's
# pre-round most-clicked item A (tie -> recent) and most-recent item; win rate when on slate vs (a) row ordinal in the
# round, (b) number of in-round prior exposures of that item, (c) in-round prior clicks on it.
import numpy as np, pandas as pd, collections
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
ev = pd.read_pickle(S + 'r2policy/ev.pkl'); R0 = 1736380800
rows = []
for u, E in ev.items():
    cnt = collections.Counter(); last = {}
    for e in E:
        if e[0] >= R0: break
        if e[2]: cnt[e[2]] += 1; last[e[2]] = e[0]
    if not cnt: continue
    A = max(cnt, key=lambda i: (cnt[i], last[i])); Rc = max(last, key=last.get)
    exp = collections.Counter(); clk = collections.Counter(); k = 0; lastin = None
    for e in E:
        if e[0] < R0 or not e[3]: continue
        k += 1; sl = set(e[1])
        if e[2] is not None:
            for nm, it in (('mc', A), ('rec', Rc)):
                if it in sl:
                    rows.append((u, nm, k, exp[it], clk[it], exp[it] - clk[it], int(e[2] == it), cnt[it], len(sl), int(lastin == it), int(lastin is not None and lastin != it), (e[0] - R0) / 86400))
        for it in sl: exp[it] += 1
        if e[2]: clk[e[2]] += 1; lastin = e[2]
d = pd.DataFrame(rows, columns=['u', 'which', 'ord', 'nexp', 'nclk_in', 'nlost_in', 'y', 'pre', 'size', 'last_is', 'last_other', 'day'])
pd.set_option('display.width', 220)
for w in ['mc', 'rec']:
    x = d[d.which == w]
    print('==', w, 'n', len(x), 'win', x.y.mean().round(3))
    print(' by row ordinal :', ' '.join(f'{k}:{g.y.mean():.2f}({len(g)})' for k, g in x.groupby(pd.cut(x.ord, [0, 1, 2, 3, 5, 8, 11, 15]), observed=True)))
    print(' by in-round exposures:', ' '.join(f'{k}:{g.y.mean():.2f}({len(g)})' for k, g in x.groupby(pd.cut(x.nexp, [-1, 0, 1, 2, 4, 7, 15]), observed=True)))
    print(' by in-round NON-clicked exposures (shown, other item or nothing clicked):', ' '.join(f'{k}:{g.y.mean():.2f}({len(g)})' for k, g in x.groupby(x.nlost_in.clip(upper=5))))
    print(' by in-round clicks on it:', ' '.join(f'{k}:{g.y.mean():.2f}({len(g)})' for k, g in x.groupby(x.nclk_in.clip(upper=4))))
    print(' last in-round click: none %.3f | was this item %.3f | was another item %.3f' % (x.y[(x.last_is == 0) & (x.last_other == 0)].mean(), x.y[x.last_is == 1].mean(), x.y[x.last_other == 1].mean()))
    # fixed exposures>=3: split by whether they clicked it in-round
    z = x[x.nexp >= 3]
    print(' exposures>=3: never clicked in-round %.3f (n=%d) | clicked in-round %.3f (n=%d)' % (z.y[z.nclk_in == 0].mean(), (z.nclk_in == 0).sum(), z.y[z.nclk_in > 0].mean(), (z.nclk_in > 0).sum()))
    # within-user: slope of y on ordinal with user fixed effects
    xm = x.assign(yc=x.y - x.groupby('u').y.transform('mean'), oc=x.ord - x.groupby('u').ord.transform('mean'))
    print(' within-user slope of win on row ordinal: %.4f per row' % ((xm.yc * xm.oc).sum() / (xm.oc ** 2).sum()))
