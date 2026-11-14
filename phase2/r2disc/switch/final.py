# proposed (no shown-never-clicked targets) vs CURRENT mode 4, paired, user bootstrap
import sys, os, numpy as np, pandas as pd, ev
ALL = ('past_hi', 'past_lo', 'never', 'shown_hi', 'shown_lo'); NEW = ('past_hi', 'past_lo', 'never')
rng = np.random.default_rng(1)
for T in sys.argv[1:]:
    os.chdir('base'); d = ev.load(T); os.chdir('..')
    for dl in [0.05, 0.1, 0.15]:
        a = ev.policy(d, elig=ALL, delta=0.1); b = ev.policy(d, elig=NEW, delta=dl)
        def est(R, cp): 
            c = R.cat_n.map(dict(past=cp, never=.8, shown=.6)).values.astype(float)
            return np.where(R.on_slate_n.values.astype(int) == 1, R.y_n.values.astype(float), c * R.p_n.values.astype(float))
        res = []
        for cp in [0.92, 0.80]:
            J = pd.DataFrame(dict(u=a.user.values, de=est(b, cp) - est(a, cp), dl=b.y_n.values.astype(float) - a.y_n.values.astype(float), n=1.0, h=a.half.values))
            g = J.groupby('u')[['de', 'dl', 'n']].sum().values
            bs = np.array([(lambda s: (s[0] / s[2], s[1] / s[2]))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(300)]).std(0) * 100
            res.append(f'c_past={cp}: dEST {J.de.mean()*100:+.2f} (SE {bs[0]:.2f}; h0 {J.de[J.h==0].mean()*100:+.2f} h1 {J.de[J.h==1].mean()*100:+.2f})  dLB {J.dl.mean()*100:+.2f} (SE {bs[1]:.2f}; h0 {J.dl[J.h==0].mean()*100:+.2f} h1 {J.dl[J.h==1].mean()*100:+.2f})')
        sm = ev.score(b)
        print(f'T{T} NEW d={dl} vs CURRENT d=0.1 | new vs mode2: sw {sm["sw"]:.1f}% dLB {sm["dLB"]:+.2f} dEST {sm["dEST"]:+.2f} ({sm["seEST"]:.2f}) h2h n={sm["h2h_n"]} {sm["h2h"]:+.1f} ({sm["se_h2h"]:.1f}) | ' + ' | '.join(res))
