import pandas as pd, numpy as np
O = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r2/luffy/'
pd.set_option('display.width', 250)
for Td in [2.0, 3.0, 4.0]:
    d = pd.read_pickle(O + f'cf_T{Td}.pkl')
    d['w_r3'] = d.r3 == d.click; d['w_fav'] = d.fav == d.click; d['w_ru'] = d.ru == d.click; d['w_mr'] = d.mr == d.click
    d['on_fav'] = [f in s for f, s in zip(d.fav, d.slate)]; d['on_ru'] = [f in s for f, s in zip(d.ru, d.slate)]
    print(f'== T={Td} n={len(d)} LB r3 {d.w_r3.mean()*100:.1f} fav {d.w_fav.mean()*100:.1f} ru {d.w_ru.mean()*100:.1f} mr {d.w_mr.mean()*100:.1f}  mr!=fav {np.mean(d.mr!=d.fav)*100:.1f}%')
    d['marg'] = d.c1 - d.c2; d['ratio'] = d.c2 / d.c1
    cuts = dict(marg=[0, 1, 2, 4, 99], ratio=[-.01, 0, .34, .5, .67, 1], c1=[1, 2, 3, 5, 9, 999], nd=[0, 1, 2, 3, 5, 999],
                share=[0, .3, .5, .7, .99, 1], k_since=[-1, 0, 1, 2, 4, 999], age_fav=[0, 1, 2, 4, 7, 30, 999],
                skips_fav=[-1, 0, 1, 2, 4, 999], fav_l5=[-1, 0, 1, 2, 3, 5], solo_fav=[-.01, 0, .5, .99, 1],
                r1c_fav=[-1, 0, 1, 3, 999], ctr_fav=[0, .3, .5, .7, .9, 1], trend=[-9, -.5, -.1, .1, .5, 9], ent=[-1, 0, .5, 1, 1.5, 9])
    d['trend'] = np.log(d.g_l / d.g_e)
    for k, b in cuts.items():
        g = d.groupby(pd.cut(d[k], b), observed=True).agg(n=('w_r3', 'size'), r3=('w_r3', 'mean'), fav=('w_fav', 'mean'), ru=('w_ru', 'mean'),
                                                       mr=('w_mr', 'mean'), onfav=('on_fav', 'mean'), onru=('on_ru', 'mean'))
        g.iloc[:, 1:] *= 100; print(k); print(g.round(1).to_string())
