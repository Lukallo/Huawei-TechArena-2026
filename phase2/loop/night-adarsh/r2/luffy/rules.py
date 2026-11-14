# Paired dLB vs round-3 policy (Robin's boot, user bootstrap 300) for the most plausible "fragile favourite" switch rules,
# applied only on clear-favourite rows, with a shuffled-segment control (same switch on a random same-size subset of cf rows).
import sys, numpy as np, pandas as pd
sys.argv = ['x']; H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'; O = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r2/luffy/'
B = 300
def boot(users, x, seed=0):
    rng = np.random.default_rng(seed); g = pd.DataFrame(dict(u=users, x=x)).groupby('u').x.agg(['sum', 'size']).values
    return np.std([(lambda s: s[0] / s[1])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]) * 100
RULES = [
 ('A ru | marg=1 & ru newer & fav skipped>=1', lambda d: (d.c1 - d.c2 == 1) & (d.ru_more_recent == 1) & (d.skips_fav >= 1), 'ru'),
 ('B ru | ratio>0.67 & ru newer', lambda d: (d.c2 / d.c1 > 0.67) & (d.ru_more_recent == 1), 'ru'),
 ('C mr | k_since>=2 & skips_fav>=2', lambda d: (d.k_since >= 2) & (d.skips_fav >= 2), 'mr'),
 ('D mr | fav_l5<=1 & mr_l5>=2', lambda d: (d.fav_l5 <= 1) & (d.mr_l5 >= 2), 'mr'),
 ('E ru | c1=2 & share<=0.3 & ru newer', lambda d: (d.c1 == 2) & (d.c1 / d.tot <= 0.3) & (d.ru_more_recent == 1), 'ru'),
 ('F ru | fav trend<-0.5 & marg=1 & ru newer', lambda d: (np.log(d.g_l / d.g_e) < -0.5) & (d.c1 - d.c2 == 1) & (d.ru_more_recent == 1), 'ru'),
 ('G ru | solo_fav=1 & marg=1', lambda d: (d.solo_fav >= 0.99) & (d.c1 - d.c2 == 1), 'ru'),
]
out = []
for Td in [2.0, 3.0, 4.0]:
    w = pd.read_pickle(H + f'rows_T{Td}.pkl'); w = w[w.anc.notna()].reset_index(drop=True)
    cf = pd.read_pickle(O + f'cf_T{Td}.pkl').set_index('rowid')
    base = (w.r3 == w.click).values.astype(float); U = w.u.values
    for name, f, alt in RULES:
        m = f(cf) & cf[alt].notna(); sw = cf.loc[m, alt]
        new = w.rowid.map(sw).fillna(w.r3); wn = (new == w.click).values.astype(float)
        on_n = np.array([i in s for i, s in zip(new, w.slate)]); on_b = np.array([i in s for i, s in zip(w.r3, w.slate)])
        diff = new.values != w.r3.values; both = diff & on_n & on_b
        h2h = (wn[both].mean() - base[both].mean()) * 100 if both.sum() else 0
        # shuffled control: same alt switch on a random same-size subset of cf rows (where alt exists)
        rng = np.random.default_rng(7); ctl = []
        pool = cf.index[cf[alt].notna()].values
        for s in range(20):
            pick = rng.choice(pool, m.sum(), replace=False); swc = cf.loc[pick, alt]
            nc = w.rowid.map(swc).fillna(w.r3); ctl.append(((nc == w.click).values.astype(float) - base).mean() * 100)
        out.append(dict(T=Td, rule=name, changed=int(diff.sum()), dLB=(wn - base).mean() * 100, SE=boot(U, wn - base),
                        LB=wn.mean() * 100, onslate=on_n.mean() * 100, h2h_n=int(both.sum()), h2h=h2h, ctl=np.mean(ctl),
                        sub_fav=(cf.loc[m, 'fav'] == cf.loc[m, 'click']).mean() * 100, sub_alt=(sw == cf.loc[m, 'click']).mean() * 100))
r = pd.DataFrame(out); pd.set_option('display.width', 250); print(r.round(2).to_string(index=False)); r.to_csv(O + 'rules.csv', index=False)
