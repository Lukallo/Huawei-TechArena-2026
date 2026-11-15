# Estimate the off-slate rows: inserted item wins L_c / (n + 1) of the clicks (L_c = novel-item lift by class, segment table);
# covered rows exact. Realised scale on clicked rows, vs p_r3 and p_r3_alt; user bootstrap + L uncertainty.
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
from replay import R
A = pd.read_pickle('C:/ta/scratch/luffy/app_r2.pkl'); born = A.groupby('user').born.first()
D = 'C:/ta/data/'; W0 = 1736812800
pre = pd.read_parquet(D + 'r2in/feedback_long.parquet', columns=['timestamp', 'itemID', 'clicked'])
last = pre[pre.timestamp >= W0 - 2 * 86400]
cat = pd.read_parquet(D + 'r2in/catalog.parquet').set_index('itemID')
P = pd.DataFrame(index=cat.index).join(last.groupby('itemID').agg(ck=('clicked', 'sum'), ex=('clicked', 'size'))).fillna(0).sort_values(['ck', 'ex'], ascending=False)
rk = dict(zip(P.index, range(len(P))))
segm = R.seg.isin(['seen, never clicked', 'all clicks expired']) & R.user.map(born).eq('game')
S = R[segm & R.clicked].copy()
# lifts (point, se): round-2 game-born no-click segment (optimistic) and round-1 warm (pessimistic)
LIFT = {'r2seg': {'hit5': (1.86, .33), 'pop': (1.26, .11), 'rare': (0.98, .20)},
        'r1warm': {'hit5': (0.77, .02), 'pop': (0.46, .01), 'rare': (0.32, .04)},
        'uniform': {'hit5': (1.0, 0), 'pop': (1.0, 0), 'rare': (1.0, 0)}}
uid = pd.factorize(S.user)[0]; nu = uid.max() + 1
rng = np.random.default_rng(1)
rows = []
for nm in ['rot_top5', 'rot_top20', 'rot_after2', 'rot_after2_top20', 'rot_all']:
    pk = pd.read_pickle(f'C:/ta/scratch/luffy/pk_{nm}.pkl')
    p = S.rowid.map(pk).values
    on = np.array([a in s for a, s in zip(p, S.slate)])
    won = (p == S.click.values).astype(float)
    c = np.array(['hit5' if rk.get(a, 9e9) < 5 else 'pop' if rk.get(a, 9e9) < 50 else 'rare' for a in p])
    for L in LIFT:
        bs = []
        for b in range(300):
            lv = {k: max(0, v[0] + rng.normal() * v[1]) for k, v in LIFT[L].items()}
            est = np.where(on, won, np.array([lv[k] for k in c]) / (S.n_slate.values + 1))
            w = rng.integers(0, nu, nu); cnt = np.bincount(w, minlength=nu)[uid]
            bs.append([(est * cnt).sum() / cnt.sum(), ((est - (S.p_r3.values == S.click.values)) * cnt).sum() / cnt.sum(),
                       ((est - (S.p_r3_alt.values == S.click.values)) * cnt).sum() / cnt.sum()])
        bs = np.array(bs) * 100
        rows.append(dict(rule=nm, lift=L, on=on.mean(), real=bs[:, 0].mean(), d_vs151=bs[:, 1].mean(), se=bs[:, 1].std(), d_vsalt=bs[:, 2].mean(), se_alt=bs[:, 2].std()))
pd.set_option('display.width', 250)
print('clicked segment rows', len(S), 'p_r3 real', 100 * (S.p_r3 == S.click).mean(), 'alt', 100 * (S.p_r3_alt == S.click).mean(), 'mean slate', S.n_slate.mean())
print(pd.DataFrame(rows).round(2).to_string(index=False))
