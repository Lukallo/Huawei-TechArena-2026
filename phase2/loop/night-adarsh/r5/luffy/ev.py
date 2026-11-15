# EV of the rotation rule on round 2, exact where the rule's item was on the realised slate.
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
from replay import R, metrics
D = 'C:/ta/data/'; W0 = 1736812800
pre = pd.read_parquet(D + 'r2in/feedback_long.parquet', columns=['user_id', 'timestamp', 'itemID', 'clicked'])
cat = pd.read_parquet(D + 'r2in/catalog.parquet').set_index('itemID')
A = pd.read_pickle('C:/ta/scratch/luffy/app_r2.pkl')
born = A.groupby('user').born.first()
# popularity known at x_pred time: clicks over the last 2 days of input, tie -> exposures
last = pre[pre.timestamp >= W0 - 2 * 86400]
pop = last.groupby('itemID').agg(ck=('clicked', 'sum'), ex=('clicked', 'size'))
allit = cat.index.to_series()
P = pd.DataFrame(index=cat.index).join(pop).fillna(0).sort_values(['ck', 'ex'], ascending=False)
P['rk'] = np.arange(len(P))
order = P.index.tolist(); rk = P.rk.to_dict()
vf, vt = cat.valid_from.to_dict(), cat.valid_to.to_dict()
seenH = pre.groupby('user_id').itemID.apply(set).to_dict()
segm = R.seg.isin(['seen, never clicked', 'all clicks expired']).values
game = R.user.map(born).eq('game').values
S = R[segm & game].sort_values(['user', 'ts'])
print('segment rows', len(S), 'users', S.user.nunique(), 'clicked', S.clicked.sum(), 'share of all rows %.2f%%' % (100 * len(S) / len(R)))


def rule(maxrk=10 ** 9, skip_first=0, top=None):
    """rotation: row j of the user gets the best-ranked valid item never in the user's input history and not offered by us
    on an earlier row. skip_first: keep #151 (+alt_hits) pick on the first rows. top: only items with rank < top, else keep base."""
    pk = {}
    for u, g in S.groupby('user', sort=False):
        used = set(); seen = seenH.get(u, set())
        for j, (rid, ts, base) in enumerate(zip(g.rowid, g.ts, g.p_r3_alt)):
            if j < skip_first:
                pk[rid] = base; used.add(base); continue
            it = None
            for c in order:
                if rk[c] >= maxrk: break
                if c in seen or c in used: continue
                if vf[c] <= ts < vt[c]: it = c; break
            if it is None: it = base
            pk[rid] = it; used.add(it)
    return pk


base = dict(zip(R.rowid, R.p_r3))
mask = np.zeros(len(R), bool); mask[S.index] = True
Sidx = S.index
out = []
for nm, kw in [('rot_all', {}), ('rot_top5', dict(maxrk=5)), ('rot_top20', dict(maxrk=20)), ('rot_top50', dict(maxrk=50)),
               ('rot_after2', dict(skip_first=2)), ('rot_after2_top20', dict(skip_first=2, maxrk=20))]:
    pk = rule(**kw)
    alt = dict(base); alt.update(pk)
    on = np.array([pk[r] in s for r, s in zip(S.rowid, S.slate)])
    chg = np.array([pk[r] != b for r, b in zip(S.rowid, S.p_r3)])
    rks = np.array([rk.get(pk[r], -1) for r in S.rowid])
    # exact on covered rows; for rows where the pick is off the slate, metrics() scores 0 (lower bound)
    m = metrics(alt, 'p_r3', mask=mask)
    ma = metrics(alt, 'p_r3_alt', mask=mask)
    # covered-only paired official diff
    cov = np.zeros(len(R), bool); cov[Sidx[on]] = True
    mc = metrics(alt, 'p_r3', mask=cov)
    out.append(dict(rule=nm, changed=chg.mean(), on_slate=on.mean(), on_slate_changed=on[chg].mean() if chg.any() else np.nan, med_rank=np.median(rks[chg]) if chg.any() else -1,
                    dOff_LB=m['d_off'], se=m['se_off'], dReal_LB=m['d_real'], vs_alt_LB=ma['d_off'], cov_off=mc['off'], cov_base=mc['off_base'], cov_d=mc['d_off'], cov_se=mc['se_off']))
    pd.to_pickle(pk, f'C:/ta/scratch/luffy/pk_{nm}.pkl')
pd.set_option('display.width', 250)
print(pd.DataFrame(out).round(3).to_string(index=False))
print('base segment official', metrics('p_r3', 'p_r3', mask=mask)['off'], 'alt', metrics('p_r3_alt', 'p_r3', mask=mask))
