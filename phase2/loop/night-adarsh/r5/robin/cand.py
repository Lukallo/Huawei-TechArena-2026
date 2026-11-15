# Step 1: candidate pick columns (r3, e36, alt, e36_alt from Robin r3 replay; m0.05 / m0.15 / ratio a0 b6 rebuilt here
# with the #151 _r3_rules logic on warm rows) and off-slate counts of switched rows by segment. Writes C:/ta/scratch/robin/cand.pkl
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
from replay import R
D = 'C:/ta/data/'
fb = pd.read_parquet(D + 'r2in/feedback_long.parquet'); cat = pd.read_parquet(D + 'r2in/catalog.parquet')
vf = dict(zip(cat.itemID, cat.valid_from)); vt = dict(zip(cat.itemID, cat.valid_to))
g = fb.groupby('event_id', sort=False)
E = g.agg(user=('user_id', 'first'), t=('timestamp', 'first'), items=('itemID', tuple))
c = fb[fb.clicked == 1].drop_duplicates('event_id').set_index('event_id').itemID; E['click'] = c.reindex(E.index)
del fb
evu = {}
for u, t, it, cc in zip(E.user, E.t, E['items'], E.click):
    cc = cc if isinstance(cc, str) else None
    ds = list(dict.fromkeys(it));
    if cc is not None and cc not in ds: ds.append(cc)
    evu.setdefault(u, []).append((t, ds, cc))
RULES = {'m0.10': ('md', 0.10), 'm0.05': ('md', 0.05), 'm0.15': ('md', 0.15), 'ratio_a0b6': ('ra', 6.0)}
P = {k: R.p_r3.values.copy() for k in RULES}
rows = {}
for i, (u, t) in enumerate(zip(R.user, R.ts)): rows.setdefault(u, []).append((t, i))
for u, RR in rows.items():
    Ev = evu.get(u)
    if not Ev: continue
    Ev.sort(key=lambda e: e[0]); RR.sort(); cnt = {}; shw = {}; lastc = {}; since = {}; j = 0
    for t, r in RR:
        while j < len(Ev) and Ev[j][0] < t:
            _, ds, cc = Ev[j]
            for ci in ds:
                shw[ci] = shw.get(ci, 0) + 1
                if ci in lastc and ci != cc: since[ci] = since.get(ci, 0) + 1
            if cc is not None: cnt[cc] = cnt.get(cc, 0) + 1; lastc[cc] = j; since[cc] = 0
            j += 1
        for k, (kind, par) in RULES.items():
            best, bs = None, None
            for ci, cn in cnt.items():
                if not (ci in vf and vf[ci] <= t < vt[ci]): continue
                s_ = shw.get(ci, cn)
                if kind == 'ra': sc = ((cn + 0.0) / (s_ + par), cn, lastc[ci])
                else:
                    num = cn - par * (s_ - cn); sc = ((num / (1 + 0.1 * since.get(ci, 0))) if num > 0 else num, lastc[ci])
                if bs is None or sc > bs: best, bs = ci, sc
            if best is not None: P[k][r] = best
warm = R.seg.str.startswith('warm').values
print('check m0.10 == p_r3 on warm rows:', (P['m0.10'][warm] == R.p_r3.values[warm]).mean(), '| all rows', (P['m0.10'] == R.p_r3.values).mean())
C = R[['rowid', 'seg', 'slate', 'click', 'clicked', 'n_slate', 'half', 'event_id', 'user', 'ts', 'p_r2ad', 'p_r3', 'p_e36', 'p_r3_alt', 'p_e36_alt']].copy()
for k in ['m0.05', 'm0.15', 'ratio_a0b6']: C['p_' + k] = P[k]
C.to_pickle('C:/ta/scratch/robin/cand.pkl')
pd.set_option('display.width', 250)
on = lambda col: np.array([p in s for p, s in zip(C[col], C.slate)])
C['on_r3'] = on('p_r3')
out = []
for k in ['p_e36', 'p_r3_alt', 'p_e36_alt', 'p_m0.05', 'p_m0.15', 'p_ratio_a0b6']:
    sw = (C[k] != C.p_r3).values; onk = on(k)
    for sg, m in [('ALL', np.ones(len(C), bool))] + [(s, (C.seg == s).values) for s in C.seg.unique()]:
        mm = sw & m
        if mm.sum() == 0: continue
        out.append(dict(cand=k, seg=sg, switched=int(mm.sum()), new_off=int((mm & ~onk).sum()), old_off=int((mm & ~C.on_r3.values).sum()),
                        new_off_clicked=int((mm & ~onk & C.clicked.values).sum())))
T = pd.DataFrame(out); print(T.to_string(index=False)); T.to_csv('C:/ta/night-adarsh/phase2/loop/night-adarsh/r5/robin/offslate_counts.csv', index=False)
print('p_r3 off-slate rows overall', int((~C.on_r3).sum()), 'by seg', C[~C.on_r3].seg.value_counts().to_dict())
