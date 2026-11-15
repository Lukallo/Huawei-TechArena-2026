"""Round-3 labels analysis kit.

usage: python r3labels.py INPUT_DIR LABELS.csv OURS.csv [CAND.csv ...] [--boot 200]

INPUT_DIR : phase-2-round-N-input (x_pred, feedback_long, catalog, round_config)
LABELS    : long labels  event_id,user_id,timestamp,itemID,clicked  (pooled slates)
OURS.csv  : submitted picks rowid,itemID ;  CAND.csv: candidate picks (name = file stem)
P0 (repeat most recent valid past feedback click) is built internally.

Definitions
  clicked row     : x_pred row whose pooled slate has a click (score proxy is over these)
  win             : policy's pick == clicked item
  WOS             : win rate on clicked rows where the pick is on the slate
  past click      : feedback click on an item in the round catalog; MR = most recent one
  cold user       : no valid past click
  SE              : user bootstrap (Poisson weights);  hA/hB = user halves (hash parity)
"""
import sys, os, json, time, zlib
import numpy as np
import pandas as pd

T0 = time.time()
args = [a for a in sys.argv[1:]]
B = 200
if '--boot' in args:
    i = args.index('--boot'); B = int(args[i + 1]); del args[i:i + 2]
if len(args) < 3:
    print(__doc__); sys.exit(1)
INP, LAB, OURS, CANDS = args[0], args[1], args[2], args[3:]


def rd(stem):
    p = os.path.join(INP, stem + '.parquet')
    return pd.read_parquet(p) if os.path.exists(p) else pd.read_csv(os.path.join(INP, stem + '.csv'))


def pct(a):
    return f'{100 * a:.1f}%'


# ---------------------------------------------------------------- load input
cfg = json.load(open(os.path.join(INP, 'round_config.json')))
W0, W1 = cfg['window']
x = rd('x_pred')[['rowid', 'user_id', 'timestamp']]
x['rowid'] = x['rowid'].astype(str); x['user_id'] = x['user_id'].astype(str)
cat = rd('catalog'); catset = set(cat['itemID'].astype(str))
fb = rd('feedback_long')
fbc = fb[fb['clicked'] == 1][['user_id', 'timestamp', 'itemID']].copy()
fbc['user_id'] = fbc['user_id'].astype(str); fbc['itemID'] = fbc['itemID'].astype(str)
fbc = fbc[fbc['itemID'].isin(catset)]
fbc = fbc.reset_index(drop=True).reset_index().sort_values(['user_id', 'timestamp', 'index'])
mr = fbc.groupby('user_id').tail(1).set_index('user_id')            # most recent valid past click
past_last = fbc.groupby(['user_id', 'itemID'])['timestamp'].max()   # last feedback click per (u,i)
past_cnt = fbc.groupby(['user_id', 'itemID']).size()
fb_pop = fb[fb['clicked'] == 1]['itemID'].astype(str).value_counts()
fb_pop = fb_pop[fb_pop.index.isin(catset)]
POP20 = set(fb_pop.index[:20])

# ---------------------------------------------------------------- load labels
t = time.time()
try:
    L = pd.read_csv(LAB, engine='pyarrow', dtype={'clicked': 'int8'})
except Exception:
    L = pd.read_csv(LAB, dtype={'clicked': 'int8'})
L['user_id'] = L['user_id'].astype(str); L['itemID'] = L['itemID'].astype(str)
n_lab = len(L)
L = L[(L['timestamp'] >= W0) & (L['timestamp'] < W1 + 1)]
dupk = x.duplicated(['user_id', 'timestamp'], keep=False)
xk = x[~dupk]
ev = L[['event_id', 'user_id', 'timestamp']].drop_duplicates('event_id')
ev = ev.merge(xk, on=['user_id', 'timestamp'], how='inner')
ev = ev.drop_duplicates('rowid')
L = L.merge(ev[['event_id', 'rowid']], on='event_id', how='inner')
L = L.drop_duplicates(['rowid', 'itemID'])  # pooled slate = distinct items
print(f'[load] labels {n_lab} lines, {len(ev)} events joined to x_pred ({pct(len(ev) / len(x))} of {len(x)} rows;'
      f' {int(dupk.sum())} dup-key rows skipped) in {time.time() - t:.0f}s')

# ---------------------------------------------------------------- row table
R = ev[['rowid', 'user_id', 'timestamp']].copy()
g = L.groupby('rowid')
R = R.set_index('rowid')
R['size'] = g.size()
clk = L[L['clicked'] == 1].drop_duplicates('rowid').set_index('rowid')['itemID']
R['win_item'] = clk
R['clicked'] = R['win_item'].notna()
R['mr'] = R['user_id'].map(mr['itemID'])
R['mr_ts'] = R['user_id'].map(mr['timestamp'])
R['cold'] = R['mr'].isna()
ucodes, uinv = np.unique(R['user_id'].values, return_inverse=True)
R['u'] = uinv
U = len(ucodes)
half = np.array([zlib.crc32(s.encode()) & 1 for s in ucodes])
R['day'] = ((R['timestamp'] - W0) // 86400).astype(int)
R = R.reset_index()
slate = set(zip(L['rowid'].values, L['itemID'].values))

rng = np.random.default_rng(0)
BW = rng.poisson(1.0, size=(B, U)).astype(np.float32)


def ratio(num, den, mask=None):
    """num/den per row (den 0/1); returns 'p (se) [hA hB] n'."""
    num = np.asarray(num, float); den = np.asarray(den, float)
    if mask is not None:
        den = den * mask
    num = num * (den > 0)
    nu = np.bincount(R['u'].values, num, U); du = np.bincount(R['u'].values, den, U)
    if du.sum() == 0:
        return 'n=0'
    p = nu.sum() / du.sum()
    bs = (BW @ nu) / np.maximum(BW @ du, 1e-9)
    h = [nu[half == k].sum() / max(du[half == k].sum(), 1e-9) for k in (0, 1)]
    return f'{p:.4f} ({bs.std():.4f}) [{h[0]:.4f} {h[1]:.4f}] n={int(du.sum())}'


def mean_diff(d, m):
    """mean of d over mask m, user bootstrap."""
    return ratio(np.where(m, d, 0.0), m.astype(float))


# ---------------------------------------------------------------- policies
pols = {}


def load_pol(path):
    p = pd.read_csv(path, dtype=str)
    return R['rowid'].map(p.set_index('rowid')['itemID'])


pols['OURS'] = load_pol(OURS)
pols['P0'] = R['mr']
for c in CANDS:
    pols[os.path.splitext(os.path.basename(c))[0]] = load_pol(c)
rid = R['rowid'].values
C = R['clicked'].values
ON, WIN = {}, {}
for k, s in pols.items():
    v = s.values
    ON[k] = np.array([isinstance(i, str) and (r, i) in slate for r, i in zip(rid, v)])
    WIN[k] = (v == R['win_item'].values) & C

print(f'\n== 1. SCORE  (rows {len(R)}, clicked rows {C.sum()} = {pct(C.mean())})   value (bootSE) [halfA halfB] n')
print(f'OURS realised (share of clicked rows won): {ratio(WIN["OURS"], C)}')
print(f'OURS on-slate share: all rows {pct(ON["OURS"].mean())}, clicked rows {pct(ON["OURS"][C].mean())}')
for k in pols:
    if k == 'OURS':
        continue
    has = pols[k].notna().values
    print(f'{k:8s} has-pick {pct(has.mean())} | on-slate (clicked rows) {pct(ON[k][C].mean())} | '
          f'WOS {ratio(WIN[k], ON[k] & C)} | agree-with-OURS {pct((pols[k].values == pols["OURS"].values).mean())}')

# ---------------------------------------------------------------- 2. rivals
print('\n== 2. RIVAL STRUCTURE')
sz = R['size'].value_counts(normalize=True).sort_index()
print('slate size: mean %.2f | ' % R['size'].mean() + ' '.join(f'{int(k)}:{100 * v:.1f}' for k, v in sz.items()))
w = ~R['cold'].values
print(f'MR past click on slate (warm rows): {pct(ON["P0"][w].mean())}; warm clicked rows won by MR: {ratio(WIN["P0"], C & w)}')
top = fb_pop.index[0]
ontop = np.array([(r, top) in slate for r in rid])
wtop = (R['win_item'].values == top) & C
print(f'most-clicked feedback item {top[:12]} ({fb_pop.iloc[0]} fb clicks): on {pct(ontop.mean())} of slates, '
      f'WOS {ratio(wtop, ontop & C)}')
ic = L['itemID'].value_counts()
tot = ic.sum()
print(f'offer concentration: {len(ic)} distinct items; top1 {pct(ic.iloc[:1].sum() / tot)} top5 {pct(ic.iloc[:5].sum() / tot)} '
      f'top20 {pct(ic.iloc[:20].sum() / tot)} top100 {pct(ic.iloc[:100].sum() / tot)} of slate entries')
cr = set(R.loc[R['cold'], 'rowid'])
if cr:
    Lc = L[L['rowid'].isin(cr)]
    ncr = len(cr)
    cc = Lc['itemID'].value_counts().head(8)
    wc = Lc[Lc['clicked'] == 1]['itemID'].value_counts()
    nclk = R.loc[R['cold'], 'clicked'].sum()
    print(f'cold rows {ncr} ({pct(ncr / len(R))}), slate mean {R.loc[R["cold"], "size"].mean():.2f}, click rate {pct(nclk / ncr)}; top items on cold slates (share of cold slates / share of cold clicks / fb-pop rank):')
    rank = {it: i + 1 for i, it in enumerate(fb_pop.index)}
    for it, n in cc.items():
        print(f'   {it[:14]} {pct(n / ncr):>6} {pct(wc.get(it, 0) / max(nclk, 1)):>6}  rank {rank.get(it, "-")}')

# ---------------------------------------------------------------- 3. dynamics
print('\n== 3. USER DYNAMICS IN THE GAME')
E = L.merge(R[['rowid', 'clicked']].rename(columns={'clicked': 'rowclk'}), on='rowid')
E = E.sort_values(['user_id', 'itemID', 'timestamp', 'rowid']).reset_index(drop=True)
gk = E.groupby(['user_id', 'itemID'], sort=False)
E['seg'] = gk['clicked'].cumsum() - E['clicked']            # in-round clicks of this item before
E['k'] = E.groupby(['user_id', 'itemID', 'seg'], sort=False).cumcount()  # unclicked exposures since last click
pk = pd.MultiIndex.from_arrays([E['user_id'], E['itemID']])
E['past'] = pk.isin(past_last.index)
E['plast'] = past_last.reindex(pk).values
E['is_mr'] = E['itemID'].values == E['user_id'].map(mr['itemID']).values
# lock-in
Ck = E[E['clicked'] == 1]
rep = (Ck['seg'] > 0)
uc = Ck.groupby('user_id').cumcount() > 0                    # user has an earlier in-round click
Ck2 = Ck.sort_values(['user_id', 'timestamp'])
first_any = Ck2.groupby('user_id').cumcount().reindex(Ck.index) > 0
print(f'lock-in: {pct(rep.mean())} of clicks repeat an earlier in-round click of same item '
      f'({pct(rep[first_any].mean())} among clicks with an earlier in-round click); '
      f'{pct((Ck["past"] & ~rep).mean())} are a first in-round click of a past-feedback item')
# wear-out
pr = E[(E['seg'] > 0) | E['past']]
pr = pr[pr['rowclk']]
kb = pr['k'].clip(upper=6)
tab = pr.groupby(kb)['clicked'].agg(['mean', 'size'])
print('re-click | on slate, row clicked, item previously clicked (fb or in-round), by k unclicked in-round exposures since last click:')
print('   ' + '  '.join(f'k={int(k)}{"+" if k == 6 else ""}:{v["mean"]:.3f}(n{int(v["size"])})' for k, v in tab.iterrows()))
for nm, sub in (('in-round-clicked', pr[pr['seg'] > 0]), ('fb-only (no in-round click yet)', pr[pr['seg'] == 0])):
    tb = sub.groupby(sub['k'].clip(upper=6))['clicked'].agg(['mean', 'size'])
    print(f'   {nm}: ' + ' '.join(f'{int(k)}:{v["mean"]:.3f}' for k, v in tb.iterrows()))
# hours since last feedback click
bins = [0, 6, 12, 24, 36, 48, 72, 96, 1e9]
lab = ['<6', '6-12', '12-24', '24-36', '36-48', '48-72', '72-96', '96+']
q = E[E['is_mr'] & E['rowclk'] & (E['seg'] == 0)].copy()
q['h'] = pd.cut((q['timestamp'] - q['user_id'].map(mr['timestamp'])) / 3600, bins, labels=lab, right=False)
tb = q.groupby('h', observed=False)['clicked'].agg(['mean', 'size'])
print('MR item re-click | on slate, row clicked, no in-round click of it yet, by hours since last fb click:')
print('   ' + '  '.join(f'{h}:{v["mean"]:.3f}(n{int(v["size"])})' for h, v in tb.iterrows()))
q = q[q['k'] == 0]
tb = q.groupby('h', observed=False)['clicked'].agg(['mean', 'size'])
print('   same, first exposure only (k=0): ' + '  '.join(f'{h}:{v["mean"]:.3f}' for h, v in tb.iterrows()))
q = E[E['past'] & E['rowclk'] & (E['seg'] == 0)].copy()
q['h'] = pd.cut((q['timestamp'] - q['plast']) / 3600, bins, labels=lab, right=False)
tb = q.groupby('h', observed=False)['clicked'].agg(['mean', 'size'])
print('   any past item, by hours since ITS last fb click: ' + '  '.join(f'{h}:{v["mean"]:.3f}' for h, v in tb.iterrows()))

# ---------------------------------------------------------------- 4. who won
print('\n== 4. WHICH ITEM WON (clicked rows)')
Wn = Ck[['rowid', 'itemID', 'seg', 'past', 'is_mr']].set_index('rowid').reindex(R.loc[R['clicked'], 'rowid'])
cls = np.select([Wn['is_mr'], Wn['past'], Wn['seg'] > 0, Wn['itemID'].isin(POP20)],
                ['MR past click', 'other past click', 'in-round re-click (not fb)', 'fb-pop top20'], 'other')
cold_w = R.set_index('rowid').loc[Wn.index, 'cold'].values
ct = pd.crosstab(pd.Series(cls, name='winner'), pd.Series(np.where(cold_w, 'cold', 'warm'), name='% of clicked rows'), normalize='columns')
ct['all'] = pd.Series(cls, name='winner').value_counts(normalize=True)
print((100 * ct).round(1).to_string())
print(f'winner is OURS pick: {pct(WIN["OURS"][C].mean())}; winner on-slate size mean {R.loc[R["clicked"], "size"].mean():.2f}')

# ---------------------------------------------------------------- 5. round-4 choice
print('\n== 5. ROUND-4 CHOICE  WOS = win | pick on slate & row clicked;  floor = wins / all clicked rows (off-slate=0)')
for k in pols:
    print(f'{k:8s} WOS {ratio(WIN[k], ON[k] & C)} | floor {ratio(WIN[k], C)}')
    print(f'{"":8s} warm WOS {ratio(WIN[k], ON[k] & C & w)} | cold WOS {ratio(WIN[k], ON[k] & C & ~w)}')
    print(f'{"":8s} by day WOS ' + ' '.join(
        f'd{d}:{WIN[k][ON[k] & C & (R["day"].values == d)].mean():.3f}' for d in sorted(R['day'].unique())))
print('head-to-head on clicked rows where BOTH picks on slate and DIFFER: mean(winA - winB) (SE) [halves] n')
names = list(pols)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        m = ON[a] & ON[b] & C & (pols[a].values != pols[b].values)
        d = WIN[a].astype(float) - WIN[b].astype(float)
        print(f'   {a} - {b}: {mean_diff(d, m)}   (both-on-slate share of clicked rows {pct((ON[a] & ON[b] & C).sum() / C.sum())})')
print(f'\n[done] {time.time() - T0:.0f}s')
