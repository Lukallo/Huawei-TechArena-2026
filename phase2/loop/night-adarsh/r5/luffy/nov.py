# Luffy r5: novelty pull by item class. Usage: python nov.py 2|1  -> C:/ta/scratch/luffy/app_r{N}.pkl (one row per slate item appearance)
import sys, numpy as np, pandas as pd
RND = int(sys.argv[1]); OUT = 'C:/ta/scratch/luffy/'
D = 'C:/ta/data/'
if RND == 2:
    W = (1736812800, 1737244800); pre = pd.read_parquet(D + 'r2in/feedback_long.parquet'); lab = pd.read_csv(D + 'r2lab/phase-2-round-2-labels.csv.gz')
    cat = pd.read_parquet(D + 'r2in/catalog.parquet'); x = pd.read_parquet(D + 'r2in/x_pred.parquet')
else:
    W = (1736380800, 1736812800); pre = pd.read_parquet(D + 'r1in/feedback_long.parquet'); lab = pd.read_csv(D + 'r1lab/phase-2-round-1-labels.csv.gz')
    cat = pd.read_parquet(D + 'r1in/catalog.parquet'); x = pd.read_parquet(D + 'r1in/x_pred.parquet')
GAME0 = 1736380800  # round-1 start: user "born in the game" if first event >= this
lab = lab[(lab.timestamp >= W[0]) & (lab.timestamp < W[1])]
pre = pre[pre.timestamp < W[0]]
allev = pd.concat([pre.assign(inr=0), lab.assign(inr=1)], ignore_index=True)
allev['day'] = (allev.timestamp - W[0]) // 86400          # negative for history
# item class by day: clicks and exposures over the previous 2 days (pooled, all users)
st = allev.groupby(['day', 'itemID']).agg(ck=('clicked', 'sum'), ex=('clicked', 'size')).reset_index()
cls = {}
for d in range(5):
    s = st[(st.day >= d - 2) & (st.day < d)].groupby('itemID')[['ck', 'ex']].sum()
    s = s.sort_values('ck', ascending=False); s['rk'] = np.arange(len(s))
    cls[d] = s
# user facts from history (input feedback only = knowable at x_pred time)
first = allev.groupby('user_id').timestamp.min()
vf = cat.set_index('itemID').valid_from; vt = cat.set_index('itemID').valid_to
hist = pre.groupby('user_id')
hclk = pre[pre.clicked == 1].groupby('user_id').itemID.apply(list).to_dict()
# true exposure walk
allev = allev.sort_values(['user_id', 'timestamp', 'event_id'])
rows = []
xkey = set(zip(x.user_id, x.timestamp))
for u, g in allev.groupby('user_id', sort=False):
    seen = set(); nseen = {}
    for (eid, ts, inr), e in g.groupby(['event_id', 'timestamp', 'inr'], sort=False):
        items = e.itemID.tolist(); cks = e.clicked.tolist()
        if inr == 1 and (u, ts) in xkey:
            d = int((ts - W[0]) // 86400); hasck = int(max(cks))
            for it, c in zip(items, cks):
                s = cls[d]
                rk = int(s.rk[it]) if it in s.index else 10 ** 6
                ex = int(s.ex[it]) if it in s.index else 0
                rows.append((u, eid, ts, d, it, int(c), hasck, len(items), it not in seen, nseen.get(it, 0), rk, ex))
        for it in items:
            seen.add(it); nseen[it] = nseen.get(it, 0) + 1
A = pd.DataFrame(rows, columns=['user', 'event_id', 'ts', 'day', 'item', 'won', 'hasck', 'n', 'novel', 'nprev', 'rk', 'ex2'])
# segments (knowable at x_pred time)
ts0 = W[0]
def validclick(u):
    return any(vf.get(i, 0) <= ts0 and ts0 < vt.get(i, 0) for i in hclk.get(u, []))
users = A.user.unique()
hasH = set(pre.user_id.unique())
segu = {}
for u in users:
    if u not in hasH: segu[u] = 'new'
    elif u in hclk and any(vf.get(i, -1) <= ts0 < vt.get(i, -1) for i in hclk[u]): segu[u] = 'warm'
    else: segu[u] = 'noclick'
A['useg'] = A.user.map(segu)
A['born'] = A.user.map(lambda u: 'game' if first.get(u, 0) >= GAME0 and u in hasH else 'pre')
A['ucls'] = np.select([A.rk < 5, A.rk < 50, A.ex2 > 0], ['hit5', 'pop6_50', 'rare'], 'unseen_item')
A.to_pickle(OUT + f'app_r{RND}.pkl')
print(len(A), A.useg.value_counts().to_dict(), A[A.useg == 'noclick'].born.value_counts().to_dict())
