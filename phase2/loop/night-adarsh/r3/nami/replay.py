# Nami r3: exact replay on round-2 labels for KNOWN users with NO valid past click (seen-never-clicked + all-expired).
# Base = what the PR #151 build offers these rows: lane A (mode 2 / missdecay / new_user_item do not touch them).
# Lane A model is not available locally -> base = our round-2 lane A output r2riv (same model, same input; mode 4 rival
# only touches warm rows). r2ad (submitted) = r2riv + alt_hits-like swaps on some of these rows; reported too.
# Score: realised, our pick == the click on clicked rows (an item not on the realised slate scores 0).
# usage: python replay.py
import gzip, json, hashlib, collections, numpy as np, pandas as pd
O = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/nami/'
DAY = 86400; B = 400
W0, W1 = json.load(open('C:/ta/data/r2in/round_config.json'))['window']
fb = [json.loads(l) for l in gzip.open('C:/ta/data/r2in/feedback.jsonl.gz', 'rt')]
cat = pd.read_parquet('C:/ta/data/r2in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))
x = pd.read_parquet('C:/ta/data/r2in/x_pred.parquet', columns=['rowid', 'user_id', 'timestamp'])
lab = pd.read_csv('C:/ta/data/r2lab/phase-2-round-2-labels.csv.gz')
lab = lab[(lab.timestamp >= W0) & (lab.timestamp < W1)]
sl = lab.groupby('event_id').agg(user_id=('user_id', 'first'), timestamp=('timestamp', 'first'), slate=('itemID', frozenset))
ck = lab[lab.clicked == 1].groupby('event_id').itemID.first().rename('click')
sl = sl.join(ck).reset_index().merge(x, on=['user_id', 'timestamp'], how='inner')
print('x_pred rows matched', len(sl), 'clicked', sl.click.notna().sum())
offs = {n: pd.read_csv(f'C:/ta/data/r2ours/r2_ours_submitted_model_{n}.csv').set_index('rowid').itemID for n in ['r2riv', 'r2ad']}

# ---- history features (r2in feedback only = known at x_pred time)
clk = collections.defaultdict(list); nh = collections.Counter(); shownA = collections.defaultdict(collections.Counter)
pop1 = collections.Counter(); pop5 = collections.Counter(); popA = collections.Counter(); sh1 = collections.Counter()
item_users = collections.defaultdict(set)
tmax = max(e['timestamp'] for e in fb)
for e in fb:
    u, ts = e['user_id'], e['timestamp']; nh[u] += 1
    for i in e.get('displayed_items') or []:
        shownA[u][i] += 1
        if ts >= tmax - DAY: sh1[i] += 1
    c = e.get('clicked_item')
    if c:
        clk[u].append((c, ts)); popA[c] += 1; item_users[c].add(u)
        if ts >= tmax - DAY: pop1[c] += 1
        if ts >= tmax - 5 * DAY: pop5[c] += 1
top = lambda C, k=300: [i for i, _ in C.most_common(k)]
gl = list(dict.fromkeys(top(popA) + top(pop1) + top(pop5) + top(sh1)))
succ_cache = {}
def succ(e):
    if e not in succ_cache:
        cnt = collections.Counter()
        for v in item_users[e]:
            last = max(t for i, t in clk[v] if i == e)
            for i, t in clk[v]:
                if t > last and i != e: cnt[i] += 1
        succ_cache[e] = cnt
    return succ_cache[e]
co_cache = {}
def co(u):
    if u not in co_cache:
        cnt = collections.Counter(); w = collections.Counter(i for i, _ in clk[u])
        for e in w:
            for v in item_users[e]:
                if v != u:
                    for j in {i for i, _ in clk[v]}: cnt[j] += w[e]
        co_cache[u] = cnt
    return co_cache[u]
def argmax(items, key):
    best, bk = None, None
    for i in items:
        k = key(i)
        if bk is None or k > bk: best, bk = i, k
    return best

# ---- segment rows (all x_pred rows, so changed-row counts are on the full segment)
seg = []
for r in x.itertuples():
    u = r.user_id
    if nh[u] == 0: continue
    ci = [i for i, _ in clk[u]]
    if not ci: s = 'nev'
    elif not any(valid(i, r.timestamp) for i in ci): s = 'exp'
    else: continue
    seg.append((r.rowid, u, r.timestamp, s))
S = pd.DataFrame(seg, columns=['rowid', 'u', 'ts', 'seg'])
print('segment rows', len(S), S.seg.value_counts().to_dict())
S['base'] = S.rowid.map(offs['r2riv']); S['r2ad'] = S.rowid.map(offs['r2ad'])
lane = S.base.value_counts(); A2 = list(lane.index[:2])
print('lane A items on these rows (top 3 share):', (lane / len(S)).head(3).round(3).to_dict())
P = collections.defaultdict(dict)
for r in S.itertuples():
    mine = {i for i, _ in clk[r.u]}; sa = shownA[r.u]
    extra = list(sa)
    if r.seg == 'exp':
        cc = co(r.u); sc = collections.Counter()
        for e in mine: sc.update(succ(e))
        extra += top(cc, 200) + top(sc, 200)
    cand = [j for j in dict.fromkeys(gl + extra + [r.base]) if j not in mine and valid(j, r.ts)]
    if not cand: continue
    k1 = lambda j: (pop1[j], popA[j])
    hit = argmax(cand, k1)
    P['hit1d'][r.rowid] = hit
    P['hit5d_prev_round'][r.rowid] = argmax(cand, lambda j: (pop5[j], popA[j]))     # = new_user_item rule
    P['hitAll'][r.rowid] = argmax(cand, lambda j: (popA[j], pop1[j]))
    P['ctr1d'][r.rowid] = argmax([j for j in cand if sh1[j] >= 200] or cand, lambda j: ((pop1[j] + 1) / (sh1[j] + 20), pop1[j]))
    ns = [j for j in cand if sa[j] == 0]
    P['hit_unseen'][r.rowid] = argmax(ns, k1) if ns else hit
    b = r.base
    for k in (1, 2, 4):
        # base (lane A) kept unless the user was shown it >= k times; then the other lane-A item if seen < k, else base
        alt = [j for j in A2 if j != b and valid(j, r.ts) and sa[j] < k]
        P[f'laneA_swap_if_seen{k}'][r.rowid] = alt[0] if (sa[b] >= k and alt) else b
        o5 = sorted(cand, key=k1, reverse=True)[:5]; nx = [j for j in o5 if sa[j] < k]
        P[f'nexthit_if_seen{k}'][r.rowid] = (nx[0] if nx else b) if sa[b] >= k else b
    P['riv_u'][r.rowid] = argmax(cand, lambda j: (sa[j], pop1[j]))
    if r.seg == 'exp':
        P['co_click'][r.rowid] = argmax(cand, lambda j: (cc[j], pop1[j])) if any(cc[j] for j in cand) else b
        P['successor'][r.rowid] = argmax(cand, lambda j: (sc[j], pop1[j])) if any(sc[j] for j in cand) else b
        P['co_x_hit'][r.rowid] = argmax(cand, lambda j: ((cc[j] + 1) * (pop1[j] + 1), popA[j]))
P['r2ad'] = dict(zip(S.rowid, S.r2ad))

# ---- evaluation on clicked segment rows
E = S.merge(sl[['rowid', 'slate', 'click']], on='rowid', how='inner')
E = E[E.click.notna()].reset_index(drop=True)
n_all_clicked = int(sl.click.notna().sum())
E['half'] = E.u.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2)
E['day'] = (E.ts - W0) // DAY
bw = (E.base == E.click).values.astype(float)
print(f'clicked segment rows {len(E)} of {n_all_clicked} clicked ({len(E)/n_all_clicked*100:.2f} %), users {E.u.nunique()}; '
      f'base LB {bw.mean()*100:.2f}; base on slate {np.mean([b in s for b, s in zip(E.base, E.slate)])*100:.1f} %')
for s_ in ['nev', 'exp']:
    m = E.seg == s_; print(f'  {s_}: rows {m.sum()} base {bw[m].mean()*100:.2f}')
day_best = E.groupby('day').click.agg(lambda c: c.value_counts().iloc[0]).sum() / len(E) * 100
print(f'  best single item per day in hindsight {day_best:.2f}')
rng = np.random.default_rng(7)
def se_paired(u, d):
    g = pd.DataFrame(dict(u=u, d=d)).groupby('u').d.agg(['sum', 'size']).values
    idx = rng.integers(0, len(g), (B, len(g)))
    return np.std(g[idx, 0].sum(1) / g[idx, 1].sum(1)) * 100
res = []
for name, pk in P.items():
    it = np.array([pk.get(rw, b) for rw, b in zip(E.rowid, E.base)], dtype=object)
    w = (it == E.click.values).astype(float); d = w - bw
    # shuffled control: same picks permuted among rows of the same day (keeps the item mix, breaks the row link)
    sh = it.copy()
    for dd, ix in E.groupby('day').indices.items(): sh[ix] = rng.permutation(it[ix])
    dsh = (sh == E.click.values).astype(float) - bw
    row = dict(policy=name, changed=int((it != E.base.values).sum()), LB=w.mean() * 100, dLB=d.mean() * 100,
               se=se_paired(E.u.values, d), shuf=dsh.mean() * 100)
    for h in (0, 1):
        m = (E.half == h).values
        row[f'h{h}'] = d[m].mean() * 100; row[f'se{h}'] = se_paired(E.u.values[m], d[m])
    for s_ in ['nev', 'exp']:
        m = (E.seg == s_).values; row[s_] = d[m].mean() * 100
    row['realised_scale'] = row['dLB'] * len(E) / n_all_clicked
    res.append(row)
R = pd.DataFrame(res).sort_values('h0', ascending=False)
pd.set_option('display.width', 250)
print(R.round(3).to_string(index=False))
R.to_csv(O + 'replay_res.csv', index=False)
