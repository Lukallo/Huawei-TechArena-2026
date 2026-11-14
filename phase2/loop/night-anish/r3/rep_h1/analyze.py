import numpy as np, pandas as pd, collections
O = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_h1'
x = pd.read_pickle(f'{O}/rows.pkl')
x = x[x.event_id.notna()].reset_index(drop=True)
x['isclk'] = x.clicked.notna()
x['warm'] = x.cands.map(len) > 0  # has a valid past click (rule applies)
rng = np.random.default_rng(0)

def pick(L, k, fallback):
    if not L: return fallback
    return max(L, key=lambda t: (t[1] / (t[2] + k), t[1], t[3]))[0]
def mode(L, fallback):
    if not L: return fallback
    return max(L, key=lambda t: (t[1], t[3]))[0]

# shuffled-shows control: per user, permute shows values among the user's past clicked items
def shuf_rows():
    perm = {}
    out = []
    for u, L in zip(x.user_id, x.cands):
        if not L: out.append(L); continue
        if u not in perm: perm[u] = {}
        d = perm[u]
        new = [it for it, *_ in L if it not in d]
        if new:
            vals = [s for it, c, s, lc in L if it in new]
            rng.shuffle(vals)
            for it, v in zip(new, vals): d[it] = v
        out.append([(it, c, d[it], lc) for it, c, s, lc in L])
    return out

def win(items):
    return np.array([c == i for c, i in zip(x.clicked, items)], float)
w_ours = win(x.ours)
users = x.user_id.values
uidx, uinv = np.unique(users, return_inverse=True)
B = 1000
bw = rng.multinomial  # not used
boot_idx = [rng.integers(0, len(uidx), len(uidx)) for _ in range(B)]

def delta(items, mask=None, label=''):
    w = win(items)
    m = x.isclk.values.copy() if mask is None else (x.isclk.values & mask)
    d = (w - w_ours) * m
    du = np.bincount(uinv, d, len(uidx)); nu = np.bincount(uinv, m.astype(float), len(uidx))
    pt = 100 * du.sum() / nu.sum()
    bs = [100 * du[b].sum() / nu[b].sum() for b in boot_idx]
    return pt, np.std(bs)

res = []
def rep(name, items):
    days = x.day.values
    out = [name]
    for lab, mk in [('all', None), ('sel d1-3', days <= 2), ('conf d4-5', days >= 3)]:
        p, s = delta(items, mk)
        out.append(f'{lab} {p:+.2f}±{s:.2f}')
    pw, sw = delta(items, x.warm.values)
    out.append(f'warm-only score {pw:+.2f}±{sw:.2f}')
    line = ' | '.join(out); print(line); res.append(line)

h1 = {k: [pick(L, k, o) for L, o in zip(x.cands, x.ours)] for k in [3, 6, 12]}
md = [mode(L, o) for L, o in zip(x.cands, x.ours)]
print('base ours score', 100 * w_ours[x.isclk].mean(), 'warm share of clicked rows', x.warm[x.isclk].mean())
for k in [3, 6, 12]: rep(f'H1 k={k} vs ours', h1[k])
rep('mode2 vs ours', md)
# H1 vs mode
w6 = win(h1[6]); wm = win(md)
m = x.isclk.values
d = (w6 - wm) * m
du = np.bincount(uinv, d, len(uidx)); nu = np.bincount(uinv, m.astype(float), len(uidx))
print('H1 k6 vs mode2: %+.2f ± %.2f' % (100*du.sum()/nu.sum(), np.std([100*du[b].sum()/nu[b].sum() for b in boot_idx])))
for rep_i in range(3):
    sh = shuf_rows()
    rep(f'SHUFFLED shows k=6 (seed{rep_i})', [pick(L, 6, o) for L, o in zip(sh, x.ours)])

# diagnostics for H1 k=6
r = np.array(h1[6], dtype=object); o = x.ours.values
onsl = np.array([i in s for i, s in zip(r, x.slate)])
wm_ = x.warm.values
print('H1 item on slate (warm rows): %.3f' % onsl[wm_].mean(), ' H1==ours share warm: %.3f' % (r == o)[wm_].mean(), ' mode==ours: %.3f' % (np.array(md, dtype=object) == o)[wm_].mean())
diff = wm_ & (r != o) & m
ds = diff & onsl
print('clicked warm rows H1!=ours: %d, of which H1 on slate %d; win H1 %.3f vs ours %.3f' % (diff.sum(), ds.sum(), w6[ds].mean(), w_ours[ds].mean()))
dn = diff & ~onsl
print('H1!=ours & H1 NOT on slate: %d rows; ours wins there %.3f (counted as loss)' % (dn.sum(), w_ours[dn].mean()))

# exactness: rival coverage of our item for that user, estimated from that user's other round-2 rows
# where our offer was something else and the item was valid -> share of those slates containing it
byu = collections.defaultdict(list)
for i, (u, it, sl) in enumerate(zip(x.user_id, x.ours, x.slate)): byu[u].append(i)
cov = np.full(len(x), np.nan)
for i in np.where(diff)[0]:
    u, it = x.user_id[i], o[i]
    ok = [j for j in byu[u] if j != i and o[j] != it and h1[6][j] == h1[6][j]]
    ok = [j for j in ok if it in x.cands[j] or True]
    vals = [it in x.slate[j] for j in ok]
    if vals: cov[i] = np.mean(vals)
c = cov[diff]
print('rival coverage est of our item on diff rows: n with estimate %d/%d, mean %.3f, share>=0.5 %.3f' % (np.isfinite(c).sum(), len(c), np.nanmean(c), np.nanmean(c >= 0.5)))
# is our item the user's mode (favourite)?
print('on diff rows, ours == mode2 item: %.3f' % (np.array(md, dtype=object)[diff] == o[diff]).mean())
# bounds. gains (clicked==H1, H1 on slate): exact under random-utility (removing a non-chosen item does not change the choice).
# losses (clicked==ours, H1!=ours): exact if ours is rival-covered; else ours disappears and user may switch to H1 (on slate).
N = m.sum()
gain = (diff & onsl & (w6 == 1)).sum(); loss = (diff & (w_ours == 1)).sum()
covl = np.nan_to_num(cov, nan=0.0)
loss_ix = diff & (w_ours == 1)
print('naive gain rows %d, loss rows %d -> %+.2f pts' % (gain, loss, 100 * (gain - loss) / N))
# optimistic: uncovered fraction of losses becomes a click on H1 if H1 on slate (share = 1-cov)
opt = loss - ((1 - covl) * (loss_ix & onsl)).sum()
print('optimistic (uncovered losses flip to H1): %+.2f' % (100 * (gain - opt) / N))
# pessimistic: gains counted only weighted by our item's rival coverage (i.e. if our item vanishes, assume the click is lost)
pes_gain = (covl * (diff & onsl & (w6 == 1))).sum()
print('pessimistic (gains kept only where ours rival-covered): %+.2f' % (100 * (pes_gain - loss) / N))

# bins of favourite's shows-without-click
fav = [max(L, key=lambda t: (t[1], t[3])) if L else None for L in x.cands]
swc = np.array([t[2] - t[1] if t else -1 for t in fav])
bins = [(-0.5, 0.5), (0.5, 2.5), (2.5, 5.5), (5.5, 10.5), (10.5, 20.5), (20.5, 1e9)]
dd = (w6 - w_ours) * m
line = []
for lo, hi in bins:
    b = wm_ & (swc > lo) & (swc <= hi)
    line.append(f'[{lo+0.5:.0f},{hi-0.5:.0f}] n={int((b&m).sum())} switch={(r!=o)[b].mean():.2f} gain_pts={100*dd[b].sum()/N:+.2f} perrow={100*dd[b&m].mean():+.1f}')
print('BINS fav shows-without-click: ' + ' ; '.join(line))
