# R172 (magpie, root-cause support): eval vs val composition. Val / d6 gates score each user's FIRST event after the cut; eval scores
# every event after C7. Report: eval events per user, share of eval events that are the user's first after C7, delay from C7 by day,
# and the share of eval events whose own visible history contains clicks AFTER C7 (in-window evidence the C7 posterior never saw).
import numpy as np
T0, DAY = 1737331200, 86400; C7 = T0 + 7 * DAY
E = np.load('data/eval.npz'); eu = E['e_user'].astype(np.int64); ets = E['e_ts']
o = np.lexsort((ets, eu)); first = np.zeros(len(eu), bool); first[o[np.r_[True, eu[o][1:] != eu[o][:-1]]]] = True
n = np.bincount(eu); n = n[n > 0]
print(f'eval events {len(eu):,}, users {len(n):,}; events/user mean {n.mean():.2f} median {np.median(n):.0f} p90 {np.percentile(n, 90):.0f}; FIRST-event share {first.mean():.3f}')
d = (ets - C7) // DAY; print('eval events by day after C7:', {int(k): int(v) for k, v in zip(*np.unique(d, return_counts=True))})
hts = E['h_ts']; post = np.add.reduceat((hts >= C7).astype(int), E['h_off'][:-1]) if len(hts) else 0
L = np.diff(E['h_off']); post = np.where(L > 0, post, 0)
print(f'eval events with >= 1 visible history click after C7: {(post > 0).mean():.3f} (first events {(post[first] > 0).mean():.3f}, later events {(post[~first] > 0).mean():.3f}); mean such clicks {post.mean():.2f}')
T = np.load('data/train.npz'); Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); vev = T['r_ev'][Z['va_rowidx']][::10]
print(f'val: events {len(vev):,} (= users), all FIRST events; delay from C4 by day:', {int(k): int(v) for k, v in zip(*np.unique((T["e_ts"][vev] - (T0 + 4 * DAY)) // DAY, return_counts=True))})
