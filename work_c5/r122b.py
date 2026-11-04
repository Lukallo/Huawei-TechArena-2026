# R122 (5) minute bursts and (4) eval coverage (row ts = its event's ts; train.npz has no r_ts).
import numpy as np
T = np.load('data/train.npz'); E = np.load('data/eval.npz')
rts = T['e_ts'][T['r_ev']]; mi = rts // 60; key = T['r_item'].astype(np.int64) * 10**8 + mi
_, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); burst = cnt[inv]; y = T['r_click']
print(f'(5) per-(item, minute) showing counts: median {np.median(cnt):.0f}, 95th pct {np.percentile(cnt, 95):.0f}, max {cnt.max()}; '
      f'row share in bursts >= 2: {(burst >= 2).mean():.4f}; CTR by row burst size 1 / 2-3 / 4+: ' + ', '.join(f'{y[(burst >= a) & (burst <= b)].mean():.4f}' for a, b in ((1, 1), (2, 3), (4, 10**9))))
# burst vs click beyond 1-h item counts: CTR by burst within 1-h count terciles
hk = T['r_item'].astype(np.int64) * 10**6 + rts // 3600; _, inv2, cnt2 = np.unique(hk, return_inverse=True, return_counts=True); h1 = cnt2[inv2]
q = np.quantile(h1, [1 / 3, 2 / 3])
for j, (lo, hi) in enumerate(((0, q[0]), (q[0], q[1]), (q[1], 1e9))):
    m = (h1 > lo) & (h1 <= hi) if j else (h1 <= hi)
    print(f'    1-h item count tercile {j}: CTR burst 1 {y[m & (burst == 1)].mean():.4f} vs burst >= 2 {y[m & (burst >= 2)].mean():.4f} (n {int((m & (burst >= 2)).sum()):,})')
tu, ti = np.unique(T['e_user']), np.unique(T['r_item'])
eu, ei = np.unique(E['e_user']), np.unique(E['r_item'])
print(f'(4) eval users absent from train {np.mean(~np.isin(eu, tu)):.4f} ({(~np.isin(eu, tu)).sum():,} of {len(eu):,}); eval items absent from train {np.mean(~np.isin(ei, ti)):.4f}')
