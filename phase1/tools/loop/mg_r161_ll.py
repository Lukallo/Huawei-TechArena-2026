# R161 (magpie): base-free test of the per-user beta: 11-way predictive log-likelihood of the realised outcome (clicked item's p, or
# 1 - sum p for no click) under f24 vs bu03 vs jb015bu03 posterior predictives, day 4 (val) vs day 6, by evidence tercile; plus
# has-click part (log P(any) / log P(none)) and which-item part (log p_j / P(any)) separately.
import numpy as np
T = np.load('data/train.npz'); T0, DAY = 1737331200, 86400
def ll(P, Y):
    P = P.reshape(-1, 10).astype(np.float64); Y = Y.reshape(-1, 10).astype(bool); pa = P.sum(1).clip(1e-9, 1 - 1e-9); h = Y.any(1)
    pj = np.where(h, (P * Y).sum(1), np.nan)
    return np.where(h, np.log(np.clip(pj, 1e-12, None)), np.log(1 - pa)), np.where(h, np.log(pa), np.log(1 - pa)), np.where(h, np.log(np.clip(pj, 1e-12, None) / pa), np.nan)
def evid(cut, users):
    pe = T['e_ts'] < cut; n = np.bincount(T['e_user'][pe], minlength=54456).astype(float)
    hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
    k = np.unique((hu[m] * 50000 + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60); w = np.bincount(k // (50000 * (1 << 22)), minlength=54456)
    return np.log1p(n + w)[users]
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri4 = Z['va_rowidx']; ri6 = np.load('docs/LOOP_magpie/out/magpie_d6_rows.npy')
x4 = evid(T0 + 4 * DAY, T['r_user'][ri4][::10].astype(np.int64)); q = np.quantile(x4, [1 / 3, 2 / 3])
for day, ri, D, tag in ((4, ri4, 'work_c5/r101/', ''), (6, ri6, 'work_c5/r152/', '')):
    Y = T['r_click'][ri]; x = evid(T0 + day * DAY, T['r_user'][ri][::10].astype(np.int64)); g = np.digitize(x, q)
    L = {k: ll(np.load(D + f), Y) for k, f in (('f24', 'r101_raw_c3.5_p.npy'), ('bu03', 'r101_raw_c3.5_bua0.3_p.npy'), ('jb015bu03', 'r101_raw_c3.5_bua0.3_jbua0.15_p.npy'))}
    print(f'--- day {day}: events {len(Y) // 10:,}, tercile shares {np.round(np.bincount(g, minlength=3) / len(g), 3)}')
    for k in ('bu03', 'jb015bu03'):
        d = [L[k][j] - L['f24'][j] for j in range(3)]
        s = ' | '.join(f'{nm} tot {np.nanmean(d[0][g == t]):+.5f} any {np.nanmean(d[1][g == t]):+.5f} which {np.nanmean(d[2][g == t]):+.5f}' for t, nm in enumerate(('light', 'mid', 'heavy')))
        print(f'  {k:10s} vs f24, mean log-lik delta per event: ALL tot {np.nanmean(d[0]):+.5f} any {np.nanmean(d[1]):+.5f} which {np.nanmean(d[2]):+.5f} || {s}')
