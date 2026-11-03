# R44 ABSORPTION ANATOMY: why the same item-vector upgrade is absorbed in GBDT families but counts in MNL nets.
# For each (base, twin) val pair, all mapped to the pool val row order (va_rowidx of POOL):
#   (1) global AUC base / twin; split of the twin's gain into WITHIN-slate and BETWEEN-event parts:
#       within part  = AUC(twin's within-event deviations + base's event means) - AUC(base)
#       between part = AUC(base's within-event deviations + twin's event means) - AUC(base)   (on rank-normal scores)
#   (2) absorption: best gain from adding the member to COMBO (grid alpha 0..0.4 on rank-normal scores), base vs twin,
#       and corr(member, combo), corr(twin - base, combo residual y - p_combo-ish)
#   (3) cohorts: gain over COMBO (best alpha of the twin, fixed) by item click bin (clicks < C4) and user history bin.
# env: POOL (npz with va_rowidx, y_va), COMBO (val npy in pool order, or 'npy:rows.npy'), DATA (dir with train.npz),
#      PAIRS = 'name|base_va.npy|base_Rva.npy|twin_va.npy|twin_Rva.npy;...'  (Rva = row ids; '-' = already in pool order)
import os, numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score
C4, NI, NU = 1737676800, 50000, 54456
PZ = np.load(os.environ.get('POOL', 'C:/Users/luka/magpie_pool/pool_r6_rg.npz')); vri = PZ['va_rowidx']; y = PZ['y_va'].astype(int); n = len(vri)
pos = {r: i for i, r in enumerate(vri)} if False else None
order = np.argsort(vri); svri = vri[order]
def to_pool(vals, rows):
    if rows is None: assert len(vals) == n; return vals.astype(np.float64)
    keep = np.isin(rows, svri); vals, rows = vals[keep], rows[keep]   # box2: K24 caches hold 190 extra non-pool rows (gate.py reindexes the same way)
    ix = np.searchsorted(svri, rows); assert (svri[np.minimum(ix, n - 1)] == rows).all(), "rows not in pool"
    out = np.full(n, np.nan); out[order[ix]] = vals; assert not np.isnan(out).any(), 'missing rows'; return out
def ld(p, r):
    return to_pool(np.load(p).astype(np.float64).ravel(), None if r == '-' else np.load(r).ravel())
T = np.load(f"{os.environ.get('DATA', 'data')}/train.npz"); ev = T['r_ev'][vri]
assert (np.diff(ev.reshape(-1, 10), axis=1) == 0).all(), 'pool rows must be 10 per event in order'
rn = lambda s: norm.ppf((rankdata(s) - 0.5) / n)
emean = lambda z: z.reshape(-1, 10).mean(1).repeat(10)
Yv = y.reshape(-1, 10).astype(bool); single = Yv.sum(1) == 1
def wauc(s, m=None):
    S = s.reshape(-1, 10); k = single if m is None else single & m; S, Yk = S[k], Yv[k]; sp_ = S[Yk][:, None]
    return float(((S < sp_) & ~Yk).sum(1).mean() / 9 + 0.5 * (((S == sp_) & ~Yk).sum(1)).mean() / 9)
# cohorts
r_ev, r_user, r_item, r_click, e_ts = T['r_ev'], T['r_user'].astype(np.int64), T['r_item'].astype(np.int64), T['r_click'], T['e_ts']
pre = e_ts[r_ev] < C4; hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); hk = T['h_ts'] < C4
key = np.union1d(np.unique(hu[hk] * NI + T['h_item'][hk]), np.unique(r_user[pre & (r_click == 1)] * NI + r_item[pre & (r_click == 1)]))
icl = np.bincount(key % NI, minlength=NI); ucl = np.bincount(key // NI, minlength=NU)
vi, vu = r_item[vri], r_user[vri]
clk_item = (vi.reshape(-1, 10) * Yv).sum(1); IB = {'item 0-3': (0, 3), 'item 4-15': (4, 15), 'item 16-60': (16, 60), 'item 61+': (61, 10**9)}
uev = ucl[vu.reshape(-1, 10)[:, 0]]; UB = {'user 0-2': (0, 2), 'user 3-10': (3, 10), 'user 11-40': (11, 40), 'user 41+': (41, 10**9)}
cmb = rn(np.load(os.environ['COMBO']).astype(np.float64).ravel()) if ':' not in os.environ['COMBO'] else rn(ld(*os.environ['COMBO'].split(':')))
a_c = roc_auc_score(y, cmb); w_c = wauc(cmb)
print(f'COMBO global {a_c:.5f} within {w_c:.5f}; rows {n:,}')
def best_add(z):
    best = (0.0, 0.0)
    for a in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
        g_ = roc_auc_score(y, (1 - a) * cmb + a * z) - a_c
        if g_ > best[0]: best = (g_, a)
    return best
for spec in os.environ['PAIRS'].split(';'):
    nm, bp, br, tp, tr = spec.split('|'); zb, zt = rn(ld(bp, br)), rn(ld(tp, tr))
    ab, at = roc_auc_score(y, zb), roc_auc_score(y, zt)
    w_part = roc_auc_score(y, zt - emean(zt) + emean(zb)) - ab; b_part = roc_auc_score(y, zb - emean(zb) + emean(zt)) - ab
    gb, ab_a = best_add(zb); gt, at_a = best_add(zt)
    rc_b, rc_t = np.corrcoef(zb, cmb)[0, 1], np.corrcoef(zt, cmb)[0, 1]; d = zt - zb
    rcd = np.corrcoef(d, cmb)[0, 1]; rdy = np.corrcoef(d, y - (1 / (1 + np.exp(-cmb))))[0, 1]
    print(f'\n== {nm}: global base {ab:.5f} twin {at:.5f} (d {at - ab:+.5f}) | within base {wauc(zb):.5f} twin {wauc(zt):.5f} (d {wauc(zt) - wauc(zb):+.5f})')
    print(f'   split of d: within-slate {w_part:+.5f}, between-event {b_part:+.5f}')
    print(f'   over COMBO (best alpha): base {gb:+.5f} @ {ab_a}, twin {gt:+.5f} @ {at_a}; corr with combo base {rc_b:.4f} twin {rc_t:.4f}; '
          f'corr(twin - base, combo) {rcd:+.4f}, corr(twin - base, y - p_combo) {rdy:+.4f}')
    a_ = at_a if at_a > 0 else 0.1; zc = (1 - a_) * cmb + a_ * zt; zcb = (1 - a_) * cmb + a_ * zb
    for lab, (lo, hi) in {**IB}.items():
        m = (clk_item >= lo) & (clk_item <= hi); m_i = icl[clk_item] ; m = (icl[clk_item] >= lo) & (icl[clk_item] <= hi)
        print(f'   {lab:12s} events {int((m & single).sum()):6d} | within over combo: twin-mix {wauc(zc, m) - wauc(cmb, m):+.5f} base-mix {wauc(zcb, m) - wauc(cmb, m):+.5f}')
    for lab, (lo, hi) in UB.items():
        m = (uev >= lo) & (uev <= hi)
        print(f'   {lab:12s} events {int((m & single).sum()):6d} | within over combo: twin-mix {wauc(zc, m) - wauc(cmb, m):+.5f} base-mix {wauc(zcb, m) - wauc(cmb, m):+.5f}')
