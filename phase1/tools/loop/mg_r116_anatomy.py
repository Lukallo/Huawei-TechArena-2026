# R116 (magpie): why does the R95 offset carry? Decompose the P2 -> P4 val gain (pool va_rowidx order files) into within-event and
# between-event pairs (exact, box/pairsplit.py logic), overall and by user-click bucket and delay bucket; plus the r95 column's
# event-mean correlation with f24 / R102 event means and its within-event correlation with f24.
#   POOL=<pool npz> DATA_DIR=data P2=<P2 va> P4=<P4 va> F24=<fm_f24 va> R102=<r102 va> R95=<r95 va> python tools/loop/mg_r116_anatomy.py
import os, numpy as np
from sklearn.metrics import roc_auc_score as AUC
C4, NU, NI = 1737331200 + 4 * 86400, 54456, 50000
Z = np.load(os.environ.get('POOL', 'adx/pool_rg/pool_r6_rg.npz')); y = Z['y_va'].astype(int); ri = Z['va_rowidx']; N = len(y)
T = np.load(f"{os.environ.get('DATA_DIR', 'data')}/train.npz")
L = lambda k: np.load(os.environ[k]).astype(np.float64).ravel()
p2, p4 = L('P2'), L('P4'); assert len(p2) == N == len(p4)
def split(a, b, m=None):
    """d_global and its within / between parts for rows m (whole events): pooled AUC = w_in AUC_in + w_bt AUC_bt."""
    m = np.ones(N, bool) if m is None else m; yy = y[m].reshape(-1, 10); A_ = a[m].reshape(-1, 10); B_ = b[m].reshape(-1, 10)
    pos = yy.sum(1); neg = 10 - pos; w_e = pos * neg; tot = (yy.sum()) * (yy.size - yy.sum())
    def win(S):
        sp = np.where(yy, S, np.nan)
        cnt = np.nansum((S[:, None, :] < sp[:, :, None]) & ~yy[:, None, :].astype(bool), axis=(1, 2)) + 0.5 * np.nansum((S[:, None, :] == sp[:, :, None]) & ~yy[:, None, :].astype(bool), axis=(1, 2))
        return cnt.sum() / max(w_e.sum(), 1)
    ga, gb = AUC(yy.ravel(), A_.ravel()), AUC(yy.ravel(), B_.ravel()); wi = w_e.sum() / tot; wa, wb = win(A_), win(B_)
    ba, bb = (ga - wi * wa) / (1 - wi), (gb - wi * wb) / (1 - wi)
    return ga - gb, wi * (wa - wb), (1 - wi) * (ba - bb), wi
d, dw, db, wi = split(p4, p2)
print(f'P4 - P2 global {d:+.6f} = within {dw:+.6f} + between {db:+.6f}  (within share of pairs {wi:.3f}; r_between = {db / d:+.2f})')
ev = T['r_ev'][ri]; vu = T['r_user'][ri].astype(np.int64); e_ts, e_user = T['e_ts'], T['e_user'].astype(np.int64)
hu = np.repeat(e_user, np.diff(T['h_off'])); ok = T['h_ts'] < C4; pre = e_ts[T['r_ev']] < C4; ck = pre & (T['r_click'] == 1)
key = np.union1d(np.unique(hu[ok] * NI + T['h_item'][ok]), np.unique(T['r_user'][ck].astype(np.int64) * NI + T['r_item'][ck]))
ucl = np.bincount(key // NI, minlength=NU)[vu]
last = np.full(NU, -1, np.int64); m_ = e_ts < C4; np.maximum.at(last, e_user[m_], e_ts[m_]); dl = np.where(last[vu] >= 0, (e_ts[ev] - last[vu]) / 3600., 1e4)
for nm, edges, v in (('user clicks', [(0, 0), (1, 4), (5, 19), (20, 10**9)], ucl), ('delay h', [(0, 8), (8, 31.5), (31.5, 120.9), (120.9, 1e9)], dl)):
    for lo, hi in edges:
        m = (v >= lo) & (v <= hi) if nm == 'user clicks' else (v >= lo) & (v < hi)
        if m.sum() < 1000: continue
        d_, dw_, db_, _ = split(p4, p2, m); print(f'  {nm:11s} {lo:>6g}-{hi:<9g} rows {m.sum():7,d}  d {d_:+.6f} (within {dw_:+.6f}, between {db_:+.6f})')
if os.environ.get('R95'):
    r95, f24, r102 = L('R95'), L('F24'), L('R102'); em = lambda z: z.reshape(-1, 10).mean(1)
    print(f'r95 event-mean corr: f24 {np.corrcoef(em(r95), em(f24))[0, 1]:+.3f}, R102 {np.corrcoef(em(r95), em(r102))[0, 1]:+.3f}; '
          f'within-event corr r95 vs f24 {np.corrcoef((r95.reshape(-1, 10) - em(r95)[:, None]).ravel(), (f24.reshape(-1, 10) - em(f24)[:, None]).ravel())[0, 1]:+.3f}; '
          f'event-mean has-click AUC r95 {AUC(y.reshape(-1, 10).max(1), em(r95)):.4f} f24 {AUC(y.reshape(-1, 10).max(1), em(f24)):.4f} R102 {AUC(y.reshape(-1, 10).max(1), em(r102)):.4f}')
