#!/usr/bin/env python3
"""R3.2 (Wolf discoverer round 3): item-item co-click lift (pair-specific memory) as a row offset.
Information source: the full item x item co-click table over users' clicks < C4 (in-window labelled clicks + warm-ups), which a
low-rank (8-d / 24-d) item embedding cannot store pair by pair. Lift(i, j) = log((C_ij + M) / (E_ij + M)), C_ij = users who clicked
both, E_ij = n_i n_j / N (independence), M pseudo-count; pairs with C_ij = 0 contribute ~0 (E_ij << M). Row score for (val event e,
candidate j) = mean / sum over the event's own history items i of Lift(i, j) (history as given at prediction time, h_ts < e_ts).
Leak-free: only clicks < C4 enter the table. Columns -> /home/user/work/disc3/r32_cfmean_va.npy, r32_cfsum_va.npy, r32_cfmax_va.npy.
"""
import os, time, numpy as np, scipy.sparse as sp
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; CUT = T0 + 4 * DAY; M = float(os.environ.get('M', 2)); MAXK = int(os.environ.get('MAXK', 400))
OUTD = '/home/user/work/disc3'; os.makedirs(OUTD, exist_ok=True)
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}
ev_ok = T['e_ts'][T['r_ev']] < CUT; c1 = (T['r_click'] == 1) & ev_ok
cu, ci = T['r_user'][c1].astype(np.int64), T['r_item'][c1].astype(np.int64)
hl = np.diff(T['h_off']); hu = np.repeat(T['e_user'].astype(np.int64), hl); m = T['h_ts'] < T0
pairs = np.unique(np.concatenate([cu * NI + ci, hu[m] * NI + T['h_item'][m].astype(np.int64)]))
pu, pi = pairs // NI, pairs % NI
nk = np.bincount(pu, minlength=NU); keep = nk[pu] <= MAXK; pu, pi = pu[keep], pi[keep]
say(f'user-item click pairs < C4 (deduped) {len(pairs):,}; kept {len(pu):,} (users with <= {MAXK} items); users {len(np.unique(pu)):,}')
X = sp.csr_matrix((np.ones(len(pu), np.float32), (pu, pi)), shape=(NU, NI))
C = (X.T @ X).tocoo(); C.setdiag(0); C.eliminate_zeros(); C = C.tocoo()
n_i = np.asarray(X.sum(0)).ravel(); N = float((nk > 0).sum())
E = n_i[C.row] * n_i[C.col] / N
lift = np.log((C.data + M) / (E + M)).astype(np.float32)
say(f'co-click pairs {C.nnz:,}; lift mean {lift.mean():+.3f} sd {lift.std():.3f}; share > 0 {(lift > 0).mean():.3f}')
lk = C.row.astype(np.int64) * NI + C.col; o = np.argsort(lk); lk, lift = lk[o], lift[o]
PZ = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = PZ['va_rowidx']; y = PZ['y_va']
ev = T['r_ev'][ri]; vi = T['r_item'][ri].astype(np.int64); NR = len(ri)
# (row, history item) pairs
hoff = T['h_off']
hist_e = np.concatenate([T['h_item'][hoff[e]:hoff[e + 1]] for e in ev[::10]]).astype(np.int64)   # per-event history, concatenated
# keys for every (row, hist item)
rows_e = np.arange(NR) // 10
cnt_e = hl[ev[::10]]; row_cnt = cnt_e[rows_e]
rr = np.repeat(np.arange(NR), row_cnt)
eoff = np.concatenate([[0], np.cumsum(cnt_e)])
# vectorised: for each row r, its hist positions are eoff[e_r] .. eoff[e_r+1]
starts = np.repeat(eoff[rows_e], row_cnt); within = np.arange(len(rr)) - np.repeat(np.cumsum(row_cnt) - row_cnt, row_cnt)
hitems = hist_e[starts + within]
keys = hitems * NI + vi[rr]
pos = np.searchsorted(lk, keys); pos = np.minimum(pos, len(lk) - 1); found = lk[pos] == keys
val = np.where(found, lift[pos], 0.0).astype(np.float64)
say(f'row-history pairs {len(keys):,}; found in table {found.mean():.3f}')
s_sum = np.bincount(rr, val, minlength=NR); s_cnt = np.bincount(rr, minlength=NR).astype(np.float64)
s_mean = s_sum / np.maximum(s_cnt, 1); s_max = np.full(NR, 0.0); np.maximum.at(s_max, rr, val)
from sklearn.metrics import roc_auc_score as AUC
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
for nm, col in (('cfmean', s_mean), ('cfsum', s_sum), ('cfmax', s_max)):
    np.save(f'{OUTD}/r32_{nm}_va.npy', std(col)); say(f'{nm}: AUC alone {AUC(y, col):.5f}, nonzero share {(col != 0).mean():.3f}')
