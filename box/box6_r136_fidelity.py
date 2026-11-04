# R1 TWIN FIDELITY: the same statistics on REAL (data/train.npz) and TWIN v3 (work_c4/twin3/train.npz).
# Every gap = structure the twin's generator (11-way MNL: taste U.V, exposure, repeat bonus, c_u; i.i.d. slots) lacks.
import sys, time, numpy as np
from scipy.sparse.linalg import svds
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, DAY, NU, NI, unit, user_sum, rep_flags
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:4.0f}s]', *a, flush=True)

def load(path):
    T = np.load(path); o = np.argsort(T['r_ev'], kind='stable')
    C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
    return dict(C=C, Y=Y, eu=T['e_user'].astype(np.int64), ets=T['e_ts'].astype(np.int64), etb=T['e_tb'], edt=T['e_dt'],
                hoff=T['h_off'], hitem=T['h_item'].astype(np.int64), hts=T['h_ts'].astype(np.int64))

def stats(D):
    C, Y, eu, ets, hoff, hitem, hts = (D[k] for k in ('C', 'Y', 'eu', 'ets', 'hoff', 'hitem', 'hts'))
    nE = len(eu); has = Y.any(1); L = np.diff(hoff); S = {}
    S['has_click'] = has.mean(); S['ctr_slot'] = Y.mean()
    S['clicks_per_clicked_ev'] = Y.sum(1)[has].mean(); S['multi_click_share'] = (Y.sum(1) >= 2).mean()
    # slot position
    pc = Y.mean(0); S['slot_ctr_0_9'] = np.round(pc / pc.mean(), 3); S['slot_ctr_spread'] = pc.max() / pc.min()
    # repeat
    REP, RNK = rep_flags(C, hoff, hitem)
    S['repeat_slot_share'] = REP.mean(); S['repeat_ctr'] = Y[REP].mean(); S['fresh_ctr'] = Y[~REP].mean()
    rk = RNK[REP]; yr = Y[REP]
    S['repeat_ctr_by_rank(1,2-3,4-10,11-20)'] = [round(float(yr[(rk >= a) & (rk <= b)].mean()), 4) for a, b in ((1, 1), (2, 3), (4, 10), (11, 20))]
    # history length vs has-click
    S['hasclick_by_hlen(0,1-4,5-19,20)'] = [round(float(has[(L >= a) & (L <= b)].mean()), 4) for a, b in ((0, 0), (1, 4), (5, 19), (20, 20))]
    # item CTR excess variance (items with >= 100 impressions)
    ni = np.bincount(C.ravel(), minlength=NI).astype(float); ki = np.bincount(C.ravel(), weights=Y.ravel(), minlength=NI)
    ok = ni >= 100; r = ki[ok] / ni[ok]
    S['item_ctr_sd'] = r.std(); S['item_ctr_excess_var'] = r.var() - np.mean(r * (1 - r) / ni[ok])
    S['corr(item ctr, log impressions)'] = np.corrcoef(r, np.log(ni[ok]))[0, 1]
    # user activity vs has-click
    nu = np.bincount(eu, minlength=NU).astype(float); ku = np.bincount(eu, weights=has, minlength=NU); oku = nu >= 10
    ru = ku[oku] / nu[oku]
    S['user_hasclick_excess_var'] = ru.var() - np.mean(ru * (1 - ru) / (nu[oku] - 1))
    S['corr(user hasclick, log events)'] = np.corrcoef(ru, np.log(nu[oku]))[0, 1]
    # time gaps: has-click vs gap since the user's previous event
    o = np.lexsort((ets, eu)); gap = np.full(nE, np.inf); same = eu[o][1:] == eu[o][:-1]
    gap[o[1:][same]] = (ets[o][1:] - ets[o][:-1])[same] / 3600.
    bins = [(0, 0.05), (0.05, 1), (1, 24), (24, 1e9)]
    S['hasclick_by_gap_h(<3m,3m-1h,1-24h,>1d)'] = [round(float(has[(gap >= a) & (gap < b)].mean()), 4) for a, b in bins]
    # previous-event outcome (state dependence beyond c_u): P(has | prev has) - P(has | prev no)
    prev = np.full(nE, -1); prev[o[1:][same]] = has[o[:-1]][same].astype(int)
    S['P(has|prev has)-P(has|prev no)'] = has[prev == 1].mean() - has[prev == 0].mean()
    # same, within user (subtract user rate): residual autocorrelation
    rr = has - (ku / np.maximum(nu, 1))[eu]; pr = np.zeros(nE); pr[o[1:][same]] = rr[o[:-1]][same]
    m = prev >= 0; S['resid autocorr(has, prev has)'] = np.corrcoef(rr[m], pr[m])[0, 1]
    # context
    for k in ('etb', 'edt'):
        v = D[k].astype(int); S[f'hasclick_by_{k}'] = [round(float(has[v == j].mean()), 4) for j in np.unique(v)]
    # no-click vs slate composition: slate mean log-popularity
    lp = np.log1p(ni)[C].mean(1); q = np.quantile(lp, [0.25, 0.5, 0.75])
    S['hasclick_by_slate_pop_quartile'] = [round(float(has[np.digitize(lp, q) == j].mean()), 4) for j in range(4)]
    S['slate_repeat_count_vs_has'] = [round(float(has[REP.sum(1) == j].mean()), 4) for j in range(4)]
    # taste spectrum of the (user x item) click matrix (deduped), normalised singular values
    pre = ets < C4; cu = np.repeat(eu[pre], 10)[Y[pre].ravel()]; ci = C[pre][Y[pre]]
    key = np.unique(cu * NI + ci); X = sp.csr_matrix((np.ones(len(key)), (key // NI, key % NI)), shape=(NU, NI))
    rn = np.asarray(X.sum(1)).ravel(); cn = np.asarray(X.sum(0)).ravel()
    X = sp.diags(1 / np.sqrt(np.maximum(rn, 1))) @ X @ sp.diags(1 / np.sqrt(np.maximum(cn, 1)))
    s = np.sort(svds(X, k=20, random_state=0)[1])[::-1]
    S['click SVD spectrum s_k/s_2 (k=2..20)'] = np.round(s[1:] / s[1], 3)
    # first click position in session / dwell: multi-click positions
    S['empty_has'] = float(has[L == 0].mean()) if (L == 0).any() else None
    return S

import os, json
REAL = os.environ.get('REAL', 'data/train.npz')
TWINS = [('v3', '/home/dcvetkovic/work/perftest/box6_jobs/r6/work_c4/twin3/train.npz'),
         ('v4', '/home/dcvetkovic/work/perftest/box6_tmp/tw4/box6_twin4q03_train.npz'),
         ('v5', '/home/dcvetkovic/work/perftest/box6_tmp/tw5/box6_twin5_train.npz'),
         ('v6q', 'box/work/twin6q/train.npz'),
         ('v6s33', 'box/work/twin6s_s33/train.npz'),
         ('v6s40', 'box/work/twin6s_s40/train.npz')]
R = stats(load(REAL)); log('real done')
out = {'real': R, 'twins': {}}
for name, path in TWINS:
    W = stats(load(path)); out['twins'][name] = W; log(name, 'done')
print('R136_FIDELITY_JSON ' + json.dumps(out, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x)), flush=True)
