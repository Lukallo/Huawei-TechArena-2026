#!/usr/bin/env python3
"""box6: key R136 fidelity stats for a train.npz (same formulas as box6_r136_fidelity.stats)."""
import sys, numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, 'box')
from mg_c4_twin3_common import C4, NU, NI, rep_flags
def stats(path):
    T = np.load(path); o = np.argsort(T['r_ev'], kind='stable')
    C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
    eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64); hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts'].astype(np.int64)
    nE = len(eu); has = Y.any(1); L = np.diff(hoff); S = {}
    S['has'] = float(has.mean())
    REP, RNK = rep_flags(C, hoff, hitem)
    S['repeat_ctr'] = float(Y[REP].mean()); S['repeat_slot_share'] = float(REP.mean())
    S['empty_has'] = float(has[L == 0].mean())
    S['hasclick_by_hlen'] = [round(float(has[(L >= a) & (L <= b)].mean()), 4) for a, b in ((0, 0), (1, 4), (5, 19), (20, 20))]
    ni = np.bincount(C.ravel(), minlength=NI).astype(float); ki = np.bincount(C.ravel(), weights=Y.ravel(), minlength=NI); ok = ni >= 100; r = ki[ok] / ni[ok]
    S['item_ctr_excess_var'] = float(r.var() - np.mean(r * (1 - r) / ni[ok])); S['corr(item ctr, log impressions)'] = float(np.corrcoef(r, np.log(ni[ok]))[0, 1])
    nu = np.bincount(eu, minlength=NU).astype(float); ku = np.bincount(eu, weights=has, minlength=NU); oku = nu >= 10; ru = ku[oku] / nu[oku]
    S['user_hasclick_excess_var'] = float(ru.var() - np.mean(ru * (1 - ru) / (nu[oku] - 1)))
    o2 = np.lexsort((ets, eu)); gap = np.full(nE, np.inf); same = eu[o2][1:] == eu[o2][:-1]; gap[o2[1:][same]] = (ets[o2][1:] - ets[o2][:-1])[same] / 3600.
    bins = [(0, 0.05), (0.05, 1), (1, 24), (24, 1e9)]
    S['hasclick_by_gap_h'] = [round(float(has[(gap >= a) & (gap < b)].mean()), 4) for a, b in bins]
    prev = np.full(nE, -1); prev[o2[1:][same]] = has[o2[:-1]][same].astype(int)
    S['persist'] = float(has[prev == 1].mean() - has[prev == 0].mean())
    rr = has - (ku / np.maximum(nu, 1))[eu]; pr = np.zeros(nE); pr[o2[1:][same]] = rr[o2[:-1]][same]; m = prev >= 0
    S['resid_autocorr'] = float(np.corrcoef(rr[m], pr[m])[0, 1])
    return S
if __name__ == '__main__':
    print('name\t' + '\t'.join(['has', 'empty', 'repeat_ctr', 'item_xvar', 'corr_imp', 'persist', 'resid_ac', 'u_xvar']))
    for name, path in [('real', 'data/train.npz'), ('v6q', 'box/work/twin6q/train.npz'),
                       ('s70_lam06', 'box/work/twin6s_s70/train.npz'), ('s74_lam10', 'box/work/twin6s_s74/train.npz'),
                       ('s40_lam125', 'box/work/twin6s_s40/train.npz')]:
        S = stats(path)
        print(f"{name}\t{S['has']:.4f}\t{S['empty_has']:.4f}\t{S['repeat_ctr']:.4f}\t{S['item_ctr_excess_var']:.6f}\t{S['corr(item ctr, log impressions)']:.4f}\t{S['persist']:.4f}\t{S['resid_autocorr']:.4f}\t{S['user_hasclick_excess_var']:.5f}")
        print('   hlen', S['hasclick_by_hlen'], 'gap', S['hasclick_by_gap_h'])
