# R159 (magpie): does the f24 -> per-user-beta swap flip between day 4 (val) and day 6? Same simple harness on both days:
# base = h * R102 (event has-click) + col; within-slate AUC and global AUC, plus a 'with col + h R102 + x' check of the swap.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
T = np.load('data/train.npz')
def within(s, y):
    S, Y = s.reshape(-1, 10), y.reshape(-1, 10); ok = Y.any(1); return np.mean([AUC(Y[i], S[i]) for i in np.flatnonzero(ok)[:20000]])
def run(nm, y, r102, cols):
    print(f'--- {nm}: rows {len(y):,}')
    for k, c in cols.items():
        best = max((AUC(y, c + h * r102), h) for h in (0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2))
        print(f'  {k:11s} alone {AUC(y, c):.5f} within {within(c, y):.4f} | + h R102: {best[0]:.5f} (h {best[1]})')
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); y4 = Z['y_va'].astype(int); D = 'work_c5/r101/'
run('day 4 (val)', y4, np.load('work_c5/r102_bb_val_tau0.npy').astype(float), {k: np.load(D + f).astype(float) for k, f in (('f24', 'r101_f24_b14_va.npy'), ('bu03', 'r101_f24_b14_bua0.3_va.npy'), ('jb015bu03', 'r101_f24_b14_bua0.3_jbua0.15_va.npy'))})
O = 'docs/LOOP_magpie/out/'; ri = np.load(O + 'magpie_d6_rows.npy'); y6 = T['r_click'][ri].astype(int)
run('day 6', y6, np.load(O + 'magpie_d6_r102.npy').astype(float), {k: np.load(O + f'magpie_d6_{k}.npy').astype(float) for k in ('f24', 'bu03', 'jb015bu03')})
