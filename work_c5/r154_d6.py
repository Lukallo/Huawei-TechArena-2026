# R154 day-6 column: posterior sd of P(any) under the R151 posterior fitted at C6, on magpie_d6_rows (== box5_d6_rows).
import numpy as np
v = np.sqrt(np.load('work_c5/r152/r106_evstats_bua0.3_jbua0.15.npz')['var']); x = np.repeat((v - v.mean()) / v.std(), 10)
x = ((x - x.mean()) / x.std()).astype(np.float32); np.save('docs/LOOP_magpie/out/magpie_d6_ppsd.npy', x)
from sklearn.metrics import roc_auc_score as A
T = np.load('data/train.npz'); ri = np.load('docs/LOOP_magpie/out/magpie_d6_rows.npy'); y = T['r_click'][ri].reshape(-1, 10).max(1)
print(len(x), 'event has-click AUC', round(A(y, x[::10]), 4))
