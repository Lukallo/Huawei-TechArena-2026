import numpy as np
from scipy.stats import norm, rankdata
N = 479090; zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
np.save('work_c5/r116_p2.npy', zb + 0.07 * f24 + 0.02 * r102); np.save('work_c5/r116_p4.npy', zb + 0.07 * f24 + 0.04 * r102)
