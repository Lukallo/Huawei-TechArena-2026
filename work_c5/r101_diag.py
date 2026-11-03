# R101 diagnostics per arm (Marsellus 21:58): event has-click Brier of the arm's own predictive P(any) = sum_slate p, and the
# split of the SWAP delta (combo9 + 0.07 col vs combo9 + 0.07 f24) into within-event vs between-event parts; r = d_between / d_total.
import sys, glob, numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); y = Z['y_va'].astype(int); N = len(y); hc = y.reshape(-1, 10).max(1)
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
emean = lambda z: z.reshape(-1, 10).mean(1).repeat(10)
ref_p = np.load('work_c5/r101/r101_raw_c3.5_p.npy').astype(float); ref = zb + 0.07 * std(np.log(ref_p + 1e-12)); a_ref = AUC(y, ref)
print(f'reference = combo9 + 0.07 f24: AUC {a_ref:.5f}; f24 Brier(P(any)) {np.mean((ref_p.reshape(-1, 10).sum(1) - hc) ** 2):.5f}')
for f in sorted(glob.glob('work_c5/r101/r101_raw_*_p.npy')):
    p = np.load(f).astype(float); new = zb + 0.07 * std(np.log(p + 1e-12)); d = AUC(y, new) - a_ref
    dw = AUC(y, new - emean(new) + emean(ref)) - a_ref; db = AUC(y, ref - emean(ref) + emean(new)) - a_ref
    br = np.mean((p.reshape(-1, 10).sum(1) - hc) ** 2)
    r = db / (dw + db) if abs(dw + db) > 1e-9 else float('nan')
    print(f"{f.split('r101_raw_')[1][:-6]:24s} swap d {d:+.6f} | within {dw:+.6f} between {db:+.6f} r {r:+.2f} | Brier {br:.5f}")
