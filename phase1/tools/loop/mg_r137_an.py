# R137 (magpie): Monte-Carlo variance of the F24 offset. 10 IS runs at K=96 (seeds 0-9) and 3 at K=384; columns = std(log mean p)
# over n runs. Report seed-to-seed agreement, MC noise as a share of the column sd, standalone AUC, and the SWAP on the stand-in
# base (combo9 probit-rank + 0.02 R102 + 0.07 f24_x), 4 event folds, plus a 1000-event bootstrap of avg10 - single.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
D = 'work_c5/r101/'; Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
std = lambda v: (v - v.mean()) / v.std(); col = lambda P: std(np.log(np.mean(P, 0) + 1e-12))
P96 = np.array([np.load(f'{D}r101_raw_c3.5_r137k96s{s}_p.npy').astype(np.float64) for s in range(10)])
P384 = np.array([np.load(f'{D}r101_raw_c3.5_r137k384s{s}_p.npy').astype(np.float64) for s in range(3)])
ref = np.load(f'{D}r101_f24_b14_va.npy').astype(float)
f1 = [std(np.log(p + 1e-12)) for p in P96]
print(f'seed 0 vs the stored r101_f24_b14 column: max |diff| {np.abs(f1[0] - ref).max():.2e}')
C = np.corrcoef(np.array(f1)); print(f'K96 single runs: pairwise corr mean {C[np.triu_indices(10, 1)].mean():.5f} min {C[np.triu_indices(10, 1)].min():.5f}')
L = np.log(P96 + 1e-12); mc = L.std(0, ddof=1) / np.log(P96.mean(0) + 1e-12).std()
print(f'per-row MC sd of log p (one K96 run) in column-sd units: median {np.median(mc):.4f}, 90th {np.percentile(mc, 90):.4f}, 99th {np.percentile(mc, 99):.4f}')
Ev = L.reshape(10, -1, 10).mean(2); mce = Ev.std(0, ddof=1) / Ev.mean(0).std(); print(f'event-mean MC sd (one run) / between-event sd: median {np.median(mce):.4f}, 99th {np.percentile(mce, 99):.4f}')
cols = {'K96 x1': f1[0], 'K96 x3': col(P96[:3]), 'K96 x10': col(P96), 'K384 x1': std(np.log(P384[0] + 1e-12)), 'K384 x3': col(P384), 'all 1344': col(np.concatenate([P96, P384 * 0 + P384]))}
cols['all 1344'] = std(np.log((P96.sum(0) + 4 * P384.sum(0)) / 22 + 1e-12))   # K-weighted mean of the predictives
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float); b0 = zb + 0.02 * r102
def fa(s): return np.array([AUC(y[fold == f], s[fold == f]) for f in range(4)])
a1 = fa(b0 + 0.07 * cols['K96 x1'])
for k, c in cols.items():
    a = fa(b0 + 0.07 * c); print(f'{k:9s} corr vs K96x1 {np.corrcoef(c, cols["K96 x1"])[0, 1]:.5f} vs all {np.corrcoef(c, cols["all 1344"])[0, 1]:.5f} | standalone {AUC(y, c):.5f} | stand-in AUC {AUC(y, b0 + 0.07 * c):.6f}  SWAP vs K96x1 {(a - a1).mean():+.7f} folds {np.round((a - a1) * 1e6).astype(int)}')
# bootstrap the swap (all 1344 vs K96 x1) by events
ev = np.arange(N) // 10; ne = N // 10; rng = np.random.default_rng(0); sA = b0 + 0.07 * cols['all 1344']; sB = b0 + 0.07 * cols['K96 x1']; d = []
for _ in range(300):
    e = rng.integers(0, ne, ne); ix = (e[:, None] * 10 + np.arange(10)).ravel(); d.append(AUC(y[ix], sA[ix]) - AUC(y[ix], sB[ix]))
d = np.array(d); print(f'bootstrap (300 x events) all-1344 minus K96x1: mean {d.mean():+.7f} P(>0) {(d > 0).mean():.2f} p10 {np.percentile(d, 10):+.7f}')
# sensitivity of the offset to MC noise: spread of the stand-in AUC across the 10 single K96 runs
s10 = np.array([AUC(y, b0 + 0.07 * f) for f in f1]); print(f'stand-in AUC across 10 single K96 runs: sd {s10.std(ddof=1):.7f}, range {s10.max() - s10.min():.7f}')
