# Discoverer round 9 (audit): what the K28 final cache costs the exposure blend. The eval files of tsfx24e and
# mnlx_tsf_k24 were built on data/final_* = the K28 cache (r9_cachek.py), but their val files and blend weights come
# from K24. Surrogate val predictions for "the same family on K28 features": probit-rank shift by the measured K28 - K24
# difference of the matching non-exposure family (GBDT bag tsf_k28 - tsf_k24; MNL nets mnl_tsf_k28 - k24, seed mean).
import numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score
D, L = 'data', 'data/luka_v94/data'
rk = lambda s: rankdata(s) / (len(s) + 1); pz = lambda s: norm.ppf(rk(s))
mR = np.load(f'{D}/ovn_Rva.npy'); sR = np.load(f'{L}/s4_Rva.npy'); keep = np.isin(mR, sR)
y = np.load(f'{D}/ovn_yva.npy')[keep]
pos_s = {r: i for i, r in enumerate(sR.tolist())}; s_idx = np.array([pos_s[r] for r in mR[keep].tolist()])
for pre in ('pt2tsf24_', 'pt2tsf28_', 'pt2tsx24e_', 'pt2tsn24_', 'pt2tsn28_', 'pt2tsn16_', 'pt2wk12_'):
    assert (np.load(f'{D}/{pre}Rva.npy') == mR).all(), pre
ld = lambda f: np.load(f)[keep]
g24, g28 = ld(f'{D}/pt2tsf24_pva_bag.npy'), ld(f'{D}/pt2tsf28_pva_bag.npy')
n24 = [ld(f'{D}/pt2tsn24_mnl_tsf_k24_va_seed{s}.npy') for s in (0, 1)]
n28 = [ld(f'{D}/pt2tsn28_mnl_tsf_k28_va_seed{s}.npy') for s in (0, 1)]
dG = pz(g28) - pz(g24); dN = np.mean([pz(a) - pz(b) for a, b in zip(n28, n24)], 0)
fam = {'tsfx24e': ld(f'{D}/pt2tsx24e_pva_bag.npy'), 'mnlx': ld(f'{D}/pt2tsx24e_mnlx_tsf_k24_va_seed0.npy'),
       'mnl_tsf_k16_s1': ld(f'{D}/pt2tsn16_mnl_tsf_k16_va_seed1.npy'), 'mnl_warm_k12_s0': ld(f'{D}/pt2wk12_mnl_warm_k12_va_seed0.npy'),
       'L_mnlsf_k20': np.load(f'{L}/s4sf_k20_mnlsf_va_seed0.npy')[s_idx]}
print(f'GBDT bag K24 {roc_auc_score(y, g24):.5f} K28 {roc_auc_score(y, g28):.5f}; nets K24 '
      f'{np.mean([roc_auc_score(y, a) for a in n24]):.5f} K28 {np.mean([roc_auc_score(y, a) for a in n28]):.5f}')
sur = dict(fam); sur['tsfx24e'] = pz(fam['tsfx24e']) + dG; sur['mnlx'] = pz(fam['mnlx']) + dN
for k in ('tsfx24e', 'mnlx'):
    print(f'{k}: val (K24, as weighted) {roc_auc_score(y, fam[k]):.5f}  surrogate on K28 {roc_auc_score(y, sur[k]):.5f}')
W = {'tsfx24e': 19, 'mnlx': 15, 'mnl_tsf_k16_s1': 3, 'mnl_warm_k12_s0': 4, 'L_mnlsf_k20': 7}   # r5b_blend_small full-val
bl = lambda F: sum(W[k] * rk(F[k]) for k in W)
a, b = roc_auc_score(y, bl(fam)), roc_auc_score(y, bl(sur))
nE = len(y) // 10; rng = np.random.default_rng(0); A, B = bl(fam), bl(sur); d = []
for _ in range(200):
    r = (rng.integers(0, nE, nE)[:, None] * 10 + np.arange(10)).ravel(); d.append(roc_auc_score(y[r], B[r]) - roc_auc_score(y[r], A[r]))
print(f'blend (fixed weights) as validated {a:.5f}; with both exposure families on K28 {b:.5f}: {b - a:+.5f} '
      f'[{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]')
