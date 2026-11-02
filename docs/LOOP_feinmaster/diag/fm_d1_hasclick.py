# fm-discoverer D1b: is there any event-level (has-click) information left in the pool that the rank blend does not
# already use? The MNL nets and rglgb are probabilities (median 0.033), so P(any) = sum_i p_i is available per family.
# Candidates z (event-level, repeated over the 10 rows): log sum p (mnl mean, rglgb), logsumexp of the blend probit,
# and the MNL-minus-GBDT has-click disagreement. Gate: probit(rank(blend)) + g * z, g fitted on one event half and
# scored on the other (2 folds x 3 repeats). Pool-only, < 1 GB, ~2 min.
import numpy as np, time
from scipy.stats import rankdata, norm
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time()
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
z = np.load((_FMP + "/pool_r6_rg.npz"))
y = z['y_va'].astype(np.int8); n = len(y); E = n // 10
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
rk = lambda v: rankdata(v) / len(v)
blend = rk(sum(W0[k] * rk(z[f'va_{k}']) for k in W0))
hc = y.reshape(E, 10).sum(1)
pb = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6)).reshape(E, 10)
prob = {k: z[f'va_{k}'].astype(np.float64).reshape(E, 10) for k in ['mnlx_lsf_k24_seed0', 'mnlx_tsf_k16_seed0', 'mnlx_tsf_k20_seed0', 'mnlx_warm_k12_seed0', 'rglgb']}
S_mnl = np.mean([prob[k].sum(1) for k in prob if k != 'rglgb'], axis=0)
S_rg = prob['rglgb'].sum(1)
print(f'blend {AUC(y, blend):.5f}; event has-click AUC: sum p (mnl mean) {AUC(hc, S_mnl):.5f}, sum p (rglgb) {AUC(hc, S_rg):.5f}, '
      f'lse(blend probit) {AUC(hc, logsumexp(pb, 1)):.5f}, mean of both sums {AUC(hc, rk(S_mnl)+rk(S_rg)):.5f}')
# does sum p carry has-click info beyond the blend's own lse?  (event-level logistic, cross-fit)
from sklearn.linear_model import LogisticRegression
Z_ev = np.column_stack([logsumexp(pb, 1), np.log(S_mnl), np.log(S_rg), pb.max(1), pb.mean(1)])
Z_ev = (Z_ev - Z_ev.mean(0)) / Z_ev.std(0)
rng = np.random.default_rng(0); perm = rng.permutation(E); h = [perm[:E // 2], perm[E // 2:]]
for cols, nm in [([0], 'lse only'), ([0, 1, 2], 'lse + log sums'), ([0, 1, 2, 3, 4], 'all 5')]:
    a = []
    for f in range(2):
        m = LogisticRegression(C=1.0).fit(Z_ev[h[f]][:, cols], hc[h[f]]); a.append(AUC(hc[h[1 - f]], m.decision_function(Z_ev[h[1 - f]][:, cols])))
    print(f'  event has-click AUC, cross-fit logistic on {nm}: {np.mean(a):.5f}')

cands = {'log_sum_p_mnl': np.log(S_mnl), 'log_sum_p_rglgb': np.log(S_rg), 'lse_blend': logsumexp(pb, 1),
         'mnl_minus_rg': np.log(S_mnl) - np.log(S_rg), 'log_sum_p_mnl_minus_lse': np.log(S_mnl) - logsumexp(pb, 1),
         'noise': rng.normal(size=E)}
base_row = pb.ravel()
print('residual gate probit(rank(blend)) + g*z, g from the other event half; held-out delta (6 half-folds):')
gams = np.r_[-0.3:0.31:0.05]
for nm, v in cands.items():
    zz = np.repeat((v - v.mean()) / v.std(), 10)
    d = []
    for rep in range(3):
        perm = rng.permutation(E); halves = [perm[:E // 2], perm[E // 2:]]
        for f in range(2):
            tr = (halves[f][:, None] * 10 + np.arange(10)).ravel(); te = (halves[1 - f][:, None] * 10 + np.arange(10)).ravel()
            g = max(gams, key=lambda g: AUC(y[tr], base_row[tr] + g * zz[tr]))
            d.append(AUC(y[te], base_row[te] + g * zz[te]) - AUC(y[te], base_row[te]))
    print(f'  {nm:26s} {np.mean(d):+.5f} [{min(d):+.5f}, {max(d):+.5f}]  (full-val curve: ' + ' '.join(f'{g:+.2f}:{AUC(y, base_row + g*zz)-AUC(y, blend):+.5f}' for g in [-0.2, -0.1, 0.1, 0.2]) + ')')
print(f'done [{time.time()-t0:.0f}s]')
