# Discoverer round 8, angle 2: is the rank-averaged Caruana blend the best combiner for global AUC? Pool = r5b_blend_small.py's
# 7 families on VAL_DAY=4 (kept rows). Held-out 2x2 event folds. Arms: rank blend (production), probit-rank blend (same
# weights), Caruana on probit ranks, logistic stack on probit ranks, LightGBM stacker with event-level context
# (cross-model event P(any) spread, event LSE, h_len, delay, u_imp), and a share x P(any) recombination.
import numpy as np, lightgbm as lgb, time
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import LogisticRegression
t0 = time.time(); D, L = 'data', 'data/luka_v94/data'
rk = lambda s: rankdata(s) / (len(s) + 1)
mR = np.load(f'{D}/ovn_Rva.npy'); sR = np.load(f'{L}/s4_Rva.npy'); keep = np.isin(mR, sR)
y = np.load(f'{D}/ovn_yva.npy')[keep]
pos_s = {r: i for i, r in enumerate(sR.tolist())}; s_idx = np.array([pos_s[r] for r in mR[keep].tolist()])
fams = {
    'tsfx24e': np.load(f'{D}/pt2tsx24e_pva_bag.npy')[keep],
    'mnlx_tsf_k24_s0': np.load(f'{D}/pt2tsx24e_mnlx_tsf_k24_va_seed0.npy')[keep],
    'mnl_tsf_k16_s1': np.load(f'{D}/pt2tsn16_mnl_tsf_k16_va_seed1.npy')[keep],
    'mnl_warm_k12_s0': np.load(f'{D}/pt2wk12_mnl_warm_k12_va_seed0.npy')[keep],
    'L_mnlsf_k20': np.load(f'{L}/s4sf_k20_mnlsf_va_seed0.npy')[s_idx],
    'tsf_k20': np.load(f'{D}/pt2tsf20_pva_bag.npy')[keep],
    'tsf_k24': np.load(f'{D}/pt2tsf24_pva_bag.npy')[keep]}
names = list(fams); R = np.column_stack([rk(fams[n]) for n in names]); Z = norm.ppf(R)
assert len(y) % 10 == 0; nE = len(y) // 10; Y = y.reshape(nE, 10)
cols = open(f'{D}/ovn_cols.txt').read().split('\n'); Xo = np.load(f'{D}/ovn_Xva.npy', mmap_mode='r')
ctx = {c: np.asarray(Xo[:, cols.index(c)])[keep] for c in ('h_len', 'hrs_since_cut', 'u_imp') if c in cols}
print('pool', {n: round(AUC(y, R[:, j]), 5) for j, n in enumerate(names)}, 'ctx', list(ctx), f'[{time.time()-t0:.0f}s]', flush=True)
def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        b = max(range(X.shape[1]), key=lambda j: AUC(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[b] += 1; cur = (cur * t + X[:, b]) / (t + 1)
    return cnt / cnt.sum()
# event-level context: per model event LSE of probit score; spread across models of the event's mean
Ze = Z.reshape(nE, 10, -1); lse = np.log(np.exp(Ze).sum(1))                       # nE x M
evf = np.column_stack([lse.mean(1), lse.std(1), Ze.std(2).mean(1)])
ctxr = np.column_stack([v for v in ctx.values()]) if ctx else np.zeros((len(y), 0))
res = {k: [] for k in ('rank Caruana (prod)', 'probit, same w', 'probit Caruana', 'logistic stack', 'LGB stack + context', 'share(blend) x P(any)(best-has)')}
rng = np.random.default_rng(0)
for rep in range(2):
    h = rng.random(nE) < 0.5
    for trE in (h, ~h):
        tr = np.repeat(trE, 10); te = ~tr
        w = caruana(R[tr], y[tr]); res['rank Caruana (prod)'].append(AUC(y[te], R[te] @ w))
        res['probit, same w'].append(AUC(y[te], Z[te] @ w))
        w2 = caruana(Z[tr], y[tr]); res['probit Caruana'].append(AUC(y[te], Z[te] @ w2))
        lr = LogisticRegression(C=1.0, max_iter=500).fit(Z[tr], y[tr]); res['logistic stack'].append(AUC(y[te], lr.decision_function(Z[te])))
        F = np.column_stack([Z, np.repeat(evf, 10, 0), ctxr])
        b = lgb.train(dict(objective='binary', learning_rate=0.05, num_leaves=15, min_data_in_leaf=2000, verbose=-1, num_threads=4,
                           feature_fraction=0.8), lgb.Dataset(F[tr], y[tr], init_score=(Z[tr] @ w)), 300)
        res['LGB stack + context'].append(AUC(y[te], b.predict(F[te], raw_score=True) + Z[te] @ w))
        # recombination: within-event softmax shares of the blend, P(any) from the model with the best has-click AUC
        sb = (Z @ w).reshape(nE, 10); sh = np.exp(sb - sb.max(1, keepdims=True)); sh /= sh.sum(1, keepdims=True)
        hc = Y.sum(1) > 0; best = max(range(len(names)), key=lambda j: AUC(hc[trE], lse[trE, j]))
        pa = 1 / (1 + np.exp(-(lse[:, best] - np.median(lse[:, best]))))
        res['share(blend) x P(any)(best-has)'].append(AUC(y[te], (sh * pa[:, None]).ravel()[te]))
        print(f'  fold done: ' + '  '.join(f'{k[:14]} {v[-1]:.5f}' for k, v in res.items()) + f'  best-has {names[best]} [{time.time()-t0:.0f}s]', flush=True)
b0 = np.array(res['rank Caruana (prod)'])
for k, v in res.items():
    d = np.array(v) - b0; print(f'{k:34s} {np.mean(v):.5f}  vs prod {d.mean():+.5f}  folds {np.round(d, 5)}')
# has-click AUC of each model's event LSE, and of the blend
hc = Y.sum(1) > 0
print('has-click AUC by model (event LSE of probit rank):', {n: round(AUC(hc, lse[:, j]), 4) for j, n in enumerate(names)})
print('done', time.time() - t0)
