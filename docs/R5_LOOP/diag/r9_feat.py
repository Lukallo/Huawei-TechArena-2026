# Discoverer round 9 (audit): RATES normalisation of u_exp_clicks. pipeline.py divides it by d_log = days since the
# first warm-up click (14 + d), but it sums expected clicks over LOGGED events only, which start at T0 (d days). So
# its median scales as d / (14 + d) across cutoffs (0.066 at day 1, 0.236 at val day 4, 0.336 at eval): a
# cutoff-confounded column. Exact fix from the cache: x * d_log / d_tr. Same r8/r9 frame (30% users, pt2tsn24).
import sys, time
import numpy as np, lightgbm as lgb
t0 = time.time(); DAY, T0 = 86400, 1737331200
T = np.load('data/train.npz'); E = np.load('data/eval.npz'); pre = 'data/spec/pt2tsn24_'
L0 = min(T['h_ts'].min(), E['h_ts'].min(), T['e_ts'].min())
cols = open(pre + 'cols.txt').read().split('\n'); J = {c: i for i, c in enumerate(cols)}
Rtr = np.load(pre + 'Rtr.npy'); ytr = np.load(pre + 'ytr.npy'); Xm = np.load(pre + 'Xtr.npy', mmap_mode='r')
ets = T['e_ts'][T['r_ev'][Rtr]]; blk = np.zeros(len(Rtr), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
    blk[s:] = b + 1
u = T['e_user'][T['r_ev'][Rtr]].astype(np.int64); FR = 0.3
sel = np.flatnonzero((u * 2654435761 % 1000003) % 1000 < FR * 1000); X0 = np.asarray(Xm[sel]); y = ytr[sel]; ctr = T0 + blk[sel] * DAY
Xva0 = np.load(pre + 'Xva.npy'); yva = np.load(pre + 'yva.npy'); cva = T0 + 4 * DAY
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
b_tr = lg(X0[:, J['postU_pclick']]); b_va = lg(Xva0[:, J['postU_pclick']])
ratio = lambda c: ((c - L0) / DAY) / np.maximum((c - T0) / DAY, 0.5)
print(f'L0 = T0 {(L0 - T0) / DAY:+.2f} d; u_exp_clicks factor d_log/d_tr: day1 {ratio(T0 + DAY):.2f} day4 {ratio(cva):.2f} day7 {ratio(T0 + 7 * DAY):.2f}')


# cutoff-confounded raw columns: block medians drift by > 0.25 IQR between cutoff 1 and 3 (relative _dmax/_rk excluded)
DRIFT = []
for j, c in enumerate(cols):
    if c.endswith('_dmax') or c.endswith('_rk') or c == 'postU_pclick':
        continue
    v = X0[:, j]; md = [np.median(v[ctr == T0 + d * DAY]) for d in (1, 2, 3)]
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    if iqr > 0 and abs(md[2] - md[0]) / iqr > 0.25:
        DRIFT.append(c)
print('drifting columns:', DRIFT)
SAVE = {k: (X0[:, J[k]].copy(), Xva0[:, J[k]].copy()) for k in set(DRIFT) | {'u_exp_clicks', 'u_ctr', 'h_pop_mean'}}


def arm(nm):
    # in place on X0 / Xva0 (memory); a dropped column becomes all-NaN, which LightGBM never splits on
    for k, (a, b) in SAVE.items():
        X0[:, J[k]] = a; Xva0[:, J[k]] = b
    ue = J['u_exp_clicks']; uc = J['u_ctr']
    if nm in ('uexp_fix', 'both'):
        X0[:, ue] *= ratio(ctr); Xva0[:, ue] *= ratio(cva)
    if nm == 'uexp_drop':
        X0[:, ue] = np.nan; Xva0[:, ue] = np.nan
    if nm in ('uctr_drop', 'both'):
        X0[:, uc] = np.nan; Xva0[:, uc] = np.nan
    if nm == 'hpop_fix':   # log1p of raw cumulative log counts: remove the per-cutoff log(days of log) level
        hp = J['h_pop_mean']; X0[:, hp] -= np.log((ctr - L0) / DAY); Xva0[:, hp] -= np.log((cva - L0) / DAY)
    if nm == 'blocknorm':  # every drifting column divided by (or, if signed, centred on) its own cutoff's median
        for k in DRIFT:
            j = J[k]; pos = X0[:, j].min() >= 0
            for msk_tr, Xa in ((None, Xva0),) + tuple(((ctr == T0 + d * DAY), X0) for d in (1, 2, 3)):
                idx = slice(None) if msk_tr is None else msk_tr
                md = np.median(Xa[idx, j])
                if pos and md > 0:
                    Xa[idx, j] /= md
                else:
                    Xa[idx, j] -= md
    return X0, Xva0


for spec in sys.argv[1].split(','):
    nm, seed = spec.split(':') if ':' in spec else (spec, '1')
    X, Xv = arm(nm)
    if nm == 'base' and seed == '1':
        print(f'u_exp_clicks medians by block: {[float(np.median(X[ctr == T0 + d * DAY, J["u_exp_clicks"]])) for d in (1, 2, 3)]} val {np.median(Xv[:, J["u_exp_clicks"]]):.3f}')
    ds = lgb.Dataset(X, y, init_score=b_tr, params={'feature_pre_filter': False}, free_raw_data=False)
    dv = lgb.Dataset(Xv, yva, reference=ds, init_score=b_va)
    P = dict(objective='binary', bagging_fraction=0.8, bagging_freq=1, metric='auc', verbose=-1, num_threads=4, seed=int(seed),
             num_leaves=31, min_data_in_leaf=300, feature_fraction=0.4, learning_rate=0.03, lambda_l2=10); ev = {}
    lgb.train(P, ds, 1200, valid_sets=[dv], callbacks=[lgb.record_evaluation(ev), lgb.early_stopping(200, verbose=False)])
    c = np.array(ev['valid_0']['auc']); b = c.argmax()
    print(f'{nm:10s} seed {seed}: best {b + 1:4d} AUC {c[b]:.5f}  @300 {c[min(299, len(c) - 1)]:.5f} [{time.time() - t0:.0f}s]', flush=True)
    del X, Xv, ds, dv
print('done')
