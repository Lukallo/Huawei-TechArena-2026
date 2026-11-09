import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
DAY, T0 = 86400, 1737331200; c = T0 + 6 * DAY; NI, NU = 50000, 54456
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
R = np.load("data/ucu_Rva.npy"); y = np.load("data/ucu_yva.npy"); p = np.load("data/ucu_bb_va.npy")
z = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8.npz"); V = z["V"]; Vc = V - V.mean(0)
W = np.linalg.svd(Vc, full_matrices=False)[2][:8]; Vs = Vc @ W.T; Vs /= np.linalg.norm(Vs, axis=1, keepdims=True)
it = T["r_item"][R]; ev = T["r_ev"][R]; us = T["r_user"][R]; te = T["e_ts"][ev]
C = it.reshape(-1, 10); S = np.einsum("ekd,ejd->ekj", Vs[C], Vs[C])
for k in range(10): S[:, k, k] = np.nan
Q = {}
Q["cand_mean_sim_to_others"] = np.nanmean(S, 2).ravel()
Q["cand_max_sim_to_others"] = np.nanmax(S, 2).ravel()
Q["slate_mean_pairwise_sim"] = np.repeat(np.nanmean(S.reshape(len(S), -1), 1), 10)
Q["slate_has_near_duplicate"] = np.repeat((np.nanmax(S.reshape(len(S), -1), 1) > 0.9).astype(float), 10)
off = T["h_off"]; e0 = ev.reshape(-1, 10)[:, 0]
gaps_mean, gaps_cv, burst = np.zeros(len(e0)), np.zeros(len(e0)), np.zeros(len(e0))
for k, e in enumerate(e0):
    ts = T["h_ts"][off[e]:off[e + 1]]
    if len(ts) > 2:
        g = np.diff(ts) / 3600; gaps_mean[k] = g.mean(); gaps_cv[k] = g.std() / (g.mean() + 1e-9); burst[k] = (g < 1).mean()
for n_, a in (("hist_gap_mean_h", gaps_mean), ("hist_gap_cv", gaps_cv), ("hist_burst_frac", burst)): Q[n_] = np.repeat(a, 10)
hu = T["e_user"][np.repeat(np.arange(len(T["e_ts"])), np.diff(off))]
lastclick = np.full(NI, -1, np.int64); m = T["h_ts"] < c; np.maximum.at(lastclick, T["h_item"][m], T["h_ts"][m])
Q["item_hrs_since_any_click"] = np.where(lastclick[it] > 0, (te - lastclick[it]) / 3600, 1e4)
evm = T["e_ts"] < c; rate = np.bincount(T["e_user"][evm], minlength=NU) / 6.0
Q["user_events_per_day"] = rate[us]
res = y - p
print(f"rows {len(y):,}  model AUC {roc_auc_score(y, p):.5f}")
print("--- calibration by bin (actual CTR / predicted) for quantities the model never saw ---")
for n_, v in Q.items():
    qs = np.unique(np.nanpercentile(v, [0, 20, 40, 60, 80, 100]))
    if len(qs) < 3: continue
    b = np.clip(np.digitize(v, qs[1:-1]), 0, len(qs) - 2)
    ratios = [y[b == k].sum() / max(p[b == k].sum(), 1e-9) for k in range(len(qs) - 1)]
    print(f"  {n_:28s} corr(res) {np.corrcoef(res, np.nan_to_num(v))[0, 1]:+.4f}  actual/pred by quintile " + " ".join(f"{r:.3f}" for r in ratios))
Z = np.column_stack([np.nan_to_num(v) for v in Q.values()])
lgt = np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
fold = np.repeat(np.random.default_rng(0).integers(0, 2, len(y) // 10), 10); out = np.zeros(len(y))
for k in (0, 1):
    tr, ts_ = fold != k, fold == k
    mdl = lgb.train(dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=3000, verbose=-1, lambda_l2=50), lgb.Dataset(Z[tr], y[tr], init_score=lgt[tr]), 300)
    out[ts_] = mdl.predict(Z[ts_], raw_score=True) + lgt[ts_]
print(f"residual model with ALL new quantities (2-fold CV): {roc_auc_score(y, p):.5f} -> {roc_auc_score(y, out):.5f}")
