"""Blind-spot test: do item time dynamics (age, recent exposure, popularity trend) explain the model's residuals?"""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); NI = 50000; DAY, T0 = 86400, 1737331200; c = T0 + 6 * DAY
Rva = np.load("data/psk_Rva.npy"); y = np.load("data/psk_yva.npy"); p = np.load("data/psk_bb_va.npy")
r_ts = T["e_ts"][T["r_ev"]]
it = T["r_item"][Rva]; tv = r_ts[Rva]
# item first appearance: earliest click anywhere in any history (warm-up included) or earliest impression
hist_first = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(hist_first, T["h_item"], T["h_ts"]); np.minimum.at(hist_first, E["h_item"], E["h_ts"])
imp_first = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(imp_first, T["r_item"], r_ts)
first = np.minimum(hist_first, imp_first)
age_d = (tv - first[it]) / DAY
print("item age at validation event (days) quantiles:", np.round(np.percentile(age_d, [1, 10, 50, 90, 99]), 2))
print("items whose first appearance is inside the training period:", int(((first >= T0) & (first < c)).sum()), "of", NI)
m = r_ts < c
for w in (1, 3):
    mm = m & (r_ts >= c - w * DAY)
    cnt = np.bincount(T["r_item"][mm], minlength=NI).astype(float)
    clk = np.bincount(T["r_item"][mm], weights=T["r_click"][mm], minlength=NI)
    print(f"recent {w}d exposure: corr(residual, exposure) {np.corrcoef(y - p, cnt[it])[0, 1]:+.4f}  corr(residual, recent CTR) {np.corrcoef(y - p, (clk[it] + 1) / (cnt[it] + 16))[0, 1]:+.4f}")
print(f"corr(residual, item age) {np.corrcoef(y - p, age_d)[0, 1]:+.4f}")
# CTR by item-age bucket: actual vs model
for a, b in ((0, 3), (3, 7), (7, 14), (14, 1e9)):
    mm = (age_d >= a) & (age_d < b)
    if mm.sum() > 1000: print(f"  item age {a}-{b}d: n={mm.sum():7d}  CTR {y[mm].mean():.4f}  model {p[mm].mean():.4f}")
# does adding age + recent exposure to a residual model help? (2-fold CV by event)
ne = len(y) // 10; fold = np.repeat(np.random.default_rng(0).integers(0, 2, ne), 10)
lgt = np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
cnt1 = np.bincount(T["r_item"][m & (r_ts >= c - DAY)], minlength=NI).astype(float)[it]
Z = np.column_stack([age_d, cnt1, np.log1p(first[it] - first.min())])
out = np.zeros(len(y))
for k in (0, 1):
    tr, te = fold != k, fold == k
    mdl = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=2000, verbose=-1), lgb.Dataset(Z[tr], y[tr], init_score=lgt[tr]), 200)
    out[te] = mdl.predict(Z[te], raw_score=True) + lgt[te]
print(f"model AUC {roc_auc_score(y, p):.5f} -> with item-time residual model {roc_auc_score(y, out):.5f}")
