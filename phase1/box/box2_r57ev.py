#!/usr/bin/env python3
"""box2 R57b: honest pretest of an EVENT-LEVEL has-click propensity offset over combo13 (house halves, gate.py rng).
Event features (all pre-cut / own-event, no label leak): user pre-cut events, clicks, click rate, hours since cut, dow, hour,
own history length, slate repeats, combo13 event max / mean / sd / top-gap. Head: LightGBM on the train half's events
(target = event has a click); offset = k * standardised logit, k fit on the train half; scored on the test half's rows."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score as A
d = np.load("box/work/box2_r57/r57_rows.npz", allow_pickle=False); y = d["y"].astype(int); s = d["s"]; E = len(s) // 10
T = np.load("data/train.npz"); P = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = P["va_rowidx"].astype(np.int64)
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
r_ev, r_click, e_ts, e_user, h_off = T["r_ev"], T["r_click"], T["e_ts"], T["e_user"].astype(np.int64), T["h_off"]
ev = r_ev[vri][::10]; u = e_user[ev]
pre = e_ts[r_ev] < C4; evp = np.unique(r_ev[pre]); has = np.zeros(len(e_ts), bool); has[r_ev[r_click == 1]] = True
n = pd.Series(1, index=e_user[evp]).groupby(level=0).sum().reindex(u).fillna(0).values
c = pd.Series(has[evp].astype(int), index=e_user[evp]).groupby(level=0).sum().reindex(u).fillna(0).values
last = pd.Series(e_ts[evp], index=e_user[evp]).groupby(level=0).max().reindex(u).values
S = s.reshape(E, 10); Ss = np.sort(S, 1)
inh = (d["cand_in_history"] == "in_history").reshape(E, 10).sum(1)
X = np.column_stack([n, c, (c + 1) / (n + 2), (e_ts[ev] - C4) / 3600, ((e_ts[ev] - T0) // DAY) % 7, (e_ts[ev] % DAY) / 3600,
                     np.diff(h_off)[ev], inh, np.where(np.isnan(last), -1, (e_ts[ev] - np.nan_to_num(last)) / 3600),
                     Ss[:, -1], S.mean(1), S.std(1), Ss[:, -1] - Ss[:, -2]])
names = ["n_pre_ev", "n_pre_clk_ev", "clk_rate_s", "hrs_since_cut", "dow", "hour", "hist_len", "slate_repeats", "hrs_since_last_ev",
         "ev_max", "ev_mean", "ev_sd", "ev_topgap"]
hc = y.reshape(E, 10).max(1); z = (s - s.mean()) / s.std()
rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = rng.random(E) < 0.5; halves += [h, ~h]
prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
           bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=32, seed=0)
for tag, cols in (("user+time only (no combo13 cols)", list(range(9))), ("all incl. combo13 event stats", list(range(13)))):
    dl, ea = [], []
    for tr in halves:
        te = ~tr
        b = lgb.train(prm, lgb.Dataset(X[tr][:, cols], hc[tr]), 300)
        q = b.predict(X[:, cols], raw_score=True); q = (q - q[tr].mean()) / q[tr].std()
        rtr, rte = np.repeat(tr, 10), np.repeat(te, 10)
        k = max((0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6), key=lambda k: A(y[rtr], z[rtr] + k * np.repeat(q, 10)[rtr]))
        dl.append(A(y[rte], z[rte] + k * np.repeat(q, 10)[rte]) - A(y[rte], z[rte])); ea.append((A(hc[te], q[te]), k))
    dl = np.array(dl)
    print(f"[{tag}] event-AUC test {[round(a, 4) for a, _ in ea]} k {[k for _, k in ea]} -> global AUC delta over combo13 "
          f"{dl.mean():+.5f} folds {np.round(dl, 5).tolist()} ({int((dl > 0).sum())}/4)", flush=True)
b = lgb.train(prm, lgb.Dataset(X, hc), 300)
imp = sorted(zip(b.feature_importance("gain"), names), reverse=True)
print("gain:", ", ".join(f"{nm} {g / sum(x for x, _ in imp):.2f}" for g, nm in imp))
