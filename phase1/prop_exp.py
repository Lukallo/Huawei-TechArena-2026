import numpy as np
from sklearn.metrics import roc_auc_score
import taste_exp as X
P, T, c = X.P, X.T, X.c
DAY, T0 = P.DAY, P.T0
ue = T["e_user"][X.evs]; has = X.has
lu, lt = X.lu, X.lt
tmin = lt.min()
# train-period events and clicks per user before c
m_ev = T["e_ts"] < c
ev_u = np.bincount(T["e_user"][m_ev], minlength=P.NU).astype(float)
clk_ev = np.bincount(T["e_user"][m_ev], weights=(np.bincount(T["r_ev"], weights=T["r_click"], minlength=len(T["e_ts"])) > 0)[m_ev], minlength=P.NU)
days_tr = (c - T0) / DAY
rate = (ev_u + 0.5) / days_tr                                   # events per day
wu = np.bincount(lu[lt < T0], minlength=P.NU).astype(float)     # warm-up clicks (14 days)
days_wu = (T0 - tmin) / DAY
first = np.full(P.NU, np.inf); np.minimum.at(first, lu, lt.astype(float))
act_days = np.clip((T0 - np.minimum(first, T0)) / DAY, 1, days_wu)  # warm-up days the user existed
prop_tr = (clk_ev + 0.63 * 5) / (ev_u + 5)
prop_wu = (wu / act_days) / rate
tot_clicks = clk_ev + wu; tot_events = ev_u + rate * act_days
prop_all = (tot_clicks + 0.63 * 5) / (tot_events + 5)
for name, v in [("train-period click rate (u_ctr-like)", prop_tr), ("warm-up clicks / event rate", prop_wu),
                ("combined warm-up + train", prop_all), ("user events per day", rate)]:
    a = roc_auc_score(has.astype(int), v[ue]); print(f"  has-click AUC  {name:40s} {max(a, 1 - a):.4f}")
print("warm-up days per user, quantiles:", np.round(np.percentile(act_days[ue], [10, 50, 90]), 1))
