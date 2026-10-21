import numpy as np

T = dict(np.load("data/train.npz"))
E = dict(np.load("data/eval.npz", allow_pickle=False))
y = T["r_click"]; ev = T["r_ev"]
nE = len(T["e_ts"])
print("train rows", len(y), "events", nE, "ctr", y.mean())
clk_per_ev = np.bincount(ev, weights=y, minlength=nE)
print("events with click:", (clk_per_ev > 0).mean(), "max clicks/event", clk_per_ev.max())
print("rows per event", np.unique(np.bincount(ev), return_counts=True))
print("users train", len(np.unique(T["e_user"])), "events/user median", np.median(np.bincount(T["e_user"])[np.unique(T["e_user"])]))
print("eval users", len(np.unique(E["e_user"])), "in train", np.isin(np.unique(E["e_user"]), T["e_user"]).mean())
hl = np.diff(T["h_off"]); print("train hist len dist", np.bincount(hl)[:3], "mean", hl.mean(), "eval empty", (np.diff(E["h_off"]) == 0).mean())
items_tr = np.unique(T["r_item"]); print("cand items train", len(items_tr), "eval cand in train", np.isin(E["r_item"], items_tr).mean())
# candidate in history?
off = T["h_off"]
import random
idx = np.random.default_rng(0).choice(len(y), 300000, replace=False)
inh = np.array([T["r_item"][r] in set(T["h_item"][off[ev[r]]:off[ev[r]+1]].tolist()) for r in idx])
print("frac cand in history", inh.mean(), "ctr in hist", y[idx][inh].mean(), "ctr not", y[idx][~inh].mean())
# per day ctr
day = (T["e_ts"][ev] - 1737331200) // 86400
for d in range(7):
    m = day == d; print("day", d, m.sum(), y[m].mean())
for tb in range(4):
    m = T["e_tb"][ev] == tb; print("tb", tb, m.sum(), y[m].mean())
# item popularity in candidates
cnt = np.bincount(T["r_item"]); c = cnt[cnt > 0]
print("item impr quantiles", np.percentile(c, [0, 25, 50, 75, 99, 100]))
# events per user in eval: ts vs cutoff
print("eval ts range", (E["e_ts"].min() - 1737936000) / 3600, (E["e_ts"].max() - 1737936000) / 3600, "hours after cutoff")
