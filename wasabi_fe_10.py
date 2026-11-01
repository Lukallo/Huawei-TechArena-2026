"""Fresh-eyes diag 10 (Fable): per-user and per-item repeat propensity (is gamma heterogeneous?). Pre-C repeat
impressions = train rows before C whose candidate is in the event's own history. Per user and per item: repeat
impressions and repeat clicks, shrunk CTR, plus the same for non-repeat impressions (control for overall propensity).
Residual over the r6_rg blend on VAL_DAY=4 (all rows; the columns are NaN-free with prior fill), and a split-half
reliability check of the per-user repeat CTR (does it replicate across odd/even pre-C events beyond overall CTR?).
"""
import json
import time

import numpy as np
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score as AUC
import lightgbm as lgb

t0 = time.time()
T0, DAY = 1737331200, 86400
C = T0 + 4 * DAY
T = dict(np.load("data/train.npz")); P = dict(np.load("data/pool/pool_r6_rg.npz"))
W = json.load(open("data/pool/pool_r6_rg.json"))["weights"]
NI = 50000; NU = int(np.load("data/meta.npz")["n_users"])
r_ev, r_item, r_click = T["r_ev"], T["r_item"], T["r_click"].astype(np.float64)
e_user, e_ts, h_off, h_item = T["e_user"], T["e_ts"], T["h_off"], T["h_item"]
# in-history flag for every train row (own history)
ne = len(e_ts)
hk = np.unique(np.repeat(np.arange(ne, dtype=np.int64), np.diff(h_off)) * NI + h_item)
rk = r_ev.astype(np.int64) * NI + r_item
j = np.minimum(np.searchsorted(hk, rk), len(hk) - 1); inh = hk[j] == rk
pre = e_ts[r_ev] < C
ru = e_user[r_ev]
print(f"rows in own history: all {inh.mean():.4f}, pre-C {inh[pre].mean():.4f}; ctr rep {r_click[pre & inh].mean():.4f} "
      f"non-rep {r_click[pre & ~inh].mean():.4f}  [{time.time()-t0:.0f}s]", flush=True)


def rate(idx_key, m, size, k=5):
    n_ = np.bincount(idx_key[m], minlength=size).astype(float); c_ = np.bincount(idx_key[m], weights=r_click[m], minlength=size)
    g = c_.sum() / max(n_.sum(), 1)
    return (c_ + k * g) / (n_ + k), n_


u_rep, u_nrep = rate(ru, pre & inh, NU); u_non, _ = rate(ru, pre & ~inh, NU)
i_rep, i_nrep = rate(r_item, pre & inh, NI); i_non, _ = rate(r_item, pre & ~inh, NI)
# split-half reliability of user repeat CTR (odd/even events), partial on non-repeat CTR
odd = (r_ev % 2 == 1)
a, na = rate(ru, pre & inh & odd, NU, k=0.0001); b, nb = rate(ru, pre & inh & ~odd, NU, k=0.0001)
ao, _ = rate(ru, pre & ~inh & odd, NU); bo, _ = rate(ru, pre & ~inh & ~odd, NU)
ok = (na >= 5) & (nb >= 5)
print(f"users with >=5 repeat imps in both halves: {ok.sum():,}; split-half corr repeat CTR {spearmanr(a[ok], b[ok])[0]:.3f}; "
      f"non-repeat CTR halves {spearmanr(ao[ok], bo[ok])[0]:.3f}; repeat-vs-nonrep cross {spearmanr(a[ok], bo[ok])[0]:.3f}", flush=True)
R = P["va_rowidx"]; y = P["y_va"].astype(np.int8); n = len(R)
s = np.zeros(n)
for k, w in W.items():
    s += w * rankdata(P["va_" + k]) / n
z0 = norm.ppf(rankdata(s) / (n + 1))
vu = ru[R]; vi = r_item[R]; vrep = inh[R].astype(float)
cols = [vrep, u_rep[vu], np.log1p(u_nrep[vu]), u_non[vu], i_rep[vi], np.log1p(i_nrep[vi]), i_non[vi],
        vrep * (u_rep[vu] - u_non[vu]), vrep * (i_rep[vi] - i_non[vi])]
fold = (vu.astype(np.int64) * 2654435761 % 1000003) % 2; quart = (vu.astype(np.int64) * 40503 % 1000033) % 4


def run(cs, seeds=(0, 1)):
    X = np.column_stack([z0] + cs).astype(np.float32); zz = np.zeros(n)
    for sd in seeds:
        prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=1000, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4, seed=sd)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            mdl = lgb.train(prm, lgb.Dataset(X[tr], y[tr], init_score=z0[tr]), 250)
            zz[te] += (mdl.predict(X[te], raw_score=True) + z0[te]) / len(seeds)
    return zz


zc = run([vrep]); ac = AUC(y, zc)
za = run(cols); d = AUC(y, za) - ac
dq = [AUC(y[quart == q], za[quart == q]) - AUC(y[quart == q], zc[quart == q]) for q in range(4)]
mr = vrep == 1
print(f"control {ac:.5f}; repeat-propensity arm {d:+.5f} quarters {[round(v, 5) for v in dq]}; on repeat rows AUC "
      f"{AUC(y[mr], zc[mr]):.4f} -> {AUC(y[mr], za[mr]):.4f}  [{time.time()-t0:.0f}s]", flush=True)
