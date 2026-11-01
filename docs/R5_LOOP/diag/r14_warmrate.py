# Discoverer round 14, idea A: has-click propensity from the warm-up click DENSITY (label-free w.r.t. train labels:
# warm-up clicks / user event rate). Residual logistic over probit(rank(r6_kl24 val)), 4 folds by user. VAL_DAY=4.
import numpy as np, time
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY
D = 'data'
T = dict(np.load(f'{D}/train.npz')); E = dict(np.load(f'{D}/eval.npz'))
NU = int(np.load(f'{D}/meta.npz')['n_users'])
mR = np.load(f'{D}/ovn_Rva.npy'); sR = np.load(f'{D}/luka_v94/data/s4_Rva.npy'); keep = np.isin(mR, sR)
R = mR[keep]; y = np.load(f'{D}/ovn_yva.npy')[keep].astype(int)
p = np.load(f'{D}/r6_kl24_va.npy'); assert len(p) == len(R)
assert (T['r_click'][R] == y).all()
ev = T['r_ev'][R]; u = T['e_user'][ev]
z0 = norm.ppf(rankdata(p) / (len(p) + 1))
print('base AUC', AUC(y, p), f'[{time.time()-t0:.0f}s]', flush=True)
# --- per-user stats as of C
ets, eu = T['e_ts'], T['e_user']
pre = ets < C
n_ev = np.bincount(eu[pre], minlength=NU).astype(float)
evclk = np.bincount(T['r_ev'], weights=T['r_click'], minlength=len(ets)) > 0
n_hc = np.bincount(eu[pre], weights=evclk[pre], minlength=NU)
first_ts = np.full(NU, np.inf); np.minimum.at(first_ts, eu, ets.astype(float))
# history of the user's first train event (earliest event); warm-up clicks visible in it
o = np.lexsort((ets, eu)); fe = o[np.r_[True, eu[o][1:] != eu[o][:-1]]]
fu = eu[fe]
hl = T['h_off'][fe + 1] - T['h_off'][fe]
h0 = np.array([T['h_ts'][T['h_off'][e]] if n > 0 else np.nan for e, n in zip(fe, hl)])
W0 = T0 - 14 * DAY
span = np.where(hl < 20, (first_ts[fu] - W0) / DAY, (first_ts[fu] - h0) / DAY)
nclk = np.where(hl < 20, hl, hl - 1).astype(float)
rate_w = np.full(NU, np.nan); rate_w[fu] = nclk / np.maximum(span, 0.05)
trunc = np.zeros(NU); trunc[fu] = (hl == 20)
# event rate from pre-C train events (per day, window T0..C)
lam = (n_ev + 0.5) / 4.0
pw = rate_w / lam
ok = np.isfinite(pw[u])
print(f'val rows {len(y):,}; users with first-event history info {ok.mean():.3f}; trunc share {trunc[u].mean():.3f}')
ev_ids, ev_first = np.unique(ev, return_index=True)
yev = np.bincount(np.searchsorted(ev_ids, ev), weights=y) > 0
ue = u[ev_first]
pw_e = pw[ue]; m = np.isfinite(pw_e)
hc_rate = (n_hc + 2 * 0.63) / (n_ev + 2)
print('event has-click AUC: warm density', AUC(yev[m], pw_e[m]), ' train has-click rate', AUC(yev, hc_rate[ue]),
      ' blend sum-rank', AUC(yev, np.bincount(np.searchsorted(ev_ids, ev), weights=z0)))
for lo, hi in [(0, 1), (1, 4), (4, 10), (10, 999)]:
    s = (n_ev[ue] >= lo) & (n_ev[ue] < hi) & m
    if s.sum() > 500:
        print(f'  n_ev[{lo},{hi}) events {s.sum():6d}: warm {AUC(yev[s], pw_e[s]):.4f}  train {AUC(yev[s], hc_rate[ue][s]) if lo>0 else float("nan"):.4f}')
# residual logistic, 4 folds by user
lp = np.log(np.clip(np.nan_to_num(pw[u], nan=np.nanmedian(pw)), 1e-3, 1e3))
cols = {'z': z0, 'lpw': lp, 'lpw_tr': lp * trunc[u], 'tr': trunc[u], 'miss': (~ok).astype(float),
        'lnev': np.log1p(n_ev[u]), 'lhc': np.log(hc_rate[u] / (1 - hc_rate[u]))}
def cv(names):
    X = np.c_[tuple(cols[n] for n in names)]
    out = np.zeros(len(y)); f = (u.astype(np.int64) * 2654435761 % 1000003) % 4
    for k in range(4):
        tr, te = f != k, f == k
        mdl = LogisticRegression(C=10, max_iter=500).fit(X[tr], y[tr]); out[te] = mdl.decision_function(X[te])
    return out
b = cv(['z']); a0 = AUC(y, b)
rng = np.random.default_rng(0); evu = np.unique(u)
for names in (['z', 'lnev', 'lhc'], ['z', 'lpw', 'tr', 'miss'], ['z', 'lpw', 'lpw_tr', 'tr', 'miss'], ['z', 'lpw', 'lpw_tr', 'tr', 'miss', 'lnev', 'lhc']):
    s = cv(names); d = AUC(y, s) - a0
    bs = []
    for _ in range(40):
        uu = rng.choice(evu, len(evu)); w = np.bincount(uu, minlength=NU)[u]
        bs.append(AUC(y, s, sample_weight=w) - AUC(y, b, sample_weight=w))
    print(f'{"+".join(names):40s} {d:+.5f} [{np.percentile(bs,2.5):+.5f}, {np.percentile(bs,97.5):+.5f}]', flush=True)
print(f'done {time.time()-t0:.0f}s')
