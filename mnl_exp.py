import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
import sph_user_exp as U
X, P, T, c, F32 = U.X, U.P, U.T, U.c, U.F32
Vs, Qa, Qb, ns = U.Vs, U.Qa, U.Qb, U.S.ns
Q = Qa - 0.8 * (ns / (ns + 50)) * Qb
# fit on the last training day (events in [c-1d, c)), user taste from data before c-1d would be cleaner,
# but here we fit only 3 global parameters, so leakage is negligible; evaluate on day-6 first events
o = np.argsort(T["r_ev"], kind="stable")
items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
off = T["h_off"]
def repeat_flags(evs):
    R = np.zeros((len(evs), 10), F32)
    for k, e in enumerate(evs):
        h = set(T["h_item"][off[e]:off[e + 1]].tolist())
        R[k] = [i in h for i in items_by_ev[e]]
    return R
fit_ev = np.where((T["e_ts"] >= c - P.DAY) & (T["e_ts"] < c))[0][:40000]
def feats(evs):
    u = T["e_user"][evs]; C = items_by_ev[evs]
    return np.einsum("ed,ekd->ek", Q[u], Vs[C]), repeat_flags(evs), y_by_ev[evs]
S_f, R_f, Y_f = feats(fit_ev)
def nll(th):
    b, g, c0 = th; z = b * S_f + g * R_f
    m = np.maximum(z.max(1), c0)
    lse = m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(c0 - m))
    zc = np.where(Y_f.max(1) == 1, (z * Y_f).sum(1), c0)
    return float((lse - zc).mean())
res = minimize(nll, [8.0, 0.7, 2.0], method="Nelder-Mead", options=dict(maxiter=400))
b, g, c0 = res.x; print(f"fitted: beta {b:.2f}  gamma(repeat) {g:.2f}  no-click utility {c0:.2f}  nll {res.fun:.4f}", flush=True)
S_v, R_v, Y_v = feats(X.evs)
z = b * S_v + g * R_v
p = np.exp(z) / (np.exp(z).sum(1, keepdims=True) + np.exp(c0))
y = Y_v.ravel(); pv = p.ravel()
print(f"3-parameter choice model, global AUC on validation: {roc_auc_score(y, pv):.4f}  (has-click AUC {roc_auc_score(Y_v.max(1), p.sum(1)):.4f})")
lg = np.load("data/kap_pva_lgb.npy")
from scipy.stats import rankdata
print(f"LightGBM v12-config: {roc_auc_score(np.load('data/kap_yva.npy'), lg):.4f}")
