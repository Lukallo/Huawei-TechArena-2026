import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
exec(open("pskip_refit.py", encoding="utf-8").read().split('print("--- refit with')[0])
HT = X.HT; HTr = HT[X.ev_local]; te_r = T["e_ts"][X.evs][X.ev_local]
match = Hr == it[:, None]
cnt = match.sum(1).astype(np.float64)
last_age = np.where(match.any(1), (te_r - np.where(match, HTr, 0).max(1)) / 86400.0, 0.0)
ages = np.where(match, (te_r[:, None] - HTr) / 86400.0, np.inf)
def build(loo):
    # user evidence, optionally leaving out the candidate's own clicks (removes the taste/repeat confound)
    Ub = U1[rows_u].copy()
    if loo:
        # occurrences of this item among the user's clicks in the log (count of (user,item) in click log)
        uik = X.lu.astype(np.int64) * P.NI + X.li; kk, kc = np.unique(uik, return_counts=True)
        q = rows_u.astype(np.int64) * P.NI + it; pos = np.clip(np.searchsorted(kk, q), 0, len(kk) - 1)
        own = np.where(kk[pos] == q, kc[pos], 0).astype(np.float32)
        Ub -= own[:, None] * Vs[it]
    return Ub
def model(th, Ub, form):
    b, s_, c_ = th[:3]; g = th[3:]
    A = ive(d / 2, np.maximum(s_ * icl, 1e-6)) / ive(d / 2 - 1, np.maximum(s_ * icl, 1e-6)); Vx = Vs * A[:, None]
    M = b * Ub; kap = np.linalg.norm(M, axis=1)
    a = np.einsum("rd,rd->r", M, Vx[it]); nbx = np.linalg.norm(Vx[it], axis=1)
    if form == "indicator": R = g[0] * (cnt > 0)
    elif form == "count": R = g[0] * cnt
    elif form == "logcount": R = g[0] * np.log1p(cnt)
    elif form == "ind+count": R = g[0] * (cnt > 0) + g[1] * cnt
    elif form == "decayed": R = g[0] * np.exp(-ages / np.exp(g[1])).sum(1)
    elif form == "ind+age": R = (cnt > 0) * (g[0] - g[1] * np.log1p(last_age))
    Z = (log_cd(kap) - log_cd(np.sqrt(np.maximum(kap ** 2 + (b * nbx) ** 2 + 2 * b * a, 1e-12))) + R).reshape(-1, 10)
    mx = np.maximum(Z.max(1), c_); ez = np.exp(Z - mx[:, None]); den = ez.sum(1) + np.exp(c_ - mx)
    return float((mx + np.log(den) - np.where(hasv, (Z * Yv).sum(1), c_)).mean()), (ez / den[:, None]).ravel()
print("--- repeat bonus forms ---", flush=True)
for loo in (False, True):
    Ub = build(loo)
    for form, g0 in (("indicator", [0.3]), ("count", [0.3]), ("logcount", [0.5]), ("ind+count", [0.2, 0.2]), ("decayed", [0.3, 2.0]), ("ind+age", [0.5, 0.05])):
        th0 = np.array([4.71, 2.25, 2.79] + g0)
        r = minimize(lambda t: model(t, Ub, form)[0], th0, method="Nelder-Mead", options=dict(maxiter=120, xatol=1e-3, fatol=1e-6))
        n, p = model(r.x, Ub, form)
        print(f"loo={str(loo):5s} {form:10s}: nll {n:.5f}  global {roc_auc_score(y, p):.4f}  params {np.round(r.x, 3)}", flush=True)
