import numpy as np
from scipy.special import ive
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
import sph_user_exp as U
X, P, T, c, F32 = U.X, U.P, U.T, U.c, U.F32
Vs, ue, it = U.Vs, U.ue, U.it
d = 8
def log_cd(k):   # log normaliser of vMF on S^(d-1): k^(d/2-1) / ((2pi)^(d/2) I_(d/2-1)(k)); ive = I * exp(-k)
    k = np.maximum(k, 1e-6); return (d / 2 - 1) * np.log(k) - (d / 2) * np.log(2 * np.pi) - (np.log(ive(d / 2 - 1, k)) + k)
ns = U.S.ns; cnt = np.bincount(X.lu, minlength=P.NU)[:, None].astype(F32)
Qsum = U.Qa * np.maximum(cnt, 1)                                 # SUM of clicked unit vectors
Qbs = U.Qb * np.maximum(ns, 1)                                   # SUM of skipped unit vectors
rows_u = ue[X.ev_local]; y = X.Y.ravel()
Yv = X.Y; hasv = X.has
for beta in (6.7, 10.0):
    for w in (0.0, 0.1, 0.2):
        M = beta * (Qsum - w * Qbs)                              # kappa * mu of the posterior (uniform prior)
        kap = np.linalg.norm(M, axis=1)
        a = np.einsum("rd,rd->r", M[rows_u], Vs[it])
        k2 = np.sqrt(np.maximum(kap[rows_u] ** 2 + beta ** 2 + 2 * beta * a, 1e-12))
        pp = log_cd(kap[rows_u]) - log_cd(k2)                    # log E[exp(beta u.v)] under the posterior
        Z = pp.reshape(-1, 10)
        # fit the global no-click utility on validation-free data would be cleaner; here one scalar
        def nll(c0):
            mx = np.maximum(Z.max(1), c0); lse = mx + np.log(np.exp(Z - mx[:, None]).sum(1) + np.exp(c0 - mx))
            return float((lse - np.where(hasv, (Z * Yv).sum(1), c0)).mean())
        c0 = minimize(lambda t: nll(t[0]), [3.0], method="Nelder-Mead").x[0]
        mx = np.maximum(Z.max(1), c0); den = np.exp(Z - mx[:, None]).sum(1) + np.exp(c0 - mx)
        p = (np.exp(Z - mx[:, None]) / den[:, None]).ravel()
        print(f"posterior-predictive choice model beta={beta} skip_w={w}: global AUC {roc_auc_score(y, p):.4f}  within {X.within_auc(pp):.4f}  has-click {roc_auc_score(hasv, p.reshape(-1, 10).sum(1)):.4f}", flush=True)
print("(point-estimate 3-parameter model was: global 0.8159, has-click 0.6013)")
