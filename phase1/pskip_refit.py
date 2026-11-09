import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
exec(open("pskip_exp.py", encoding="utf-8").read().split('print("--- probability-weighted skips')[0])
U1 = Qsum - Qp                        # skip-updated (unscaled) user evidence from iteration 1
def model(th):
    b, s_, g_, c_ = th
    A = ive(d / 2, np.maximum(s_ * icl, 1e-6)) / ive(d / 2 - 1, np.maximum(s_ * icl, 1e-6)); Vx = Vs * A[:, None]
    M = b * U1; kap = np.linalg.norm(M, axis=1)
    a = np.einsum("rd,rd->r", M[rows_u], Vx[it]); nbx = np.linalg.norm(Vx[it], axis=1)
    Z = (log_cd(kap[rows_u]) - log_cd(np.sqrt(np.maximum(kap[rows_u] ** 2 + (b * nbx) ** 2 + 2 * b * a, 1e-12))) + g_ * rep).reshape(-1, 10)
    mx = np.maximum(Z.max(1), c_); ez = np.exp(Z - mx[:, None]); den = ez.sum(1) + np.exp(c_ - mx)
    return float((mx + np.log(den) - np.where(hasv, (Z * Yv).sum(1), c_)).mean()), (ez / den[:, None]).ravel()
print("--- refit with probability-weighted skips ---", flush=True)
th0 = np.array([4.61, 2.55, 0.167, 2.77]); n0, p0 = model(th0); print(f"start nll {n0:.5f} global {roc_auc_score(y, p0):.4f}", flush=True)
r = minimize(lambda t: model(t)[0], th0, method="Nelder-Mead", options=dict(maxiter=150, xatol=1e-3, fatol=1e-6))
n1, p1 = model(r.x)
print(f"refit beta {r.x[0]:.2f}  item_scale {r.x[1]:.2f}  repeat {r.x[2]:.3f}  no-click {r.x[3]:.2f}: nll {n1:.5f} global {roc_auc_score(y, p1):.4f} has-click {roc_auc_score(hasv, p1.reshape(-1, 10).sum(1)):.4f}")
