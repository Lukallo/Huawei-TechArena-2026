import numpy as np
from scipy.special import ive
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
exec(open("posterior_exp.py", encoding="utf-8").read().split("rows_u = ")[0])
rows_u = ue[X.ev_local]; y = X.Y.ravel(); Yv, hasv = X.Y, X.has
icl = np.bincount(X.li, minlength=P.NI).astype(float)
# repeat indicator: candidate is among the event's own last-20 history clicks
H = X.H; Hr = H[X.ev_local]
rep = (Hr == it[:, None]).any(1).astype(np.float64)
def model(th):
    beta, w, sc, g, c0 = th
    Ai = ive(d / 2, np.maximum(sc * icl, 1e-6)) / ive(d / 2 - 1, np.maximum(sc * icl, 1e-6))
    Vi = Vs * Ai[:, None]
    M = beta * (Qsum - w * Qbs); kap = np.linalg.norm(M, axis=1)
    a = np.einsum("rd,rd->r", M[rows_u], Vi[it]); nb = np.linalg.norm(Vi[it], axis=1)
    k2 = np.sqrt(np.maximum(kap[rows_u] ** 2 + (beta * nb) ** 2 + 2 * beta * a, 1e-12))
    Z = (log_cd(kap[rows_u]) - log_cd(k2) + g * rep).reshape(-1, 10)
    mx = np.maximum(Z.max(1), c0); ez = np.exp(Z - mx[:, None]); den = ez.sum(1) + np.exp(c0 - mx)
    nll = float((mx + np.log(den) - np.where(hasv, (Z * Yv).sum(1), c0)).mean())
    return nll, (ez / den[:, None]).ravel()
print("--- joint MLE of the Bayesian choice model ---", flush=True)
th0 = np.array([6.7, 0.1, 2.0, 0.0, 3.9])
print(f"start  {th0}: nll {model(th0)[0]:.5f}  global AUC {roc_auc_score(y, model(th0)[1]):.4f}", flush=True)
r = minimize(lambda t: model(t)[0], th0, method="Nelder-Mead", options=dict(maxiter=250, xatol=1e-3, fatol=1e-6))
nll, p = model(r.x)
print(f"fitted beta {r.x[0]:.2f}  skip_w {r.x[1]:.3f}  item_scale {r.x[2]:.2f}  repeat_gamma {r.x[3]:.3f}  no-click {r.x[4]:.2f}", flush=True)
print(f"fitted: nll {nll:.5f}  global AUC {roc_auc_score(y, p):.4f}  has-click {roc_auc_score(hasv, p.reshape(-1, 10).sum(1)):.4f}", flush=True)
