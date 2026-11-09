import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from joint_vmf import log_joint
exec(open("posterior_fit.py", encoding="utf-8").read().split("def model(th):")[0])
def model_joint(th):
    beta, w, sc, g, c0 = th
    M = beta * (Qsum - w * Qbs); ku = np.linalg.norm(M, axis=1)
    mu = M / np.maximum(ku[:, None], 1e-9)
    t = np.clip(np.einsum("rd,rd->r", mu[rows_u], Vs[it]), -1, 1)
    Z = (log_joint(beta, ku[rows_u], sc * icl[it], t, n_terms=30) + g * rep).reshape(-1, 10)
    mx = np.maximum(Z.max(1), c0); ez = np.exp(Z - mx[:, None]); den = ez.sum(1) + np.exp(c0 - mx)
    return float((mx + np.log(den) - np.where(hasv, (Z * Yv).sum(1), c0)).mean()), (ez / den[:, None]).ravel(), Z.ravel()
print("--- exact joint user+item posterior, MLE ---", flush=True)
th0 = np.array([4.61, 0.029, 2.55, 0.167, 2.77])
nll0, p0, _ = model_joint(th0); print(f"at current params: nll {nll0:.5f} global {roc_auc_score(y, p0):.4f}", flush=True)
r = minimize(lambda t: model_joint(t)[0], th0, method="Nelder-Mead", options=dict(maxiter=200, xatol=1e-3, fatol=1e-6))
nll, p, Z = model_joint(r.x)
print(f"fitted beta {r.x[0]:.2f} skip_w {r.x[1]:.3f} item_scale {r.x[2]:.2f} repeat {r.x[3]:.3f} no-click {r.x[4]:.2f}", flush=True)
print(f"joint model: nll {nll:.5f}  global AUC {roc_auc_score(y, p):.4f}  within {X.within_auc(Z):.4f}  has-click {roc_auc_score(hasv, p.reshape(-1, 10).sum(1)):.4f}")
print("(one-sided model was: nll 1.68502, global 0.8237, has-click 0.6365)")
np.save("joint_params.npy", r.x)
