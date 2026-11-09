import numpy as np
from scipy.special import ive
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
exec(open("posterior_exp.py", encoding="utf-8").read().split("rows_u = ")[0])
rows_u = ue[X.ev_local]; y = X.Y.ravel(); Yv, hasv = X.Y, X.has
icl = np.bincount(X.li, minlength=P.NI).astype(float)
def A8(k): k = np.maximum(k, 1e-6); return ive(d / 2, k) / ive(d / 2 - 1, k)   # mean resultant length of vMF in 8 dims
beta, w = 6.7, 0.1
M = beta * (Qsum - w * Qbs); kap = np.linalg.norm(M, axis=1)
def evaluate(Vi, tag):
    a = np.einsum("rd,rd->r", M[rows_u], Vi[it]); nb = np.linalg.norm(Vi[it], axis=1)
    k2 = np.sqrt(np.maximum(kap[rows_u] ** 2 + (beta * nb) ** 2 + 2 * beta * a, 1e-12))
    Z = (log_cd(kap[rows_u]) - log_cd(k2)).reshape(-1, 10)
    def nll(c0):
        mx = np.maximum(Z.max(1), c0); lse = mx + np.log(np.exp(Z - mx[:, None]).sum(1) + np.exp(c0 - mx))
        return float((lse - np.where(hasv, (Z * Yv).sum(1), c0)).mean())
    c0 = minimize(lambda t: nll(t[0]), [3.0], method="Nelder-Mead").x[0]
    mx = np.maximum(Z.max(1), c0); p = (np.exp(Z - mx[:, None]) / (np.exp(Z - mx[:, None]).sum(1) + np.exp(c0 - mx))[:, None]).ravel()
    print(f"{tag:38s} global {roc_auc_score(y, p):.4f}  within {X.within_auc(Z.ravel()):.4f}  has-click {roc_auc_score(hasv, p.reshape(-1, 10).sum(1)):.4f}", flush=True)
print("--- item uncertainty ---", flush=True)
evaluate(Vs, "items treated as certain")
for cscale in (0.5, 1.0, 2.0, 4.0):
    r = A8(cscale * icl)[:, None]
    evaluate((Vs * r).astype(F32), f"items shrunk by A8({cscale} x clicks)")
