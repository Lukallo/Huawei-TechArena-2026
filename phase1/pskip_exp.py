import numpy as np
from scipy.special import ive
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
exec(open("posterior_fit.py", encoding="utf-8").read().split('print("--- joint MLE')[0])
beta, w0, sc, g, c0 = 4.61, 0.029, 2.55, 0.167, 2.77
Ai = ive(d / 2, np.maximum(sc * icl, 1e-6)) / ive(d / 2 - 1, np.maximum(sc * icl, 1e-6)); Vi = Vs * Ai[:, None]
# model probabilities for every logged row before c (training-period slates), under the current posterior
m = T["r_ts"] < c
ru, ri, rev, ry = T["r_user"][m], T["r_item"][m], T["r_ev"][m], T["r_click"][m]
M0 = beta * (Qsum - w0 * Qbs); k0 = np.linalg.norm(M0, axis=1)
a = np.einsum("rd,rd->r", M0[ru], Vi[ri]); nb = np.linalg.norm(Vi[ri], axis=1)
z = log_cd(k0[ru]) - log_cd(np.sqrt(np.maximum(k0[ru] ** 2 + (beta * nb) ** 2 + 2 * beta * a, 1e-12)))
ez = np.exp(np.minimum(z, 50)); den = np.bincount(rev, weights=ez, minlength=len(T["e_ts"])) + np.exp(c0)
pk = ez / den[rev]
skip = ry == 0
print(f"mean predicted click prob of skipped items {pk[skip].mean():.4f} (flat weight used so far: {w0})", flush=True)
Qp = np.zeros_like(Qsum); np.add.at(Qp, ru[skip], Vs[ri[skip]] * pk[skip, None].astype(np.float32))
def evaluate(M, tag):
    kap = np.linalg.norm(M, axis=1)
    a = np.einsum("rd,rd->r", M[rows_u], Vi[it]); nb = np.linalg.norm(Vi[it], axis=1)
    Z = (log_cd(kap[rows_u]) - log_cd(np.sqrt(np.maximum(kap[rows_u] ** 2 + (beta * nb) ** 2 + 2 * beta * a, 1e-12))) + g * rep).reshape(-1, 10)
    def nll(cc):
        mx = np.maximum(Z.max(1), cc); return float((mx + np.log(np.exp(Z - mx[:, None]).sum(1) + np.exp(cc - mx)) - np.where(hasv, (Z * Yv).sum(1), cc)).mean())
    cc = minimize(lambda t: nll(t[0]), [c0], method="Nelder-Mead").x[0]
    mx = np.maximum(Z.max(1), cc); p = (np.exp(Z - mx[:, None]) / (np.exp(Z - mx[:, None]).sum(1) + np.exp(cc - mx))[:, None]).ravel()
    print(f"{tag:44s} global {roc_auc_score(y, p):.4f}  within {X.within_auc(Z.ravel()):.4f}  has-click {roc_auc_score(hasv, p.reshape(-1, 10).sum(1)):.4f}", flush=True)
print("--- probability-weighted skips ---", flush=True)
evaluate(M0, "flat skip weight 0.029 (current)")
for lam in (0.5, 1.0, 2.0, 4.0):
    evaluate(beta * (Qsum - lam * Qp), f"skips weighted by click prob x{lam}")
