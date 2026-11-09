"""Fable Q3: posterior temperature. Scale user posterior concentration by tau (post prop prior*lik^tau => kappa*tau).
tau>1 = less shrinkage for uncertain users; changes cross-user ordering (not monotone recalibration). Targets the
self-consistency gap (0.8305 vs 0.8268). Grid on day-6; reports within/has-click/global of the structural score."""
import sys, numpy as np
from scipy.special import ive
from sklearn.metrics import roc_auc_score
sys.argv = sys.argv[:1]
exec(open("pskip_exp.py", encoding="utf-8").read().split('print("--- probability-weighted skips')[0])
b2, s2, g2, c0 = 4.71, 2.25, 0.322, 2.79
Ai = ive(d / 2, np.maximum(s2 * icl, 1e-6)) / ive(d / 2 - 1, np.maximum(s2 * icl, 1e-6)); V2 = (Vs * Ai[:, None]).astype(np.float32)
M = b2 * (Qsum - Qp); kap0 = np.linalg.norm(M, axis=1); mu = M / np.maximum(kap0[:, None], 1e-9)
repv = rep.ravel() if hasattr(rep, "ravel") else rep
print("--- posterior temperature grid (structural score) ---", flush=True)
for tau in (0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 2.0):
    kap = kap0 * tau; Mt = kap[:, None] * mu
    a = np.einsum("rd,rd->r", Mt[rows_u], V2[it]); nb = np.linalg.norm(V2[it], axis=1)
    Z = (log_cd(kap[rows_u]) - log_cd(np.sqrt(np.maximum(kap[rows_u] ** 2 + (b2 * nb) ** 2 + 2 * b2 * a, 1e-12))) + g2 * repv).reshape(-1, 10)
    mx = np.maximum(Z.max(1, keepdims=True), c0); den = np.exp(Z - mx).sum(1, keepdims=True) + np.exp(c0 - mx)
    pw = (np.exp(Z - mx) / den).ravel(); pany = (1 - np.exp(c0 - mx) / den)[:, 0]
    print(f"tau {tau}: global {roc_auc_score(y, pw):.4f}  within {X.within_auc(Z.ravel()):.4f}  has-click {roc_auc_score(hasv, pany):.4f}", flush=True)
print("(tau=1 is current; >1 sharpens uncertain users. If tau!=1 clearly wins, add tau_u scaling to the pipeline.)")
