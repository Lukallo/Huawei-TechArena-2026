"""Exact per-user no-click utility c_u: MAP under N(c0, sigma^2) with the slate likelihood of each user's past events."""
import numpy as np
from scipy.special import ive
from sklearn.metrics import roc_auc_score
exec(open("pskip_exp.py", encoding="utf-8").read().split('print("--- probability-weighted skips')[0])
b2, s2, g2, c2 = 4.71, 2.25, 0.322, 2.79
A2 = ive(d / 2, np.maximum(s2 * icl, 1e-6)) / ive(d / 2 - 1, np.maximum(s2 * icl, 1e-6)); V2 = Vs * A2[:, None]
M = b2 * (Qsum - Qp); kM = np.linalg.norm(M, axis=1)
def utilities(urow, items, repf):
    a = np.einsum("rd,rd->r", M[urow], V2[items]); nb = np.linalg.norm(V2[items], axis=1)
    return log_cd(kM[urow]) - log_cd(np.sqrt(np.maximum(kM[urow] ** 2 + (b2 * nb) ** 2 + 2 * b2 * a, 1e-12))) + g2 * repf
# training events before c: log of slate attractiveness S_e and whether clicked
offh = T["h_off"]
rep_tr = np.array([0.0])  # repeat flags for logged rows: item in that event's history
hist_sets = None
mrow = T["r_ts"] < c
ru_, ri_, rv_, ry_ = T["r_user"][mrow], T["r_item"][mrow], T["r_ev"][mrow], T["r_click"][mrow]
# repeat flag for logged rows (vectorised): (event, item) pairs present in that event's history
hk = np.repeat(np.arange(len(T["e_ts"])), np.diff(offh)).astype(np.int64) * P.NI + T["h_item"]
hk = np.unique(hk); q = rv_.astype(np.int64) * P.NI + ri_
pos = np.clip(np.searchsorted(hk, q), 0, len(hk) - 1); repl = (hk[pos] == q).astype(np.float64)
z = utilities(ru_, ri_, repl)
logS = np.log(np.bincount(rv_, weights=np.exp(np.minimum(z, 50)), minlength=len(T["e_ts"])) + 1e-300)
evs_tr = np.unique(rv_); eu = T["e_user"][evs_tr]; lS = logS[evs_tr]
clicked = np.bincount(rv_, weights=ry_, minlength=len(T["e_ts"]))[evs_tr] > 0
# validation rows
Zv = utilities(rows_u, it, rep).reshape(-1, 10)
ue_ev = ue
def predict(cu):
    cc = cu[ue_ev][:, None]; mx = np.maximum(Zv.max(1, keepdims=True), cc)
    den = np.exp(Zv - mx).sum(1, keepdims=True) + np.exp(cc - mx); return (np.exp(Zv - mx) / den).ravel()
print("--- per-user no-click utility ---", flush=True)
p0 = predict(np.full(P.NU, c2)); print(f"global c0={c2}: global {roc_auc_score(y, p0):.4f}  has-click {roc_auc_score(hasv, p0.reshape(-1, 10).sum(1)):.4f}", flush=True)
for sigma in (0.3, 0.6, 1.0, 1.5):
    cu = np.full(P.NU, c2)
    for _ in range(8):   # Newton steps on the 1-D per-user log posterior
        pn = 1 / (1 + np.exp(lS - cu[eu]))                  # P(no click | c_u)
        g = np.bincount(eu, weights=(~clicked) - pn, minlength=P.NU) - (cu - c2) / sigma ** 2
        h = np.bincount(eu, weights=pn * (1 - pn), minlength=P.NU) + 1 / sigma ** 2
        cu = cu + g / h
    p1 = predict(cu)
    print(f"sigma {sigma}: global {roc_auc_score(y, p1):.4f}  has-click {roc_auc_score(hasv, p1.reshape(-1, 10).sum(1)):.4f}  spread of c_u (std) {cu[np.unique(eu)].std():.3f}", flush=True)
