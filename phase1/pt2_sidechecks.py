#!/usr/bin/env python3
"""Side checks on existing VAL_DAY=4 predictions (issue #23 pt2, ACTION_PLAN steps B1-B3).

  B1  xAUC split: positives against negatives from clicked events (A_c) and from empty events (A_e).
  B2  confidence-conditional tempering: s' = q^a * softmax(tau(x) * log pi), tau = exp(theta . x), fitted by log-loss
      on half the events, scored on the other half (ranking inside each event unchanged by construction).
  B3  CRR blender: (1 - alpha) * pointwise log-loss + alpha * pairwise log-loss on (click, non-click) pairs drawn
      across events, over probit ranks of bag / SlateNet / LightGBM; fitted on half A, scored on half B.

Inputs (ovn_ = VAL_DAY=4 rows): ovn_pva_bag (ranks), ovn_pva_lgb, ovn_nn_va_seed0, ovn_yva, ovn_Rva.
  python pt2_sidechecks.py
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

D, T0, DAY = "data", 1737331200, 86400
c = T0 + 4 * DAY
y = np.load(f"{D}/ovn_yva.npy").astype(np.float64); R = np.load(f"{D}/ovn_Rva.npy")
bag = np.load(f"{D}/ovn_pva_bag.npy"); lgb = np.load(f"{D}/ovn_pva_lgb.npy"); nn = np.load(f"{D}/ovn_nn_va_seed0.npy")
T = np.load(f"{D}/train.npz")
ev = T["r_ev"][R]; nE = len(y) // 10
Y = y.reshape(-1, 10); has = Y.max(1) > 0
rk = lambda s: rankdata(s) / len(s)
pr = lambda s: norm.ppf(rankdata(s) / (len(s) + 1))
rng = np.random.default_rng(0)
half = rng.random(nE) < 0.5; A = np.repeat(half, 10); B = ~A


def boot(d_ev, n=1000):
    bs = [d_ev[rng.integers(0, len(d_ev), len(d_ev))].mean() for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


def auc_ci(sa, sb, m):
    """AUC of sb vs sa on rows m, with an event-level bootstrap CI of the difference."""
    ea = np.flatnonzero(m.reshape(-1, 10)[:, 0])
    diffs = []
    for _ in range(200):
        e = rng.choice(ea, len(ea)); r = (e[:, None] * 10 + np.arange(10)).ravel()
        diffs.append(roc_auc_score(y[r], sb[r]) - roc_auc_score(y[r], sa[r]))
    a, b = roc_auc_score(y[m], sa[m]), roc_auc_score(y[m], sb[m])
    return a, b, np.percentile(diffs, [2.5, 97.5])


def xauc(s):
    pos = s[y == 1]; negc = s[(y == 0) & np.repeat(has, 10)]; nege = s[(y == 0) & ~np.repeat(has, 10)]
    f = lambda n_: roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(n_))], np.r_[pos, n_])
    return f(negc), f(nege), len(nege) / (len(negc) + len(nege))


# current submission form: 75/25 rank blend of the bag and SlateNet
cur = 0.75 * rk(bag) + 0.25 * rk(nn)
print(f"AUC  bag {roc_auc_score(y, bag):.5f}  lgb {roc_auc_score(y, lgb):.5f}  nn {roc_auc_score(y, nn):.5f}  "
      f"rank blend 75/25 {roc_auc_score(y, cur):.5f}")

print("\n== B1 xAUC split (A_c: negatives from clicked events, A_e: from empty events)")
for nm, s in [("rank blend", cur), ("lgb", lgb), ("nn", nn)]:
    ac, ae, w = xauc(s)
    print(f"  {nm:10s} A_c {ac:.4f}  A_e {ae:.4f}  (empty-event share of negatives {w:.3f})")

print("\n== B2 confidence-conditional tempering")
lz = 0.75 * np.log(lgb / (1 - lgb)) + 0.25 * np.log(nn / (1 - nn))
p0 = 1 / (1 + np.exp(-lz))
print(f"  logit blend 75/25 AUC {roc_auc_score(y, p0):.5f}  (rank blend {roc_auc_score(y, cur):.5f})")
P0 = p0.reshape(-1, 10); q = np.clip(P0.sum(1), 1e-4, 0.999); pi = P0 / P0.sum(1, keepdims=True)
# event confidence covariates, standardised
e_idx = ev.reshape(-1, 10)[:, 0]
hl = np.diff(T["h_off"])[e_idx].astype(float)
users = T["e_user"][e_idx]
n_prev = np.bincount(T["e_user"][T["e_ts"] < c], minlength=T["e_user"].max() + 1)[users].astype(float)
ent = -(pi * np.log(pi + 1e-12)).sum(1)
imp = np.bincount(T["r_item"][T["e_ts"][T["r_ev"]] < c], minlength=T["r_item"].max() + 1)
slate_imp = np.log(imp[T["r_item"][R]] + 1).reshape(-1, 10).mean(1)
Xc = np.c_[np.log1p(hl), np.log1p(n_prev), ent, slate_imp]
Xc = (Xc - Xc[half].mean(0)) / Xc[half].std(0)
lpi = np.log(pi + 1e-12)


def temper(th):
    tau = np.exp(Xc @ th[2:] + th[1])
    z = tau[:, None] * lpi; z -= z.max(1, keepdims=True); s = np.exp(z); s /= s.sum(1, keepdims=True)
    return np.clip(q[:, None] ** np.exp(th[0]) * s, 1e-7, 1 - 1e-7)


def nll(th, m):
    p = temper(th)[m]; yy = Y[m]
    return -(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean()


res = minimize(nll, np.zeros(2 + Xc.shape[1]), args=(half,), method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-4))
th = res.x
print(f"  fitted on half A: log a {th[0]:+.3f}  log tau0 {th[1]:+.3f}  theta [hist_len, n_prev, entropy, slate_imp] "
      f"{np.round(th[2:], 3)}")
s_t = temper(th).ravel()
a, b, ci = auc_ci(p0, s_t, B)
print(f"  half B: logit blend {a:.5f} -> tempered {b:.5f}  diff {b - a:+.5f}  95% CI [{ci[0]:+.5f}, {ci[1]:+.5f}]")
a, b, ci = auc_ci(cur, s_t, B)
print(f"  half B: vs current rank blend {a:.5f} -> {b:.5f}  diff {b - a:+.5f}  95% CI [{ci[0]:+.5f}, {ci[1]:+.5f}]")

print("\n== B3 CRR blender over probit ranks (bag, nn, lgb)")
Z = np.c_[pr(bag), pr(nn), pr(lgb), np.ones(len(y))]
iA = np.flatnonzero(A)
posA, negA = iA[y[iA] == 1], iA[y[iA] == 0]
npair = 2_000_000
pp, pn = rng.choice(posA, npair), rng.choice(negA, npair)  # pairs across the whole half: mostly different events
dZ = Z[pp, :3] - Z[pn, :3]


def crr_loss(w, alpha):
    zp = Z[iA] @ w
    point = np.logaddexp(0, -zp) * y[iA] + np.logaddexp(0, zp) * (1 - y[iA])
    pair = np.logaddexp(0, -(dZ @ w[:3]))
    return (1 - alpha) * point.mean() + alpha * pair.mean() + 1e-4 * (w[:3] ** 2).sum()


base_rb = cur
for alpha in (0.0, 0.5, 0.9):
    w = minimize(crr_loss, np.array([1.0, 0.3, 0.0, -3.0]), args=(alpha,), method="L-BFGS-B").x
    s = Z @ w
    a, b, ci = auc_ci(base_rb, s, B)
    print(f"  alpha {alpha}: weights bag/nn/lgb {np.round(w[:3], 3)}  half B {a:.5f} -> {b:.5f}  diff {b - a:+.5f} "
          f"[{ci[0]:+.5f}, {ci[1]:+.5f}]")
