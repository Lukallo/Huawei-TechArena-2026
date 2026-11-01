"""Discoverer round 12, part D: is there a time-varying item appeal the sampler tracks, visible in the target slates?
EVAL-FILE TERRITORY for x_all / x_loc: they use other users' target slates (label-free, all given at prediction time in
evaluation.csv). x_pre uses pre-cutoff impressions only.
  x_pre : item impression share in the last 24 h before C4 vs its whole pre-C4 share
  x_all : item count over all val target slates (first event per user after C4) vs expected from pre-C4 share
  x_loc : item count in val target slates within +-12 h of this event (own event excluded) vs expected
  x_clk : (control) item pre-C4 click share in the last 24 h vs whole pre-C4 click share
Each x is centred within event (x - event mean). Gate: within-event AUC of x alone (clicked events), and a 2-fold (by
event) logistic residual  y ~ logit(q_blend) + x  -> global AUC delta with a 100-draw event bootstrap. q_blend =
isotonic(r6_b rank blend). Light: < 1 GB.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

D = "data"; T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NI = 50000
T = np.load(f"{D}/train.npz")
r_ev = T["r_ev"]; r_item = T["r_item"]; e_ts = T["e_ts"]; r_click = T["r_click"]
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{D}/luka_v94/data/s4_Rva.npy"); keep = np.isin(mR, sR)
Rv = mR[keep]; y = np.load(f"{D}/ovn_yva.npy")[keep].astype(np.float64); n = len(y); E = n // 10
assert (r_click[Rv] == y).all()
vi = r_item[Rv].astype(np.int64); vt = e_ts[r_ev[Rv]].astype(np.int64)
rt = e_ts[r_ev]; pre = rt < C4
ip = r_item[pre].astype(np.int64); tp = rt[pre]; cp = r_click[pre]
n_pre = np.bincount(ip, minlength=NI).astype(float); N_pre = n_pre.sum()
last = tp >= C4 - DAY
n_l = np.bincount(ip[last], minlength=NI).astype(float)
c_all = np.bincount(ip, cp.astype(float), minlength=NI); c_l = np.bincount(ip[last], cp[last].astype(float), minlength=NI)
share = (n_pre + 1) / (N_pre + NI)
x_pre = np.log((n_l + 1) / (share * n_l.sum() + 1))[vi]
x_clk = np.log((c_l + 1) / ((c_all + 1) / (c_all.sum() + NI) * c_l.sum() + 1))[vi]
m_all = np.bincount(vi, minlength=NI).astype(float)
x_all = np.log((m_all - 1 + 1) / (share * (n - 10) + 1))[vi]          # own appearance removed
# time-local: for each val row, count of the same item in val slates within +-12 h, excluding own event
o = np.lexsort((vt, vi)); vi_s = vi[o]; vt_s = vt[o]
key = vi_s * 10 ** 7 + (vt_s - T0) // 60                                # minutes since T0 < 10^7
h = 12 * 60
k = vi * 10 ** 7 + (vt - T0) // 60
cnt = np.searchsorted(key, k + h, side="right") - np.searchsorted(key, k - h, side="left") - 1
# expected: share x number of val slates (x10 rows) inside the same window
ts_ev = np.sort(vt[::10])
nwin = (np.searchsorted(ts_ev, vt + h * 60, side="right") - np.searchsorted(ts_ev, vt - h * 60, side="left") - 1) * 10
x_loc = np.log((cnt + 1) / (share[vi] * nwin + 1))
print(f"rows {n}: val-slate item count mean {m_all[vi].mean():.1f}; local count mean {cnt.mean():.2f}, window rows {nwin.mean():.0f}")

pv = np.load(f"{D}/r6_b_va.npy")
q = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=0.999).fit(pv, y).predict(pv)
z0 = np.log(q / (1 - q)) + 1e-6 * pv
Y = y.reshape(E, 10); cl = Y.max(1) == 1
g0 = roc_auc_score(y, z0)
fold = np.random.default_rng(0).integers(0, 2, E); fr = np.repeat(fold, 10)
rng = np.random.default_rng(1); BS = [rng.integers(0, E, E) for _ in range(100)]


def wauc(x):
    X = x.reshape(E, 10); idx = np.where(cl)[0]
    # vectorised within AUC: positive vs 9 negatives
    pos = X[idx][Y[idx] == 1]; neg = X[idx]
    return ((pos[:, None] > neg).sum(1) + 0.5 * ((pos[:, None] == neg).sum(1) - 1)).mean() / 9


def logit_fit(Dm, yy, iters=30):
    th = np.zeros(Dm.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Dm @ th))); g = Dm.T @ (yy - p); H = (Dm * (p * (1 - p))[:, None]).T @ Dm
        st = np.linalg.solve(H + 1e-6 * np.eye(len(th)), g); th += st
        if np.abs(st).max() < 1e-9: break
    return th


def resid(xs):
    zz = np.empty(n)
    for f in (0, 1):
        tr, te = fr != f, fr == f
        Dm = np.column_stack([np.ones(n), z0] + xs)
        th = logit_fit(Dm[tr], y[tr]); zz[te] = Dm[te] @ th
    g = roc_auc_score(y, zz)
    d = []
    for ie in BS:
        ir = (ie[:, None] * 10 + np.arange(10)).ravel()
        d.append(roc_auc_score(y[ir], zz[ir]) - roc_auc_score(y[ir], z0[ir]))
    return g - g0, np.quantile(d, [0.025, 0.975])


print(f"base global {g0:.5f}; within-event AUC of base {wauc(z0):.4f}")
cen = lambda x: (x.reshape(E, 10) - x.reshape(E, 10).mean(1, keepdims=True)).ravel()
X = {"noise": np.random.default_rng(5).normal(size=n), "neglogshare": -np.log(share[vi]), "x_pre": x_pre, "x_all": x_all, "x_loc": x_loc, "loc_minus_all": x_loc - x_all, "pre_minus_share": x_pre + np.log(share[vi])}
for nm, x in X.items():
    xc = cen(x)
    d, ci = resid([xc])
    d2, ci2 = resid([xc, x])
    print(f"{nm:6s}: within AUC alone {wauc(x):.4f}; corr with base (centred) {np.corrcoef(xc, cen(z0))[0, 1]:+.3f};"
          f" residual centred {d:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]; +raw {d2:+.5f} [{ci2[0]:+.5f},{ci2[1]:+.5f}]", flush=True)
d, ci = resid([cen(x) for x in X.values()] + list(X.values()))
print(f"all   : residual {d:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]")
