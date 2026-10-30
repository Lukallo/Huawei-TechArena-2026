#!/usr/bin/env python3
"""Q26 check 2: one-parameter conditional logit per feature, offset = logit(Q11 bag), heavy clicked events only,
2-fold by user. The offset gets its own fitted scale a (logit of a rank average is not a calibrated logit), and the
control is the a-only fit. Reports the cross-fitted within-event AUC change and its paired user-bootstrap CI (no GBDT noise)."""
import numpy as np

from r5l_q26_resid import within_auc

T = np.load("data/train.npz")
R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
u = T["r_user"][R].astype(np.int64)
Q = dict(np.load("data/r5l_q26_va.npz")); heavy = Q.pop("heavy")
bag = np.load("data/pt2tsx24e_pva_bag.npy")
z0 = np.log(np.clip(bag, 1e-6, 1 - 1e-6) / (1 - np.clip(bag, 1e-6, 1 - 1e-6)))
ev = heavy.reshape(-1, 10)[:, 0]
Y = y.reshape(-1, 10)[ev]; Z = z0.reshape(-1, 10)[ev]; U = u[::10][ev]
ok = (Y.sum(1) >= 1) & (Y.sum(1) <= 9); Y, Z, U = Y[ok], Z[ok], U[ok]
fold = (U * 2654435761 % 1000003) % 2
base = within_auc(Y.ravel(), Z.ravel())
uu, inv = np.unique(U, return_inverse=True); rng = np.random.default_rng(0)
W = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(200)]


def ev_auc(Y, S):
    sp_ = (S * Y).sum(1) / Y.sum(1); neg = Y == 0
    # per-event AUC over clicked items averaged (approximation used above: mean clicked score)
    return ((S < sp_[:, None]) & neg).sum(1) / neg.sum(1) + 0.5 * ((S == sp_[:, None]) & neg).sum(1) / neg.sum(1)


a0 = ev_auc(Y, Z)
print(f"heavy clicked events {len(Y)}; bag within {base:.5f}")
keys = [k for k in sorted(Q) if not k.endswith("_dmax") and not k.startswith(("disp_s_R", "disp_f_R", "disp_s_pair",
        "disp_f_pair", "disp_nclk", "beta_s_u", "beta_f_u", "beta_s_info", "beta_f_info", "mix_s_wmin", "mix_f_wmin",
        "mix_s_sep", "mix_f_sep", "mnl_s_norm", "mnl_f_norm"))]
def fit(Zt, xt, Yt, two):
    a, t = 1.0, 0.0
    for _ in range(25):
        L = a * Zt + t * xt; L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True); n = Yt.sum(1)
        D = np.stack([Zt, xt], -1) if two else Zt[..., None]
        Ed = (P[..., None] * D).sum(1)
        g = ((Yt[..., None] * D).sum(1) - n[:, None] * Ed).sum(0)
        H = (n[:, None, None] * ((P[..., None, None] * D[..., :, None] * D[..., None, :]).sum(1)
                                  - Ed[:, :, None] * Ed[:, None, :])).sum(0)
        st = np.linalg.solve(H, g); a += st[0]
        if two:
            t += st[1]
    return a, t


S0 = np.empty_like(Z)
for f in (0, 1):
    a, _ = fit(Z[fold != f], np.zeros_like(Z[fold != f]), Y[fold != f], False); S0[fold == f] = a * Z[fold == f]
    print(f"  control fold {f}: a {a:.3f}")
a0 = ev_auc(Y, S0)
print(f"  control (scale only) within {a0.mean():.5f}")
for k in keys:
    x = Q[k].reshape(-1, 10)[ev][ok].astype(np.float64)
    x = np.nan_to_num(x - np.nanmean(x, 1, keepdims=True))
    x /= x.std() + 1e-12
    S = np.empty_like(Z); th = []
    for f in (0, 1):
        tr = fold != f
        a, t = fit(Z[tr], x[tr], Y[tr], True)
        th.append(t); S[fold == f] = a * Z[fold == f] + t * x[fold == f]
    d = ev_auc(Y, S) - a0
    bs = [np.average(d, weights=w) for w in W]
    print(f"  {k:18s} theta {th[0]:+.3f}/{th[1]:+.3f}  dWithin {d.mean():+.5f} [{np.percentile(bs, 2.5):+.5f}, "
          f"{np.percentile(bs, 97.5):+.5f}]", flush=True)
