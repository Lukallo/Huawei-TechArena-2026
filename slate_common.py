"""Shared setup for the slate-evidence checks (issue #3): eval-like split, sphere-8 item vectors,
the current best structural taste model (PSKIP vMF posterior, = pipeline's postF), and a paired bootstrap.

Run with VAL_DAY=4 K_SVD=14 (build the vectors first: K_SVD=14 python build_ft.py 4).
Only labels before the cutoff c are used. Slates (shown items) carry no label, so eval slates may be added.
"""
import sys

import numpy as np
from scipy.special import ive
from sklearn.metrics import roc_auc_score

sys.argv = sys.argv[:1]
import taste_exp as X  # noqa: E402

P, T, E, c = X.P, X.T, X.P.E, X.c
F32, D = np.float32, 8
NU, NI = P.NU, P.NI

# sphere-8 item vectors (unit length), as in pipeline.build with SPH=1
Vf = np.load(f"{P.DATA}/ft_c{int(c)}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}.npz")["V"]
Vc = Vf - Vf.mean(0)
Vu = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:D].T
Vu = (Vu / (np.linalg.norm(Vu, axis=1, keepdims=True) + 1e-9)).astype(F32)

ue = T["e_user"][X.evs]                     # validation event -> user
ru = ue[X.ev_local]                         # validation row -> user
it, Y, has = X.it, X.Y, X.has
y = Y.ravel()
rep = (X.H[X.ev_local] == it[:, None]).any(1).astype(np.float64)

# shown items: logged train rows before c (labels not needed), the validation events' own slates, eval slates
mtr = T["r_ts"] < c
SHOWN = {"train": (T["r_user"][mtr], T["r_item"][mtr], T["r_ev"][mtr]),
         "own": (ru, it, X.ev_local + len(T["e_ts"])),
         "eval": (E["r_user"], E["r_item"], E["r_ev"] + len(T["e_ts"]) + len(X.evs))}


def shown(*parts):
    u, i, e = zip(*(SHOWN[p] for p in parts))
    return np.concatenate(u), np.concatenate(i), np.concatenate(e)


# ---------------------------------------------------------------- structural baseline (pipeline postF, PSKIP=1)
bt, wsk, scl, gam, c0f = 4.61, 0.029, 2.55, 0.167, 2.77


def log_cd(k):
    k = np.maximum(k, 1e-6); return (D / 2 - 1) * np.log(k) - (np.log(ive(D / 2 - 1, k)) + k)


icl = np.bincount(X.li, minlength=NI).astype(np.float64)
Aif = (ive(D / 2, np.maximum(scl * icl, 1e-6)) / ive(D / 2 - 1, np.maximum(scl * icl, 1e-6))).astype(F32)
Vif = Vu * Aif[:, None]
Qs_sum = np.zeros((NU, D), F32); np.add.at(Qs_sum, X.lu, Vu[X.li])
_u, _i, _e, _y = T["r_user"][mtr], T["r_item"][mtr], T["r_ev"][mtr], T["r_click"][mtr]
Qk_sum = np.zeros((NU, D), F32); np.add.at(Qk_sum, _u[_y == 0], Vu[_i[_y == 0]])
M0 = bt * (Qs_sum - wsk * Qk_sum); k0 = np.linalg.norm(M0, axis=1)
_a = np.einsum("ij,ij->i", M0[_u], Vif[_i]); _nb = np.linalg.norm(Vif[_i], axis=1)
_z = log_cd(k0[_u]) - log_cd(np.sqrt(np.maximum(k0[_u] ** 2 + (bt * _nb) ** 2 + 2 * bt * _a, 1e-12)))
_ez = np.exp(np.minimum(_z, 50)); _den = np.bincount(_e, weights=_ez, minlength=len(T["e_ts"])) + np.exp(c0f)
_pk = (_ez / _den[_e]).astype(F32); _sk = _y == 0
Qp = np.zeros_like(Qs_sum); np.add.at(Qp, _u[_sk], Vu[_i[_sk]] * _pk[_sk, None])
MK = bt * (Qs_sum - Qp)                     # natural parameter of each user's vMF taste posterior
del _u, _i, _e, _y, _a, _nb, _z, _ez, _den, _pk, _sk


def struct_logit(M):
    """Per-row utility under the vMF posterior predictive with natural parameter M (users x 8)."""
    kap = np.linalg.norm(M, axis=1)
    a = np.einsum("ij,ij->i", M[ru], Vif[it]); nb = np.linalg.norm(Vif[it], axis=1)
    return log_cd(kap[ru]) - log_cd(np.sqrt(np.maximum(kap[ru] ** 2 + (bt * nb) ** 2 + 2 * bt * a, 1e-12))) + gam * rep


def pclick(Z):
    """Click probability per row: softmax over the 10 candidates plus the no-click option c0."""
    Z = Z.reshape(-1, 10); mx = np.maximum(Z.max(1, keepdims=True), c0f)
    ez = np.exp(Z - mx); return (ez / (ez.sum(1, keepdims=True) + np.exp(c0f - mx))).ravel()


Z0 = struct_logit(MK)


# ---------------------------------------------------------------- metrics
def within_ev(score):
    """Per clicked event: share of the 9 skipped candidates scored below the clicked one (taste_exp.within_auc)."""
    S = score.reshape(-1, 10)[has]; s_click = S[Y[has] == 1][:, None]
    return ((S < s_click).sum(1) + 0.5 * ((S == s_click).sum(1) - 1)) / 9


def compare(p_base, p_new, s_base=None, s_new=None, B=200, seed=0):
    """Within-event and global AUC of new vs base, each with a paired event-bootstrap 95% CI on the difference.
    p_* are probabilities for global AUC; s_* (default p_*) are the scores ranked within events."""
    s_base = p_base if s_base is None else s_base; s_new = p_new if s_new is None else s_new
    wa, wb = within_ev(s_base), within_ev(s_new)
    ne = len(y) // 10; Yr, A, Bm = Y, p_base.reshape(ne, 10), p_new.reshape(ne, 10)
    hidx = np.cumsum(has) - 1               # event -> index into the clicked-event arrays
    rng = np.random.default_rng(seed); dw, dg = [], []
    for _ in range(B):
        i = rng.integers(0, ne, ne); ih = hidx[i[has[i]]]
        dw.append((wb[ih] - wa[ih]).mean())
        dg.append(roc_auc_score(Yr[i].ravel(), Bm[i].ravel()) - roc_auc_score(Yr[i].ravel(), A[i].ravel()))
    ci = lambda d: f"[{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]"
    return dict(within=wb.mean(), d_within=wb.mean() - wa.mean(), ci_within=ci(dw),
                glob=roc_auc_score(y, p_new), d_glob=roc_auc_score(y, p_new) - roc_auc_score(y, p_base), ci_glob=ci(dg))


def fmt(tag, r):
    return (f"{tag:46s} within {r['within']:.4f} ({r['d_within']:+.5f} {r['ci_within']})  "
            f"global {r['glob']:.4f} ({r['d_glob']:+.5f} {r['ci_glob']})")


P.log(f"slate_common: c=day{(c - P.T0) / P.DAY:g}, {len(X.evs):,} validation events ({has.sum():,} clicked), "
      f"baseline postF within {within_ev(Z0).mean():.4f} global {roc_auc_score(y, pclick(Z0)):.4f}")
