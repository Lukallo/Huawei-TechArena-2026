"""fm-discoverer round 3 shared helpers: residual gate OVER A1 (data/fm_exporesid_va.npy, pool row order).

s = A1 + g * zc, zc = column centred within its 10-row event and scaled to unit sd over all rows (so g is comparable
with A1's 0.03 / 0.02). g is fitted on 3 user folds (one event per user in the pool, so event folds = user folds, seed 0)
by a coarse-then-fine AUC grid and the delta AUC(s) - AUC(A1) is read on the 4th fold. Multi-column residuals use an
L2 logistic (IRLS) with A1 as a fixed offset, same folds. Noise control: a Gaussian column through the same gate.
"""
import sys, time
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + ""))
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as AUC
from fm_cohorts import load_pool, val_cohorts, within_auc, T0, DAY  # noqa: F401

ROOT = (_FMR + "")
t0 = time.time()
say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)


def cen(v):
    v = np.asarray(v, np.float64).reshape(-1, 10)
    v = (v - v.mean(1, keepdims=True)).ravel()
    return v / (v.std() + 1e-12)


class Gate:
    def __init__(self, y, s0, E, seed=0):
        self.y, self.s0, self.E = y, s0, E
        self.fold = np.repeat(np.random.default_rng(seed).integers(0, 4, E), 10)
        self.base = [AUC(y[self.fold == f], s0[self.fold == f]) for f in range(4)]

    def one(self, zc, tag, ref=None):
        """single column, g by AUC grid on the train folds; returns (deltas, gs, oof)."""
        y, s0, fold = self.y, self.s0, self.fold
        d, gs, oof = [], [], np.zeros(len(y))
        for f in range(4):
            tr, te = fold != f, fold == f
            yt, st, zt = y[tr], s0[tr], zc[tr]
            best = max(np.r_[-0.3:0.301:0.02], key=lambda g: AUC(yt, st + g * zt))
            best = max(np.r_[best - 0.02:best + 0.0201:0.005], key=lambda g: AUC(yt, st + g * zt))
            oof[te] = s0[te] + best * zc[te]
            d.append(AUC(y[te], oof[te]) - self.base[f]); gs.append(round(float(best), 3))
        d = np.array(d)
        extra = ""
        if ref is not None:
            extra = f" | rho vs cen(ex_cos) {spearmanr(zc, ref)[0]:+.3f}"
        print(f"  {tag:44s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) g {gs}{extra}", flush=True)
        return d, gs, oof

    def multi(self, Z, tag, lam=100.0, iters=8):
        """L2 logistic residual over the fixed offset s0 (IRLS), columns already centred/scaled."""
        y, s0, fold = self.y, self.s0, self.fold
        d, oof = [], np.zeros(len(y))
        for f in range(4):
            tr, te = fold != f, fold == f
            X, yt, off = Z[tr], y[tr].astype(np.float64), s0[tr]
            w = np.zeros(X.shape[1])
            for _ in range(iters):
                p = 1 / (1 + np.exp(-(off + X @ w)))
                r = p * (1 - p)
                H = (X * r[:, None]).T @ X + lam * np.eye(X.shape[1])
                g = X.T @ (yt - p) - lam * w
                w += np.linalg.solve(H, g)
            oof[te] = s0[te] + Z[te] @ w
            d.append(AUC(y[te], oof[te]) - self.base[f])
        d = np.array(d)
        print(f"  {tag:44s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) |w|max {np.abs(w).max():.3f}", flush=True)
        return d, w, oof


def load_a1():
    y, ri, blend, rg = load_pool()
    s0 = np.load(f"{ROOT}/data/fm_exporesid_va.npy")
    assert len(s0) == len(y)
    return y, ri, blend, s0
