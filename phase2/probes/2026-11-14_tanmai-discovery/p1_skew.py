"""P1: train/test skew of lane A features. For each feature: within-slate AUC (clicked vs shown) on lane A's own GBDT
training rows vs on the held-out slates (inference-time features). A feature far more predictive at fit time than at
inference = the GBDT leans on a signal it won't have. Also gain importance.  python p1_skew.py [A|B]"""
import sys
import numpy as np
import common6 as C
import offer as O
from toolkit import gbdt as G

sp = sys.argv[1] if len(sys.argv) > 1 else "A"
h = C.load()
t_cut, t_end = C.split(h, sp)
segs, cap = [], {}
origX = O.OfferModel._X


def X_wrap(self, st, hb, cand, item_stats=None, chunk=1024):
    X = origX(self, st, hb, cand, item_stats, chunk)
    segs.append((cand.shape[1], X))
    return X


origfit = G.fit


def fit_wrap(Xtr, ytr, Xva, yva, **kw):
    cap["y"] = (ytr, yva)
    return origfit(Xtr, ytr, Xva, yva, **kw)


O.OfferModel._X = X_wrap
G.fit = fit_wrap
m = C.fit_laneA(h, t_cut)
train_segs = list(segs)
segs.clear()
O.OfferModel._X = origX
# training labels in the concatenation order: rebuild y from captured (X order = segs order, va mask by time)
# simpler: recompute labels per seg? fit() concatenates X_list in seg order then splits va; we re-derive y by
# matching row counts: ytr/yva lost order -> instead recompute within-slate stats using the model's own predict on X
feats = m.features
Xall = [(k, X) for k, X in train_segs]
# labels: fit stored nothing; recover via predict? no -- re-run label builder is heavy; use the gbdt early-stop
# arrays: X order = concat(segs) ; va = tq >= t_va splits it, so concat(ytr, yva) is NOT in X order. We instead
# recover y order by refitting with a flag: store y in a second wrap of _labels.
print("feature list:", feats)
ylab = []
origL = O.OfferModel._labels


def L_wrap(self, *a, **k):
    y = origL(self, *a, **k)
    ylab.append(y)
    return y


O.OfferModel._labels = L_wrap
segs.clear()
O.OfferModel._X = X_wrap
m = C.fit_laneA(h, t_cut)
O.OfferModel._X = origX
O.OfferModel._labels = origL
train_segs = list(segs[:len(ylab)])
d = C.heldout(h, t_cut, t_end)
hb = m._hb(d["hs"])
Xt = m._X(m.st, hb, d["cand"])
n, S = d["cand"].shape
Xt = Xt.reshape(n, S, -1)


def auc_feat(Xs, ys, k, j):
    x = Xs[:, j].reshape(-1, k)
    yy = (ys == O.PLAY).reshape(-1, k)
    keep = yy.sum(1) == 1
    x, yy = x[keep], yy[keep]
    cp = yy.argmax(1)
    z = np.nan_to_num(x, nan=-1e9)
    return C.slate_auc(z, cp, np.zeros_like(z, dtype=np.int64)), keep.sum()


print(f"split {sp}: GBDT train segments {[ (k, X.shape[0]) for k, X in train_segs]}; regime {m.fit_info['regime'][:40]}")
imp = G.importance(m.gbdt) if hasattr(G, "importance") else None
try:
    b = m.gbdt[1] if isinstance(m.gbdt, tuple) else m.gbdt
    booster = b if hasattr(b, "feature_importance") else None
    gain = booster.feature_importance("gain") if booster is not None else None
except Exception:
    gain = None
print(f"{'feature':16s} {'AUC fit-rows':>12s} {'AUC held-out':>12s} {'gap':>7s} {'gain%':>6s}")
k3 = [(k, X, y) for (k, X), y in zip(train_segs, ylab) if k == 3]
for j, f in enumerate(feats):
    a_tr = np.concatenate([auc_feat(X, y, k, j)[0] for k, X, y in k3])
    xt = Xt[:, :, j]
    z = np.where(d["cand"] >= 0, np.nan_to_num(xt, nan=-1e9), -np.inf)
    a_te = C.slate_auc(z, d["cpos"], d["cand"])
    g = f"{100 * gain[j] / gain.sum():.1f}" if gain is not None else "?"
    print(f"{f:16s} {np.nanmean(a_tr):12.4f} {np.nanmean(a_te):12.4f} {np.nanmean(a_tr) - np.nanmean(a_te):+7.4f} {g:>6s}")
# model score itself
zt = m.score(d["hs"], d["cand"])
print("held-out model AUC", np.nanmean(C.slate_auc(zt, d["cpos"], d["cand"])))
clk, imp_, ctr = C.item_stats(h, t_cut)
print("held-out CTR AUC", np.nanmean(C.slate_auc(C.pick(d["cand"], ctr), d["cpos"], d["cand"])))
