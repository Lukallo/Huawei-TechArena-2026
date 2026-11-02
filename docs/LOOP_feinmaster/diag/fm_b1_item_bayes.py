"""fm-bomb-1 H3 (replica only, no real data): ITEM-side exact posterior predictive vs point estimates on the S^7 MNL replica.
Fixes fm_b1_bayes_replica.item_side (grid S=16384 is too coarse on S^7 and its draw step crashed): posterior by vectorised
random-walk Metropolis on the sphere (NCH chains per item, started at the MAP), users KNOWN exactly (upper bound on the
item-side gain).  All methods scored on the SAME test slates (paired), bootstrap SE over test events for the key deltas.
  python3 fm_b1_item_bayes.py BETA M      (M = impressions per item; real items: median 107 impressions in train, 12 clicks incl. warm-up)
"""
import sys, time
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
from fm_d3_common import within_auc
t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
rng = np.random.default_rng(1)
BETA = float(sys.argv[1]); M = int(sys.argv[2]); NIT = 6000; NT = 40000; NCH = 48; CH = 500


def sphere(*shape):
    x = rng.standard_normal((*shape, 8)); return x / np.linalg.norm(x, axis=-1, keepdims=True)


u = sphere(200000); v = sphere(200000, 10); s = BETA * np.einsum("ed,ekd->ek", u, v); lo, hi = -10, 10
for _ in range(40):
    mid = (lo + hi) / 2; pa = 1 - 1 / (1 + np.exp(s - mid).sum(1)); lo, hi = (mid, hi) if pa.mean() > 0.629 else (lo, mid)
B0 = mid; del u, v, s; say(f"beta {BETA} b0 {B0:+.3f} M {M}")


def choose(s):
    z = np.exp(np.concatenate([np.full(s.shape[:-1] + (1,), B0), s], -1)); p = z / z.sum(-1, keepdims=True)
    return (p.cumsum(-1) < rng.random(s.shape[:-1] + (1,))).sum(-1) - 1


vt = sphere(NIT); Uim = sphere(NIT, M)
so = BETA * np.einsum("nmd,nmjd->nmj", Uim, sphere(NIT, M, 9)); si = BETA * np.einsum("nd,nmd->nm", vt, Uim)
c = choose(np.concatenate([si[..., None], so], -1)); clk = (c == 0)
rest = np.logaddexp(B0, np.logaddexp.reduce(so, axis=2))                      # lse of no-click + 9 others
cho = np.where(c > 0, np.take_along_axis(so, np.maximum(c - 1, 0)[..., None], 2)[..., 0], B0)
del so
say(f"clicks/item median {np.median(clk.sum(1)):.0f} mean {clk.sum(1).mean():.1f}")


def loglik(x, b):   # x (n, ..., 8) candidate item vectors for items b -> (n, ...)
    sx = BETA * np.einsum("n...d,nmd->n...m", x, Uim[b])
    full = np.logaddexp(sx, rest[b].reshape((len(x),) + (1,) * (x.ndim - 2) + (M,)))
    num = np.where(clk[b].reshape(full.shape[:1] + (1,) * (x.ndim - 2) + (M,)), sx, cho[b].reshape(full.shape[:1] + (1,) * (x.ndim - 2) + (M,)))
    return (num - full).sum(-1)


plug = (Uim * clk[..., None]).sum(1); plug /= np.linalg.norm(plug, axis=1, keepdims=True) + 1e-9
roc = (Uim * clk[..., None]).sum(1) / np.maximum(clk.sum(1), 1)[:, None] - 0.8 * (Uim * (~clk)[..., None]).sum(1) / ((~clk).sum(1)[:, None] + 10)
roc /= np.linalg.norm(roc, axis=1, keepdims=True) + 1e-9
mapv = np.zeros((NIT, 8)); draws = np.zeros((NIT, NCH, 8), np.float32); acc = []
for a in range(0, NIT, CH):
    b = slice(a, min(a + CH, NIT)); n = b.stop - b.start
    x = roc[b].copy()
    for it in range(300):                                   # Riemannian ascent, step normalised by curvature scale
        sx = BETA * np.einsum("nd,nmd->nm", x, Uim[b]); p = np.exp(sx - np.logaddexp(sx, rest[b]))
        g = BETA * np.einsum("nm,nmd->nd", clk[b] - p, Uim[b]); g -= (g * x).sum(1, keepdims=True) * x
        h = BETA ** 2 * (p * (1 - p)).sum(1, keepdims=True) / 8 + BETA * clk[b].sum(1, keepdims=True) / 8 + 1.0
        x = x + 0.5 * g / h; x /= np.linalg.norm(x, axis=1, keepdims=True)
    mapv[b] = x
    sd = 1 / np.sqrt(h)                                     # proposal scale ~ posterior sd per tangent dim
    X = np.repeat(x[:, None], NCH, 1); L = loglik(X, b); na = 0
    for it in range(400):
        z = rng.standard_normal(X.shape) * (0.9 * sd[:, :, None] if it < 400 else 1)
        Y = X + z; Y /= np.linalg.norm(Y, axis=-1, keepdims=True)          # symmetric on the sphere (uniform prior)
        Ly = loglik(Y, b); ok = np.log(rng.random(L.shape)) < Ly - L
        X[ok] = Y[ok]; L[ok] = Ly[ok]; na += ok.mean()
    draws[b] = X; acc.append(na / 400)
say(f"MAP + MCMC done, accept {np.mean(acc):.2f}, mean cos(MAP,true) {(mapv * vt).sum(1).mean():.3f} plug {(plug * vt).sum(1).mean():.3f} roc {(roc * vt).sum(1).mean():.3f}")
pm = draws.mean(1).astype(np.float64); pmn = pm / np.linalg.norm(pm, axis=1, keepdims=True)
say(f"|posterior mean| median {np.median(np.linalg.norm(pm, axis=1)):.3f}; cos(pm dir,true) {(pmn * vt).sum(1).mean():.3f}")
ut = sphere(NT); idx = np.array([rng.choice(NIT, 10, replace=False) for _ in range(NT)])
st = BETA * np.einsum("nd,njd->nj", ut, vt[idx]); ct = choose(st); yt = np.zeros((NT, 10)); r = np.arange(NT); yt[r[ct >= 0], ct[ct >= 0]] = 1
pr = np.zeros((NT, 10))
for a in range(0, NT, 2000):
    b = slice(a, a + 2000)
    sdd = BETA * np.einsum("nd,njkd->njk", ut[b], draws[idx[b]].astype(np.float64))         # (n,10,NCH)
    pr[b] = (np.exp(sdd) / (np.exp(B0) + np.exp(sdd).sum(1, keepdims=True))).mean(2)
out = {"oracle": st, "plug-in clicker mean": np.einsum("nd,njd->nj", ut, plug[idx]), "rocchio 0.8": np.einsum("nd,njd->nj", ut, roc[idx]),
       "MAP": np.einsum("nd,njd->nj", ut, mapv[idx]), "post. mean dir": np.einsum("nd,njd->nj", ut, pmn[idx]),
       "post. mean (shrunk dot)": np.einsum("nd,njd->nj", ut, pm[idx]), "Bayes predictive": pr}
res = {}
for k, sc in out.items():
    res[k] = sc; print(f"  ITEM M={M} beta={BETA}: {k:26s} global {AUC(yt.ravel(), sc.ravel()):.4f} within {within_auc(sc.ravel(), yt.ravel()):.4f}", flush=True)
# paired bootstrap over test events for within-AUC deltas vs MAP
hc = yt.sum(1) > 0
for k in ("post. mean (shrunk dot)", "Bayes predictive", "rocchio 0.8"):
    d = []
    for bi in range(40):
        e = rng.choice(NT, NT); e = e[hc[e]]
        d.append(within_auc(res[k][e].ravel(), yt[e].ravel()) - within_auc(res["MAP"][e].ravel(), yt[e].ravel()))
    print(f"  delta within vs MAP: {k:26s} {np.mean(d):+.4f} +- {np.std(d):.4f}", flush=True)
say("done")
