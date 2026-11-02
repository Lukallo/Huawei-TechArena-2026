"""fm-bomb-1 H2b: on the replica (S^7 uniform users/items, random slates, MNL beta, no-click utility b0 set for 63 % clicked
events), how much does an exact Bayes posterior predictive gain over plug-in / Rocchio / MAP point estimates, per side?
User side: K events per user, items known.  Item side: M impressions per item, users known.  No real data touched."""
import sys, time
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
from fm_d3_common import within_auc
t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
rng = np.random.default_rng(0)
BETA = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
def sphere(*shape):
    x = rng.standard_normal((*shape, 8)); return x / np.linalg.norm(x, axis=-1, keepdims=True)
def lse(a, axis=-1):
    m = a.max(axis, keepdims=True); return (m + np.log(np.exp(a - m).sum(axis, keepdims=True))).squeeze(axis)
# b0 for 63 % clicked events
u = sphere(200000); v = sphere(200000, 10); s = BETA * np.einsum("ed,ekd->ek", u, v)
lo, hi = -10, 10
for _ in range(40):
    mid = (lo + hi) / 2; pa = 1 - 1 / (1 + np.exp(s - mid).sum(1)); lo, hi = (mid, hi) if pa.mean() > 0.629 else (lo, mid)
B0 = mid; say(f"beta {BETA} b0 {B0:+.3f}")
def choose(s):  # s: (..., 10) utilities; returns choice index 0..9 or -1 (no click)
    z = np.exp(np.concatenate([np.full(s.shape[:-1] + (1,), B0), s], -1)); p = z / z.sum(-1, keepdims=True)
    return (p.cumsum(-1) < rng.random(s.shape[:-1] + (1,))).sum(-1) - 1
S = 16384; G = sphere(S)                                                   # shared posterior grid
def map_ascent(x0, grad_fn, steps=40, lr=0.05):
    x = x0.copy()
    for _ in range(steps):
        g = grad_fn(x); g -= (g * x).sum(1, keepdims=True) * x; x += lr * g; x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x

def user_side(NUSR=6000, K=13, CH=60):
    u = sphere(NUSR); V = sphere(NUSR, K, 10); s = BETA * np.einsum("nd,nkjd->nkj", u, V); c = choose(s)      # (n,K)
    test = sphere(NUSR, 10); st = BETA * np.einsum("nd,njd->nj", u, test); ct = choose(st)
    yt = np.zeros((NUSR, 10)); r = np.arange(NUSR); yt[r[ct >= 0], ct[ct >= 0]] = 1
    clk = (c >= 0); Vc = np.take_along_axis(V, np.maximum(c, 0)[..., None, None].repeat(8, 3), 2)[:, :, 0] * clk[..., None]
    plug = Vc.sum(1); plug /= np.linalg.norm(plug, axis=1, keepdims=True) + 1e-9
    skip = V.sum((1, 2)) - Vc.sum(1); nsk = K * 10 - clk.sum(1)
    roc = Vc.sum(1) / np.maximum(clk.sum(1), 1)[:, None] - 0.8 * skip / (nsk[:, None] + 10)
    roc /= np.linalg.norm(roc, axis=1, keepdims=True) + 1e-9
    pm = np.zeros((NUSR, 8)); bayes = np.zeros((NUSR, 10)); mapv = np.zeros((NUSR, 8))
    for a in range(0, NUSR, CH):
        b = slice(a, a + CH); Vb = V[b]; cb = c[b]; n = Vb.shape[0]
        sg = BETA * np.einsum("sd,nkjd->nskj", G, Vb)                                   # (n,S,K,10)
        full = lse(np.concatenate([np.full(sg.shape[:-1] + (1,), B0), sg], -1))        # (n,S,K)
        num = np.where(cb[:, None, :] >= 0, np.take_along_axis(sg, np.maximum(cb, 0)[:, None, :, None].repeat(S, 1), 3)[..., 0], B0)
        ll = (num - full).sum(2); w = np.exp(ll - ll.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)   # (n,S)
        pm[b] = w @ G
        stg = BETA * np.einsum("sd,njd->nsj", G, test[b]); pg = np.exp(stg) / (np.exp(B0) + np.exp(stg).sum(2, keepdims=True))
        bayes[b] = np.einsum("ns,nsj->nj", w, pg)
        def grad(x):
            sx = BETA * np.einsum("nd,nkjd->nkj", x, Vb); z = np.exp(np.concatenate([np.full(sx.shape[:-1] + (1,), B0), sx], -1)); p = z / z.sum(-1, keepdims=True)
            onehot = np.zeros_like(sx); kk, jj = np.nonzero(cb >= 0); onehot[kk, jj, cb[kk, jj]] = 1
            return BETA * np.einsum("nkj,nkjd->nd", onehot - p[..., 1:], Vb)
        mapv[b] = map_ascent(pm[b] / (np.linalg.norm(pm[b], axis=1, keepdims=True) + 1e-9), grad)
    pmn = pm / (np.linalg.norm(pm, axis=1, keepdims=True) + 1e-9)
    out = {"oracle": np.einsum("nd,njd->nj", u, test), "plug-in click mean": np.einsum("nd,njd->nj", plug, test),
           "rocchio 0.8": np.einsum("nd,njd->nj", roc, test), "MAP (clicks+skips)": np.einsum("nd,njd->nj", mapv, test),
           "post. mean dir": np.einsum("nd,njd->nj", pmn, test), "post. mean dir x |pm| (shrunk dot)": np.einsum("nd,njd->nj", pm, test),
           "Bayes predictive": bayes}
    for k, sc in out.items():
        print(f"  USER side K={K}: {k:36s} global {AUC(yt.ravel(), sc.ravel()):.4f} within {within_auc(sc.ravel(), yt.ravel()):.4f}", flush=True)

def item_side(NIT=6000, M=61, CH=40):
    v = sphere(NIT); Uim = sphere(NIT, M); O = sphere(NIT, M, 9)                      # each impression: a user, 9 other items
    so = BETA * np.einsum("nmd,nmjd->nmj", Uim, O); si = BETA * np.einsum("nd,nmd->nm", v, Uim)
    c = choose(np.concatenate([si[..., None], so], -1)); clk = c == 0                 # 0 = our item clicked
    # test: fresh users, slates of 10 estimated items
    NT = NIT // 10 * 4; ut = sphere(NT); idx = np.array([rng.permutation(NIT)[:10] for _ in range(NT)])
    st = BETA * np.einsum("nd,njd->nj", ut, v[idx]); ct = choose(st); yt = np.zeros((NT, 10)); r = np.arange(NT); yt[r[ct >= 0], ct[ct >= 0]] = 1
    plug = (Uim * clk[..., None]).sum(1); plug /= np.linalg.norm(plug, axis=1, keepdims=True) + 1e-9
    roc = (Uim * clk[..., None]).sum(1) / np.maximum(clk.sum(1), 1)[:, None] - 0.8 * (Uim * (~clk)[..., None]).sum(1) / ((~clk).sum(1)[:, None] + 10)
    roc /= np.linalg.norm(roc, axis=1, keepdims=True) + 1e-9
    pm = np.zeros((NIT, 8)); mapv = np.zeros((NIT, 8)); W = np.zeros((NIT, S), np.float32)
    rest = lse(np.concatenate([np.full(so.shape[:-1] + (1,), B0), so], -1))          # (n,M) lse of the alternatives
    cho = np.where(c > 0, np.take_along_axis(so, np.maximum(c - 1, 0)[..., None], 2)[..., 0], B0)   # utility of the chosen alt
    for a in range(0, NIT, CH):
        b = slice(a, a + CH); n = min(CH, NIT - a)
        sg = BETA * np.einsum("sd,nmd->nsm", G, Uim[b])                                  # (n,S,M)
        full = np.logaddexp(sg, rest[b][:, None, :])
        num = np.where(clk[b][:, None, :], sg, cho[b][:, None, :])
        ll = (num - full).sum(2); w = np.exp(ll - ll.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        pm[b] = w @ G; W[b] = w
        def grad(x):
            sx = BETA * np.einsum("nd,nmd->nm", x, Uim[b]); p = np.exp(sx - np.logaddexp(sx, rest[b]))
            return BETA * np.einsum("nm,nmd->nd", clk[b] - p, Uim[b])
        mapv[b] = map_ascent(pm[b] / (np.linalg.norm(pm[b], axis=1, keepdims=True) + 1e-9), grad)
    pmn = pm / (np.linalg.norm(pm, axis=1, keepdims=True) + 1e-9)
    # Bayes predictive for the test slates: E over each item's posterior independently of softmax -> approximate by
    # sampling 64 posterior draws per item (independent across items) and averaging the softmax probs
    D = 64; draws = np.stack([G[rng.choice(S, D, p=(lambda w: w / w.sum())(W[i].astype(np.float64)))] for i in range(NIT)])   # (NIT,D,8)
    sd = BETA * np.einsum("nd,njkd->njk", ut, draws[idx]); pr = np.exp(sd) / (np.exp(B0) + np.exp(sd).sum(1, keepdims=True))
    out = {"oracle": st, "plug-in clicker mean": np.einsum("nd,njd->nj", ut, plug[idx]), "rocchio 0.8": np.einsum("nd,njd->nj", ut, roc[idx]),
           "MAP (clicks+skips)": np.einsum("nd,njd->nj", ut, mapv[idx]), "post. mean dir": np.einsum("nd,njd->nj", ut, pmn[idx]),
           "post. mean (shrunk dot)": np.einsum("nd,njd->nj", ut, pm[idx]), "Bayes predictive (64 draws)": pr.mean(2)}
    for k, sc in out.items():
        print(f"  ITEM side M={M}: {k:36s} global {AUC(yt.ravel(), sc.ravel()):.4f} within {within_auc(sc.ravel(), yt.ravel()):.4f}", flush=True)

user_side(K=13); user_side(K=20); item_side(M=61); item_side(M=110)
say("done")
