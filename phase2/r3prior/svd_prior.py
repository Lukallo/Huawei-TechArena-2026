# #156 (rescoped): priors on degree-normalised SVD user vectors (#69 recipe, comps 1..12).
# x_u = Mn_u @ V (= U S). Noise model: x_u = z_u + e, e ~ N(0, c * s2_u I), s2_u = sum_j Mn_uj^2 |V_j|^2 / k.
# Priors fit on heavy users' x (standardised): Gaussian shrinkage, GMM posterior mean, DDPM denoiser (Tweedie / DDIM from the
# matching noise level). Score = x_hat . V_i, added (standardised) to the counts logit, cross-fit by user half. S1 / S2.
import sys, time, numpy as np, pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import svds
from scipy.optimize import minimize
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
SPLIT = sys.argv[1]; KMIN = int(sys.argv[2]) if len(sys.argv) > 2 else 10; K = 12; T0 = 1736121600; DAY = 86400; t00 = time.time()
Z = np.load('ev_r3.npz', allow_pickle=True); it, y, ue, et, users = Z['it'], Z['y'], Z['ue'], Z['et'], Z['users']
nu, ni = len(users), len(Z['items']); mask = it >= 0; itc = np.where(mask, it, 0)
CUT = T0 + (2 if SPLIT == 'S1' else 1) * DAY; tr = et < CUT; te = (et >= CUT) & (et < CUT + DAY) & (y >= 0)
cy = np.flatnonzero(tr & (y >= 0)); cu, ci = ue[cy], it[cy, y[cy]]
M = csr_matrix((np.ones(len(cy)), (cu, ci)), shape=(nu, ni)); M.data[:] = 1.0
ru = np.asarray(M.sum(1)).ravel(); ri = np.asarray(M.sum(0)).ravel(); Mn = diags(1 / np.sqrt(ru + 1)) @ M @ diags(1 / np.sqrt(ri + 1))
Uk, S, Vt = svds(Mn, k=K + 1); o = np.argsort(-S); V = Vt[o][1:K + 1].T             # (ni, K), comp 0 dropped
X = np.asarray(Mn @ V)                                                                 # (nu, K) = U S on comps 1..K
s2 = np.asarray(Mn.multiply(Mn) @ (V ** 2).sum(1)).ravel() / K                         # per-user noise variance per dim (c = 1)
# ---- counts features on test slates (as svd_vs_counts.py)
clk = set((cu * 100000 + ci).tolist()); shw = set(); ti = np.flatnonzero(tr)
for s in range(3):
    m = mask[ti, s] & (y[ti] != s); shw.update((ue[ti][m] * 100000 + it[ti, s][m]).tolist())
ute, ite, yte, mte = ue[te], itc[te], y[te], mask[te]; keys = ute[:, None] * 100000 + ite
fc = np.isin(keys, np.fromiter(clk, np.int64)).astype(float); fs = np.isin(keys, np.fromiter(shw, np.int64)).astype(float) * (1 - fc)
sh = np.bincount(itc[tr][mask[tr]], minlength=ni).astype(float); cl = np.bincount(ci, minlength=ni).astype(float); g = cl.sum() / sh.sum()
C = np.log((cl + 20 * g) / (sh + 20))[ite]
half = (np.frombuffer(b''.join(bytes.fromhex(s[4:12]) for s in users[ute]), dtype='>u4') % 2).astype(int)
nb = ru[ute]; bk = np.digitize(nb, [0.5, 2.5, 5.5, 10.5]); BKN = ['0', '1-2', '3-5', '6-10', '11+']
B = np.random.default_rng(0)
def combo(cols):
    Xc = np.stack(cols, -1); out = np.zeros(len(yte))
    for h in (0, 1):
        a, b_ = half != h, half == h
        def f(w):
            s = np.where(mte[a], Xc[a] @ w, -1e9); mm = s.max(1, keepdims=True); P = np.exp(s - mm); Zs = P.sum(1); P /= Zs[:, None]
            ll = (mm[:, 0] + np.log(Zs) - s[np.arange(a.sum()), yte[a]]).mean(); P[np.arange(a.sum()), yte[a]] -= 1
            return ll, np.einsum('es,esk->k', P * mte[a], Xc[a]) / a.sum()
        w = minimize(f, np.zeros(Xc.shape[-1]), jac=True, method='L-BFGS-B').x
        s = np.where(mte[b_], Xc[b_] @ w, -1e9); mm = s.max(1, keepdims=True)
        out[b_] = mm[:, 0] + np.log(np.exp(s - mm).sum(1)) - s[np.arange(b_.sum()), yte[b_]]
    return out
def se(d):
    gg = np.bincount(ute, d, nu); return np.std([gg[B.integers(0, nu, nu)].sum() / len(d) for _ in range(300)])
ll_cnt = combo([fc, fs, C])
def score(Xh):
    sv = np.einsum('ek,esk->es', Xh[ute], V[ite]); return (sv - sv.mean()) / sv.std()
ll_raw = combo([fc, fs, C, score(X)])
print(f'{SPLIT}: test slates {len(yte)}, users by fit clicks ' + str(dict(zip(BKN, np.bincount(bk, minlength=5).tolist()))) + f'; prior set (>= {KMIN} clicks) {(ru >= KMIN).sum()} users; {time.time() - t00:.0f}s', flush=True)
def show(name, ll, ref, refname):
    d = ref - ll; byb = ' '.join(f'{BKN[k]}:{d[bk == k].mean():+.4f}' for k in range(5) if (bk == k).any())
    print(f'{name:28s} vs {refname}: {d.mean():+.4f} (SE {se(d):.4f}) halves {d[half == 0].mean():+.4f}/{d[half == 1].mean():+.4f} | by clicks {byb}', flush=True)
show('raw SVD12', ll_raw, ll_cnt, 'counts')
# ---- standardise on heavy users
Hm = ru >= KMIN; mu = X[Hm].mean(0); sd = X[Hm].std(0) + 1e-9
Xs = (X - mu) / sd; s2s = s2[:, None] / sd ** 2                                        # per-user per-dim noise var (c = 1), standardised
H = Xs[Hm]; noise_h = s2s[Hm].mean(0)
print('heavy users: mean noise var per dim (c=1) %.3f; light (1-2 clicks) %.3f' % (noise_h.mean(), s2s[(ru >= 1) & (ru <= 2)].mean()), flush=True)
res = {}
for c in (0.5, 1.0, 2.0):
    Sig = c * s2s                                                                       # (nu, K)
    # Gaussian shrinkage with deconvolved prior variance
    tau2 = np.maximum(H.var(0) - c * noise_h, 0.05)
    Xg = (tau2 / (tau2 + Sig)) * Xs
    res[f'gauss c{c}'] = Xg
# GMM on heavy users (deconvolution ignored: heavy noise is small); posterior mean with each user's noise
gm = min((GaussianMixture(k, covariance_type='full', reg_covar=1e-3, random_state=0).fit(H) for k in (1, 2, 4, 8, 16)), key=lambda m: m.bic(H))
print(f'GMM: BIC picked K={gm.n_components}', flush=True)
for c in (0.5, 1.0, 2.0):
    Sig = c * s2s; post = np.zeros_like(Xs); logw = np.zeros((nu, gm.n_components)); means = np.zeros((gm.n_components, nu, K))
    for k in range(gm.n_components):
        Ck = gm.covariances_[k]; mk = gm.means_[k]
        for u in range(nu):
            A = Ck + np.diag(Sig[u]); r = Xs[u] - mk; sol = np.linalg.solve(A, r)
            means[k, u] = mk + Ck @ sol; logw[u, k] = np.log(gm.weights_[k]) - 0.5 * (r @ sol + np.linalg.slogdet(A)[1])
    w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    res[f'gmm c{c}'] = np.einsum('uk,kud->ud', w, means)
# DDPM prior on heavy users
TT = 200; beta = np.linspace(1e-4, 0.04, TT); abar = np.cumprod(1 - beta); snr_sig = np.sqrt((1 - abar) / abar)
rng = np.random.default_rng(0); REP = max(20, 300000 // len(H)); tt = rng.integers(0, TT, len(H) * REP)
x0 = np.repeat(H, REP, 0); eps = rng.standard_normal(x0.shape); xt = np.sqrt(abar[tt])[:, None] * x0 + np.sqrt(1 - abar[tt])[:, None] * eps
def tfe(t): t = np.asarray(t, float); return np.stack([np.sin(np.pi * t / TT * k) for k in (1, 2, 4, 8)] + [np.cos(np.pi * t / TT * k) for k in (1, 2, 4, 8)], -1)
net = MLPRegressor(hidden_layer_sizes=(256, 256, 256), alpha=1e-3, batch_size=2048, max_iter=30, early_stopping=True, random_state=0).fit(np.hstack([xt, tfe(tt)]), eps)
print(f'denoiser val R2 {net.best_validation_score_:.4f} on {len(xt)} samples, {time.time() - t00:.0f}s', flush=True); del x0, eps, xt
def eps_hat(x, t): return net.predict(np.hstack([x, tfe(t)]))
for c in (0.5, 1.0, 2.0):
    sig = np.sqrt(c * s2s.mean(1)); t_u = np.clip(np.searchsorted(snr_sig, sig), 0, TT - 1)   # timestep whose noise matches the user's
    a = abar[t_u][:, None]; xt_u = np.sqrt(a) * Xs
    x0_tw = (xt_u - np.sqrt(1 - a) * eps_hat(xt_u, t_u)) / np.sqrt(a); res[f'diff-tweedie c{c}'] = x0_tw
    # DDIM (deterministic reverse chain) from t_u down to 0 in <= 20 steps
    x = xt_u.copy(); tcur = t_u.copy()
    for _ in range(20):
        nxt = np.maximum(tcur - np.maximum(t_u // 20, 1), -1); act = tcur >= 0
        if not act.any(): break
        ac = abar[np.maximum(tcur, 0)][:, None]; e = eps_hat(x, np.maximum(tcur, 0)); x0p = (x - np.sqrt(1 - ac) * e) / np.sqrt(ac)
        an = np.where(nxt[:, None] >= 0, abar[np.maximum(nxt, 0)][:, None], 1.0)
        x = np.where(act[:, None], np.sqrt(an) * x0p + np.sqrt(1 - an) * e, x); tcur = np.where(act, nxt, tcur)
    res[f'diff-ddim c{c}'] = x
for name, Xh in res.items():
    ll = combo([fc, fs, C, score(Xh * sd + mu)]); show(name, ll, ll_raw, 'raw SVD')
print(f'done {time.time() - t00:.0f}s')
