# #156: round-3 GMM vs diffusion prior on MF-MNL user taste. Time split inside the round-3 feedback.
# usage: python r3_prior.py SPLIT D LAM [KMIN] [ITERS]     SPLIT = S1 (fit days 0-1, test day 2) | S2 (fit day 0, test day 1)
# Writes res_<SPLIT>_D<D>_lam<LAM>.txt lines; caches events in ev_r3.npz.
import os, sys, time, numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
SPLIT, D, LAM = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
KMIN = int(sys.argv[4]) if len(sys.argv) > 4 else 8; ITERS = int(sys.argv[5]) if len(sys.argv) > 5 else 200
T0 = 1736121600; DAY = 86400; f32 = np.float32; t0 = time.time()
OUT = open(f'res_{SPLIT}_D{D}_lam{LAM}.txt', 'w')
def log(s): print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
# ---------------- events (cached)
if not os.path.exists('ev_r3.npz'):
    Dd = 'C:/ta/data/r3in/'
    F = pd.concat([pd.read_parquet(f'{Dd}feedback_long.part{i}of4.parquet') for i in range(1, 5)], ignore_index=True)
    ec = F.event_id.astype('category').cat.codes.values; uc = F.user_id.astype('category'); ic = F.itemID.astype('category')
    U_ids = np.array(uc.cat.categories); I_ids = np.array(ic.cat.categories); uc = uc.cat.codes.values.astype(np.int64); ic = ic.cat.codes.values.astype(np.int64)
    ts = F.timestamp.values; ck = F.clicked.values.astype(np.int64); del F
    o = np.lexsort((ic, ec)); ec, uc, ic, ts, ck = ec[o], uc[o], ic[o], ts[o], ck[o]
    start = np.r_[0, np.flatnonzero(np.diff(ec)) + 1]; n = np.diff(np.r_[start, len(ec)]); NE = len(start)
    it = np.full((NE, 3), -1, np.int64); y = np.full(NE, -1, np.int64); row = np.repeat(np.arange(NE), n); pos = np.arange(len(ec)) - np.repeat(start, n)
    k = pos < 3; it[row[k], pos[k]] = ic[k]; cl = np.flatnonzero(ck == 1); y[row[cl]] = pos[cl]
    ue = uc[start]; et = ts[start]; o = np.argsort(et, kind='stable')
    np.savez('ev_r3.npz', it=it[o], y=y[o], ue=ue[o], et=et[o], users=U_ids, items=I_ids)
Z = np.load('ev_r3.npz', allow_pickle=True); it, y, ue, et = Z['it'], Z['y'], Z['ue'], Z['et']; users, items = Z['users'], Z['items']
nu, ni = len(users), len(items); NE = len(y); mask = it >= 0; itc = np.where(mask, it, 0)
CUT = T0 + (2 if SPLIT == 'S1' else 1) * DAY; tr = et < CUT; te = (et >= CUT) & (et < CUT + DAY) & (y >= 0)
log(f'{SPLIT} D{D} lam{LAM}: events {NE}, train {tr.sum()}, test clicked {te.sum()}, users {nu}, items {ni}, load {time.time() - t0:.0f}s')
# ---------------- history features from train only (static at CUT, like a real round)
ti = np.flatnonzero(tr); clk = set(); shw = set()
for k in ti:
    u = ue[k]
    for s in range(3):
        j = it[k, s]
        if j < 0: continue
        if s == y[k]: clk.add(u * 100000 + j)
        else: shw.add(u * 100000 + j)
keys = ue[:, None] * 100000 + itc
flag_c = np.vectorize(clk.__contains__)(keys[te]).astype(f32); flag_s = np.vectorize(shw.__contains__)(keys[te]).astype(f32) * (1 - flag_c)
sh = np.bincount(itc[tr][mask[tr]], minlength=ni).astype(float); cy = y[tr] >= 0
cl_ = np.bincount(it[tr][cy, :][np.arange(cy.sum()), y[tr][cy]], minlength=ni).astype(float); glob = cl_.sum() / sh.sum()
ctr = np.log((cl_ + 20 * glob) / (sh + 20))
nclk_tr = np.bincount(ue[tr][cy], minlength=nu)
# ---------------- MF-MNL on train events (float32)
ue_t, itc_t, mk_t, y_t = ue[tr], itc[tr], mask[tr], y[tr]; NT = len(y_t); yi = np.flatnonzero(y_t >= 0); yc = y_t[yi]
def logits(U, V, b):
    return np.where(mk_t, np.einsum('ed,esd->es', U[ue_t], V[itc_t]) + b[itc_t], f32(-1e9))
def fit_mf():
    rng = np.random.default_rng(0); x0 = np.concatenate([rng.normal(0, .05, nu * D), rng.normal(0, .05, ni * D), ctr - ctr.mean(), [3.0], np.zeros(nu)])
    def unpack(x):
        o = 0; U = x[o:o + nu * D].reshape(nu, D).astype(f32); o += nu * D; V = x[o:o + ni * D].reshape(ni, D).astype(f32); o += ni * D
        b = x[o:o + ni].astype(f32); o += ni; c0 = x[o]; o += 1; cu = x[o:o + nu].astype(f32); return U, V, b, c0, cu
    def f(x):
        U, V, b, c0, cu = unpack(x); L = logits(U, V, b); L0 = (c0 + cu[ue_t]).astype(f32)
        m = np.maximum(L.max(1), L0); P = np.exp(L - m[:, None]); P0 = np.exp(L0 - m); Zs = P.sum(1) + P0; P /= Zs[:, None]; P0 /= Zs
        ly = L0.copy(); ly[yi] = L[yi, yc]; loss = float((m + np.log(Zs) - ly).sum())
        P[yi, yc] -= 1; P *= mk_t; G0 = P0.copy(); G0[yi] -= 0; G0 = P0 - (y_t < 0)
        Vs = V[itc_t]; A = np.einsum('es,esd->ed', P, Vs); del Vs
        gU = np.stack([np.bincount(ue_t, A[:, d], nu) for d in range(D)], 1); Ue = U[ue_t]
        gV = np.stack([np.bincount(itc_t.ravel(), (P * Ue[:, d:d + 1]).ravel(), ni) for d in range(D)], 1)
        gb = np.bincount(itc_t.ravel(), P.ravel(), ni); gc0 = G0.sum(); gcu = np.bincount(ue_t, G0, nu)
        loss += LAM / 2 * (float((U ** 2).sum()) + float((V ** 2).sum())) + 0.5 * float((cu ** 2).sum()) + 0.5 * float((b ** 2).sum())
        g = np.concatenate([(gU + LAM * U).ravel(), (gV + LAM * V).ravel(), gb + b, [gc0], gcu + cu]) / NT
        return loss / NT, g.astype(float)
    r = minimize(f, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=ITERS)); return unpack(r.x), r.fun
(U0, V, b, c0, cu), nll = fit_mf()
log(f'MF fit: train nll/event {nll:.4f}, |U| med {np.median(np.linalg.norm(U0, axis=1)):.3f}, |V| med {np.median(np.linalg.norm(V, axis=1)):.3f}, {time.time() - t0:.0f}s')
# ---------------- per-user re-estimation under a prior (V, b, c fixed), Adam on -loglik - logprior
L0t = (c0 + cu[ue_t]).astype(f32); Vs_t = V[itc_t]; bs_t = np.where(mk_t, b[itc_t], f32(-1e9))
def lik_grad(U):
    L = np.where(mk_t, np.einsum('ed,esd->es', U[ue_t], Vs_t), 0) + bs_t
    m = np.maximum(L.max(1), L0t); P = np.exp(L - m[:, None]); Zs = P.sum(1) + np.exp(L0t - m); P /= Zs[:, None]
    P[yi, yc] -= 1; P *= mk_t; A = np.einsum('es,esd->ed', P, Vs_t)
    return np.stack([np.bincount(ue_t, A[:, d], nu) for d in range(D)], 1).astype(f32)
QUICK = ITERS < 10
def map_fit(prior_grad, U, steps=5 if QUICK else 150, lr=0.03):
    m1 = np.zeros_like(U); m2 = np.zeros_like(U)
    for t in range(1, steps + 1):
        gr = lik_grad(U) - prior_grad(U, t / steps); m1 = .9 * m1 + .1 * gr; m2 = .999 * m2 + .001 * gr ** 2
        U = (U - lr * (m1 / (1 - .9 ** t)) / (np.sqrt(m2 / (1 - .999 ** t)) + 1e-8)).astype(f32)
    return U
# ---------------- evaluation on test clicked slates
ute, ite, yte, mte = ue[te], itc[te], y[te], mask[te]; half = (np.frombuffer(b''.join(bytes.fromhex(s[4:12]) for s in users[ute]), dtype='>u4') % 2).astype(int)
B = np.random.default_rng(0); NUT = nu
def wll(s):
    s = np.where(mte, s, -1e9); mm = s.max(1, keepdims=True); return mm[:, 0] + np.log(np.exp(s - mm).sum(1)) - s[np.arange(len(yte)), yte], (s.argmax(1) == yte)
def se_of(d):
    g = np.bincount(ute, d, NUT); return np.std([g[B.integers(0, NUT, NUT)].sum() / len(d) for _ in range(200)])
bk = pd.cut(nclk_tr[ute], [-1, 0, 2, 5, 10, 1e9], labels=['0', '1-2', '3-5', '6-10', '11+'])
def report(name, s, ref=None):
    ll, ac = wll(s); line = f'{name:30s} ll {ll.mean():.4f} acc {ac.mean():.4f}'
    if ref is not None:
        d = ref - ll; line += f' | gain {d.mean():+.4f} (SE {se_of(d):.4f}) halves {d[half == 0].mean():+.4f}/{d[half == 1].mean():+.4f}'
        line += ' | by clicks ' + ' '.join(f'{k}:{v:+.4f}' for k, v in pd.Series(d).groupby(bk.codes).mean().items() if k >= 0)
    log(line); return ll
def taste(U): return np.einsum('ed,esd->es', U[ute], V[ite])
# counts model = conditional logit on [flag_c, flag_s, ctr] (+ optional taste), weights fit on one user half, scored on the other
def combo(extra):
    X = [flag_c, flag_s, ctr[ite].astype(f32)] + ([extra] if extra is not None else []); X = np.stack(X, -1)
    out = np.zeros(len(yte))
    for h in (0, 1):
        trm, tem = half != h, half == h
        def f(w):
            s = np.where(mte[trm], X[trm] @ w, -1e9); mm = s.max(1, keepdims=True); P = np.exp(s - mm); Zs = P.sum(1); P /= Zs[:, None]
            ll = (mm[:, 0] + np.log(Zs) - s[np.arange(trm.sum()), yte[trm]]).mean()
            P[np.arange(trm.sum()), yte[trm]] -= 1; return ll, np.einsum('es,esk->k', P * mte[trm], X[trm]) / trm.sum()
        w = minimize(f, np.zeros(X.shape[-1]), jac=True, method='L-BFGS-B').x; out[tem] = 0; out = np.where(tem[:, None], X @ w, out[:, None]) if False else out
        s = X[tem] @ w; s = np.where(mte[tem], s, -1e9); mm = s.max(1, keepdims=True)
        out[tem] = mm[:, 0] + np.log(np.exp(s - mm).sum(1)) - s[np.arange(tem.sum()), yte[tem]]
        if extra is not None: log(f'    half {h} weights flag_c {w[0]:.2f} flag_s {w[1]:.2f} ctr {w[2]:.2f} taste {w[3]:.2f}')
    return out
def report_combo(name, extra, ref=None):
    ll = combo(extra); line = f'{name:30s} combo-ll {ll.mean():.4f}'
    if ref is not None:
        d = ref - ll; line += f' | gain over counts {d.mean():+.4f} (SE {se_of(d):.4f}) halves {d[half == 0].mean():+.4f}/{d[half == 1].mean():+.4f}'
    log(line); return ll
log(f'test users by train clicks: ' + str(pd.Series(bk).value_counts().sort_index().to_dict()))
report('uniform', np.zeros(yte.shape + (3,)))
ll_c = report('item CTR', ctr[ite])
ll_cnt = report_combo('counts (flag_c, flag_s, ctr)', None)
ll_b = report('MF bias only', b[ite].astype(float))
ll_fit = report('MF taste+bias (fit)', taste(U0) + b[ite], ll_b)
report_combo('counts + taste (fit)', taste(U0), ll_cnt)
Ul2 = map_fit(lambda U, a: -LAM * U, U0.copy()); ll_l2 = report('L2 refit', taste(Ul2) + b[ite], ll_b)
H = Ul2[nclk_tr >= KMIN]; log(f'prior training set: {len(H)} users with >= {KMIN} train clicks')
gm = min((GaussianMixture(k, covariance_type='full', reg_covar=1e-3, random_state=0).fit(H) for k in [1, 2, 4, 8, 16, 32]), key=lambda m: m.bic(H))
log(f'GMM: BIC picked K={gm.n_components}')
def gmm_grad(U, a):
    r = gm.predict_proba(U); out = np.zeros_like(U)
    for k in range(gm.n_components): out += (r[:, [k]] * ((gm.means_[k] - U) @ gm.precisions_[k])).astype(f32)
    return out
Ug = map_fit(gmm_grad, Ul2.copy()); report('GMM prior', taste(Ug) + b[ite], ll_l2); report_combo('counts + taste (GMM)', taste(Ug), ll_cnt)
mu, sd = H.mean(0), H.std(0) + 1e-6; X = (H - mu) / sd; TT = 100; beta = np.linspace(1e-4, 0.05, TT); abar = np.cumprod(1 - beta)
rng = np.random.default_rng(0); REP = max(10, 200000 // len(X)); ti_ = rng.integers(0, TT, len(X) * REP); x0 = np.repeat(X, REP, 0); eps = rng.standard_normal(x0.shape)
xt = np.sqrt(abar[ti_])[:, None] * x0 + np.sqrt(1 - abar[ti_])[:, None] * eps
def tfe(t): t = np.asarray(t, float); return np.stack([np.sin(np.pi * t / TT * k) for k in (1, 2, 4)] + [np.cos(np.pi * t / TT * k) for k in (1, 2, 4)] + [t / TT], -1)
net = MLPRegressor(hidden_layer_sizes=(256, 256), alpha=1e-3, batch_size=1024, max_iter=2 if QUICK else 25, early_stopping=True, random_state=0).fit(np.hstack([xt, tfe(ti_)]), eps)
log(f'denoiser: val R2 {net.best_validation_score_:.4f}, {len(xt)} samples')
del xt, x0, eps
def dgrad(tmin):
    def f(U, a):
        t = int(round((1 - a) * (TT // 2) + a * tmin)); Xs = (U - mu) / sd
        return (-net.predict(np.hstack([Xs, np.tile(tfe(t), (len(Xs), 1))])) / np.sqrt(1 - abar[t]) / sd).astype(f32)
    return f
for tmin in (5, 20):
    Ud = map_fit(dgrad(tmin), Ul2.copy()); report(f'diffusion prior t{tmin}', taste(Ud) + b[ite], ll_l2)
    report_combo(f'counts + taste (diff t{tmin})', taste(Ud), ll_cnt)
np.savez(f'U_{SPLIT}_D{D}_lam{LAM}.npz', U0=U0, Ul2=Ul2, Ug=Ug, Ud=Ud, V=V, b=b)
log(f'done {time.time() - t0:.0f}s')
