# Discoverer round 7 (lab round): item-vector estimators on twin v3, scored against the known truth.
# Shared pieces: twin loading, per-event visible history, production SVD init + softmax fine-tune + 8-sphere
# projection, a torch port of sphere_fit.py with switches for the candidate estimators, and the evaluator
# (Procrustes cos to truth; r6_cmp's light estimator with the taste column swapped, over fixed label draws).
# Run scripts from the repo root.
import os, sys, json, time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score as AUC
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.getcwd())
from r6_common import T0, DAY, C4, NU, NI, K, F32, unit, log, mem, basis, user_sum, group_means, first_events

WORLD = os.environ.get('WORLD', 'twin')
TW_DIR = 'data/twin_v3' if WORLD == 'twin' else 'data/r7_real'; os.makedirs(TW_DIR, exist_ok=True)
PREP = f'{TW_DIR}/r7_prep.npz'; EVF = f'{TW_DIR}/r7_eval.npz'
LAB_LOG = os.path.join(HERE, 'r7_lab.jsonl' if WORLD == 'twin' else 'r7_real.jsonl')
HL = 20


def ram(tag):
    free, rss, peak = mem(); log(f'[mem {tag}] free {free:.2f} GB, rss {rss:.2f} GB, peak {peak:.2f} GB')
    if free < 0.8:
        raise SystemExit('free RAM below 0.8 GB: stopping so the executors keep running')


def load_world():
    if WORLD == 'real':
        from r6_common import load_real, rep_flags
        R = load_real(); rep, rnk = rep_flags(R['cand'], R['hoff'], R['hitem']); nE = len(R['eu'])
        Ev = np.load('data/eval.npz')
        hu = np.r_[R['eu'][np.repeat(np.arange(nE), np.diff(R['hoff']))], Ev['e_user'].astype(np.int64)[np.repeat(np.arange(len(Ev['e_ts'])), np.diff(Ev['h_off']))]]
        hi = np.r_[R['hitem'], Ev['h_item'].astype(np.int32)]; ht = np.r_[R['hts'], Ev['h_ts'].astype(np.int64)]
        key = np.unique((hu * NI + hi) * 2**22 + (ht - ht.min()) // 60)
        return dict(eu=R['eu'], ets=R['ets'], C=R['cand'].astype(np.int64), Y=R['Y'].astype(bool), rep=rep, rnk=rnk,
                    Lev=np.diff(R['hoff']).clip(0, 20), cl_u=((key // 2**22) // NI).astype(np.int64),
                    cl_i=((key // 2**22) % NI).astype(np.int64), cl_t=(key % 2**22) * 60 + ht.min(), Vt=None, lab=None,
                    params={}, hoff=R['hoff'], hitem=R['hitem'], imp_all=np.bincount(np.r_[R['cand'].ravel(), Ev['r_item']], minlength=NI).astype(np.float64))
    T = np.load('data/train.npz'); TW = np.load(f'{TW_DIR}/twin.npz'); TR = np.load(f'{TW_DIR}/truth.npz')
    return dict(eu=T['e_user'].astype(np.int64), ets=T['e_ts'].astype(np.int64), C=TW['C'].astype(np.int64),
                Y=TW['y'].astype(bool), rep=TW['rep'], rnk=TW['rnk'], Lev=TW['Lev'],
                cl_u=TW['cl_u'].astype(np.int64), cl_i=TW['cl_i'].astype(np.int64), cl_t=TW['cl_t'].astype(np.int64),
                Vt=TR['V'], lab=TR['lab'], params=json.loads(str(TR['params'])))


def event_history(eu, ets, cl_u, cl_i, cl_t):
    """(nE, 20) right-aligned visible history (clicks of the user strictly before the event), -1 padded."""
    tmin = min(cl_t.min(), ets.min()); B = np.int64(2) ** 35
    kc = cl_u * B + (cl_t - tmin); o = np.argsort(kc, kind='stable'); kc = kc[o]; ci = cl_i[o]
    pos = np.searchsorted(kc, eu * B + (ets - tmin), 'left'); st = np.searchsorted(kc, eu * B, 'left')
    L = np.minimum(pos - st, HL); H = np.full((len(eu), HL), -1, np.int32)
    for j in range(HL):
        has = L > j; H[has, HL - 1 - j] = ci[pos[has] - 1 - j]
    return H, L


def svd_init(cu, ci, k=14, row=0.4, col=0.35):
    lk, lc = np.unique(cu * NI + ci, return_counts=True)
    X = sp.csr_matrix((1 + np.log(lc).astype(F32), (lk // NI, lk % NI)), shape=(NU, NI))
    rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), row)) @ X
    cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), col))
    _, s_, Vt_ = svds(X.astype(np.float64), k=k, random_state=0)
    return unit((Vt_.T * np.sqrt(s_)).astype(F32))


def warm_events(cu, ci, ct, imp, seed=0, ncomp=9):
    """pipeline.warm_events on the twin: clicked warm-up item vs 9 impression-rate companions; history = the user's
    20 nearest other pre-cutoff clicks."""
    rng = np.random.default_rng(seed)
    o = np.lexsort((ct, cu)); u, i, ts = cu[o], ci[o], ct[o]
    tgt = np.flatnonzero(ts < T0); H = np.full((len(tgt), HL), -1, np.int32); k = 0
    for d in [x for j in range(1, HL // 2 + 1) for x in (-j, j)]:
        src = tgt + d; ok = (src >= 0) & (src < len(u)); ok[ok] &= u[src[ok]] == u[tgt[ok]]
        H[ok, k] = i[src[ok]]; k += 1
    Cc = rng.choice(NI, size=(len(tgt), ncomp), p=imp / imp.sum())
    return np.c_[i[tgt], Cc].astype(np.int32), H, u[tgt]


def project8(V):
    Vc = V - V.mean(0); return unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(F32)


# ============================================================================ evaluator
_EV = None
def _ev():
    global _EV
    if _EV is None:
        _EV = dict(np.load(EVF))
    return _EV


def align(Vh, Vt, w):
    Uo, _, Wt = np.linalg.svd((Vh * w[:, None]).T @ (Vt * w[:, None])); return unit(Vh @ (Uo @ Wt))


def cos_metrics(Vh, Vt=None):
    E = _ev(); Vt = E['Vt'] if Vt is None else Vt
    Va = align(Vh.astype(np.float64), Vt.astype(np.float64), np.sqrt(E['nimp_pre']))
    c = (Va * Vt).sum(1); seen = E['nimp_pre'] > 0; wv = E['nval']
    return dict(cos_all=float(c.mean()), cos_seen=float(c[seen].mean()), cos_val=float((c * wv).sum() / wv.sum()))


def _stack(cols):
    X = np.stack(cols, 2).astype(np.float64); f = X.reshape(-1, X.shape[2])
    return (X - f.mean(0)) / (f.std(0) + 1e-9)


def fit_mnl(X, Z, Y, sel):
    Xs, Zs, Ys = X[sel], np.c_[np.ones(sel.sum()), Z[sel]], Y[sel]; has = Ys.any(1); nb = X.shape[2]
    def f(w):
        z = Xs @ w[:nb]; zo = Zs @ w[nb:]; mx = np.maximum(z.max(1), zo)
        ez = np.exp(z - mx[:, None]); eo = np.exp(zo - mx); S = ez.sum(1) + eo
        p = ez / S[:, None]; po = eo / S
        ll = np.where(has, (z * Ys).sum(1), zo) - mx - np.log(S)
        return -ll.sum(), -np.r_[np.einsum('bk,bkd->d', Ys - p, Xs), Zs.T @ ((~has) - po)]
    w0 = np.zeros(nb + Zs.shape[1]); w0[nb] = 2.5
    return minimize(f, w0, jac=True, method='L-BFGS-B').x


def pred_mnl(X, Z, w):
    nb = X.shape[2]; z = X @ w[:nb]; zo = np.c_[np.ones(len(Z)), Z] @ w[nb:]; mx = np.maximum(z.max(1), zo)
    ez = np.exp(z - mx[:, None]); return ez / (ez.sum(1) + np.exp(zo - mx))[:, None]


def ev_within(P, Y):
    has = Y.any(1); s = P[has]; sc = s[Y[has]][:, None]
    return float((((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9).mean())


def rocchio(Vx, alpha=0.8):
    E = _ev()
    Qa = user_sum(E['cu'], E['ci'], Vx); Qb = user_sum(E['su'], E['si'], Vx); nc = E['nc'][:, None]; ns = E['ns'][:, None]
    return unit(Qa / np.maximum(nc, 1) - alpha * (ns / (ns + 50)) * Qb / np.maximum(ns, 1))


def taste_cols(Vh, scale=None):
    """Rocchio cos taste on the val candidates; scale (NI,) multiplies candidate vectors (posterior shrinkage)."""
    E = _ev(); Q = rocchio(Vh); U = E['U']; Cv = E['Cv']
    t = np.einsum('bd,bkd->bk', Q[U], Vh[Cv])
    if scale is not None:
        t = t * scale[Cv]
    return t


def evaluate(Vh, name, scale=None, R=None, extra=None, write=True):
    """cos to truth + twin AUCs of the light estimator (cross-fitted, mean over the cached label draws)."""
    E = _ev(); Vh = unit(np.asarray(Vh, np.float64)).astype(F32)
    out = dict(method=name, **(cos_metrics(Vh) if 'Vt' in E else dict(cos_all=np.nan, cos_seen=np.nan, cos_val=np.nan)))
    t = taste_cols(Vh, scale); U = E['U']; nlc = np.log1p(E['nc'][U])[:, None]
    base = [E[c] for c in ('grp', 'win', 'lpi', 'rep', 'reprec', 'pop')]
    X = _stack([t, t * nlc] + base); Xp = _stack([t, t * nlc, t * E['pop']] + base)
    Z = E['Z']; draws = E['draws'] if R is None else E['draws'][:R]; half = E['half']
    r, rp, tw = [], [], []
    for Yd in draws:
        for XX, acc in ((X, r), (Xp, rp)):
            P = np.zeros(Yd.shape)
            for h in (half, ~half):
                P[~h] = pred_mnl(XX[~h], Z[~h], fit_mnl(XX, Z, Yd, h))
            acc.append((AUC(Yd.ravel(), P.ravel()), ev_within(P, Yd), AUC(Yd.any(1), P.sum(1))))
        tw.append(ev_within(t + 1e-9 * np.random.default_rng(0).random(t.shape), Yd))
    m = np.mean(r, 0); mp = np.mean(rp, 0)
    out.update(glob=float(m[0]), within=float(m[1]), has=float(m[2]), glob_tp=float(mp[0]), within_tp=float(mp[1]),
               taste_within=float(np.mean(tw)), se_glob=float(np.std([x[0] for x in r]) / np.sqrt(len(r))))
    if extra:
        out.update(extra)
    log(f"EVAL {name:34s} cos all/seen/val {out['cos_all']:.4f}/{out['cos_seen']:.4f}/{out['cos_val']:.4f} | "
        f"global {out['glob']:.5f} within {out['within']:.5f} | +t*pop global {out['glob_tp']:.5f} | taste-only within {out['taste_within']:.5f}")
    if write:
        with open(LAB_LOG, 'a') as f:
            f.write(json.dumps(out) + '\n')
    return out


def noisy_truth(Vt, c_target, seed=5):
    r = np.random.default_rng(seed); Nz = r.standard_normal(Vt.shape).astype(F32); lo, hi = 0.0, 3.0
    for _ in range(30):
        s = (lo + hi) / 2; c = (unit(Vt + s * Nz / np.sqrt(8)) * Vt).sum(1).mean(); lo, hi = (s, hi) if c > c_target else (lo, s)
    return unit(Vt + s * Nz / np.sqrt(8)).astype(F32)
