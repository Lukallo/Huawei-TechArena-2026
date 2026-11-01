# Q38 step 0 (discoverer round 11): is there per-user heterogeneity in the exposure slope beyond twin v3's constant a?
# Per world (real, twin v3 on the same users and timestamps): item factors from the SVD of all pre-C4 impressions of
# that world (r5b_expo definition, k=24, ^0.5 normalisation), user profile e_u = mean factor over the user's pre-C4
# impressions, exposure scores x1 = cos(e_u[1:], f_i[1:]) (ex_cos) and x2 = e_u[1:17].f_i[1:17] (ex1_17), centred within
# event and standardised. Per user and half (pre-C4 days 0-1 vs 2-3), a ridge (lambda) conditional-logit slope on clicked
# events. Statistic: split-half correlation of the slopes over users with >= MINE clicked events in each half; the twin
# value is the noise (plus taste-confound) null. Pass: real - twin >= +0.10 with 2-SE margin (user bootstrap).
# Label-on-label structural diagnostic on pre-C4 data only (no model, no val labels). Run from the repo root.
import os, sys, numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *

MINE = int(os.environ.get('MINE', 5)); LAM = float(os.environ.get('LAM', 2.0)); K = 24
R = load_real(); cand_r, Y_r, eu, ets = R['cand'], R['Y'], R['eu'], R['ets']; del R
TW = np.load('data/twin_v3/twin.npz'); cand_t, Y_t = TW['C'], TW['y']; del TW
day = (ets - T0) // DAY; pre = ets < C4; half = (day >= 2).astype(np.int64)
NU_, NI_ = int(eu.max()) + 1, 50000
log(f'pre-C4 events {pre.sum():,}; mem {mem()}')

def slopes(cand, Y):
    C = cand[pre].astype(np.int64); Yp = Y[pre].astype(np.float64); u = eu[pre]; h = half[pre]
    ru = np.repeat(u, 10); ri = C.ravel()
    key = np.unique(ru * NI_ + ri); M = sp.csr_matrix((np.ones(len(key), np.float32), (key // NI_, key % NI_)), shape=(NU_, NI_))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0); o = np.argsort(-s)
    Fi = Vt[o].T * np.sqrt(s[o]); Fi = (Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    del M, Mn
    nb = np.bincount(ru, minlength=NU_).astype(np.float32); Pb = np.zeros((NU_, K), np.float32); np.add.at(Pb, ru, Fi[ri])
    E_ = Pb / np.maximum(nb, 1)[:, None]
    fi = Fi[C]                                                         # (n,10,K)
    e = E_[u][:, None, :]
    x1 = (e[..., 1:] * fi[..., 1:]).sum(-1) / (np.linalg.norm(E_[u][:, 1:], axis=1)[:, None] + 1e-9)
    x2 = (e[..., 1:17] * fi[..., 1:17]).sum(-1); del fi, e
    ok = (Yp.sum(1) >= 1) & (Yp.sum(1) <= 9)
    out = {}
    for nm, x in (('ex_cos', x1), ('ex1_17', x2)):
        x = x - x.mean(1, keepdims=True); x = x[ok] / x[ok].std(); yy = Yp[ok]; n = yy.sum(1)
        g_id = u[ok] * 2 + h[ok]; G = NU_ * 2
        # global slope first (common a), then per-(user, half) ridge slopes around it
        a = 0.0
        for _ in range(20):
            L = a * x; L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
            Ex = (P * x).sum(1); g = ((yy * x).sum(1) - n * Ex).sum(); H = (n * ((P * x * x).sum(1) - Ex ** 2)).sum(); a += g / H
        th = np.zeros(G)
        for _ in range(15):
            L = th[g_id][:, None] * x; L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
            Ex = (P * x).sum(1)
            g = np.bincount(g_id, (yy * x).sum(1) - n * Ex, minlength=G); H = np.bincount(g_id, n * ((P * x * x).sum(1) - Ex ** 2), minlength=G)
            th += (g - LAM * (th - a)) / (H + LAM)
        cnt = np.bincount(g_id, minlength=G)
        out[nm] = (a, th.reshape(NU_, 2), cnt.reshape(NU_, 2))
    return out

def rank(v):
    o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(len(v)); return r
res = {w: slopes(c, y) for w, c, y in (('real', cand_r, Y_r), ('twin', cand_t, Y_t))}
log(f'slopes done; mem {mem()}')
rng = np.random.default_rng(0)
for nm in ('ex_cos', 'ex1_17'):
    keep = (res['real'][nm][2] >= MINE).all(1) & (res['twin'][nm][2] >= MINE).all(1); nk = keep.sum()
    stats = {}
    for w in ('real', 'twin'):
        a, th, _ = res[w][nm]; A, B = th[keep, 0], th[keep, 1]
        stats[w] = (A, B)
        print(f'{nm} {w}: global a {a:+.4f}; users {nk:,}; slope sd {np.r_[A, B].std():.4f}; '
              f'split-half pearson {np.corrcoef(A, B)[0, 1]:+.4f} spearman {np.corrcoef(rank(A), rank(B))[0, 1]:+.4f}', flush=True)
    bs = []
    for _ in range(200):
        i = rng.integers(0, nk, nk)
        bs.append(np.corrcoef(stats['real'][0][i], stats['real'][1][i])[0, 1] - np.corrcoef(stats['twin'][0][i], stats['twin'][1][i])[0, 1])
    d = np.corrcoef(*stats['real'])[0, 1] - np.corrcoef(*stats['twin'])[0, 1]
    print(f'{nm}: real - twin split-half corr {d:+.4f} (SE {np.std(bs):.4f}, 95% [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]) '
          f'-> {"PASS" if d >= 0.10 and d - 2 * np.std(bs) > 0 else "FAIL"}', flush=True)
log(f'done; mem {mem()}')
