# Does SVD taste add over the counts model (past-click flag, shown-not-clicked flag, item CTR)?  Split S1/S2 as r3_prior.py.
# SVD of the binary user x item click matrix of the fit days; score = sum_k U_uk s_k V_ik, comp 0 dropped or kept.
import sys, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from scipy.optimize import minimize
SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'S1'; T0 = 1736121600; DAY = 86400
Z = np.load('ev_r3.npz', allow_pickle=True); it, y, ue, et, users = Z['it'], Z['y'], Z['ue'], Z['et'], Z['users']
nu, ni = len(users), len(Z['items']); mask = it >= 0; itc = np.where(mask, it, 0)
CUT = T0 + (2 if SPLIT == 'S1' else 1) * DAY; tr = et < CUT; te = (et >= CUT) & (et < CUT + DAY) & (y >= 0)
cy = np.flatnonzero(tr & (y >= 0)); cu, ci = ue[cy], it[cy, y[cy]]
M = csr_matrix((np.ones(len(cy)), (cu, ci)), shape=(nu, ni)); M.data[:] = 1.0
clk = set(cu * 100000 + ci); shw = set()
ti = np.flatnonzero(tr)
for s in range(3):
    m = mask[ti, s] & (y[ti] != s); shw.update((ue[ti][m] * 100000 + it[ti, s][m]).tolist())
keys = ue[te][:, None] * 100000 + itc[te]
fc = np.isin(keys, np.fromiter(clk, np.int64)).astype(float); fs = np.isin(keys, np.fromiter(shw, np.int64)).astype(float) * (1 - fc)
sh = np.bincount(itc[tr][mask[tr]], minlength=ni).astype(float); cl = np.bincount(ci, minlength=ni).astype(float); g = cl.sum() / sh.sum()
ctr = np.log((cl + 20 * g) / (sh + 20))
ute, ite, yte, mte = ue[te], itc[te], y[te], mask[te]
half = (np.frombuffer(b''.join(bytes.fromhex(s[4:12]) for s in users[ute]), dtype='>u4') % 2).astype(int)
from scipy.sparse import diags
ru = np.asarray(M.sum(1)).ravel(); ri = np.asarray(M.sum(0)).ravel(); M = diags(1 / np.sqrt(ru + 1)) @ M @ diags(1 / np.sqrt(ri + 1))
Uk, S, Vt = svds(M, k=25); o = np.argsort(-S); Uk, S, Vt = Uk[:, o], S[o], Vt[o]
def svd_score(k, drop0):
    a = 1 if drop0 else 0; return np.einsum('ek,esk->es', Uk[ute, a:k + a] * S[a:k + a], Vt[a:k + a].T[ite])
B = np.random.default_rng(0)
def combo(cols):
    X = np.stack(cols, -1); out = np.zeros(len(yte)); ws = []
    for h in (0, 1):
        a, b_ = half != h, half == h
        def f(w):
            s = np.where(mte[a], X[a] @ w, -1e9); mm = s.max(1, keepdims=True); P = np.exp(s - mm); Zs = P.sum(1); P /= Zs[:, None]
            ll = (mm[:, 0] + np.log(Zs) - s[np.arange(a.sum()), yte[a]]).mean(); P[np.arange(a.sum()), yte[a]] -= 1
            return ll, np.einsum('es,esk->k', P * mte[a], X[a]) / a.sum()
        w = minimize(f, np.zeros(X.shape[-1]), jac=True, method='L-BFGS-B').x; ws.append(w)
        s = np.where(mte[b_], X[b_] @ w, -1e9); mm = s.max(1, keepdims=True)
        out[b_] = mm[:, 0] + np.log(np.exp(s - mm).sum(1)) - s[np.arange(b_.sum()), yte[b_]]
    return out, ws
def se(d):
    gg = np.bincount(ute, d, nu); return np.std([gg[B.integers(0, nu, nu)].sum() / len(d) for _ in range(300)])
C = ctr[ite]
ll_ctr, _ = combo([C]); ll_cnt, _ = combo([fc, fs, C])
print(f'{SPLIT}: test clicked slates {len(yte)}; share of test slates with a past-clicked item on them {fc.any(1).mean():.3f}')
print(f'CTR only ll {ll_ctr.mean():.4f} | counts ll {ll_cnt.mean():.4f} (counts vs CTR {np.mean(ll_ctr - ll_cnt):+.4f}, SE {se(ll_ctr - ll_cnt):.4f})')
for k, d0 in [(8, True), (12, True), (24, True), (12, False)]:
    sv = svd_score(k, d0); sv = (sv - sv.mean()) / sv.std(); tag = f'SVD{k}{" drop0" if d0 else " keep0"}'
    l1, w1 = combo([C, sv]); l2, w2 = combo([fc, fs, C, sv]); d1 = ll_ctr - l1; d2 = ll_cnt - l2
    print(f'{tag:14s} over CTR {d1.mean():+.4f} (SE {se(d1):.4f}) halves {d1[half == 0].mean():+.4f}/{d1[half == 1].mean():+.4f} | '
          f'over COUNTS {d2.mean():+.4f} (SE {se(d2):.4f}) halves {d2[half == 0].mean():+.4f}/{d2[half == 1].mean():+.4f} | w_svd {w2[0][-1]:.2f}/{w2[1][-1]:.2f}', flush=True)
    # where does the gain sit: slates with vs without a past-clicked item
    pc = fc.any(1); print(f'    over counts on slates WITH a past click {d2[pc].mean():+.4f} (n {pc.sum()}), WITHOUT {d2[~pc].mean():+.4f} (n {(~pc).sum()})')
