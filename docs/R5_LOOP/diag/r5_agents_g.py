# Discoverer round 5, part G: post-hoc share-only group terms on the Q11 bag (global AUC, cross-fitted)
# Discoverer round 5: the ~20 exposure groups as "agents competing for attention". How does the sampler build a
# slate from the agents, and does the choice rule treat agents as nests?
#  A slot allocation: do several fresh slots of one slate come from the same group more (bundles) or less (one slot
#    per agent, auction) than a within-user-day permutation null that keeps the user's group mix exactly?
#    Adjacent slot positions vs distant ones.
#  B agent selection rule: given the group, is the shown item picked by the user's taste or by the user's
#    continuous exposure position, or at the group's impression rate? (shown item minus the group's w-weighted mean)
#  C nested logit by group in choice (VAL_DAY=4 clicked events): fit lambda on top of the production score, plus
#    same-group vs other-group competitor terms; null = one multinomial draw per slate from the fitted base MNL
#  D user x group affinity in choice beyond exposure (click share over impression share), same frame and null
#  E has-click vs the slate's group composition (20 group counts, pi match, distinct groups), multinomial null
#  F val vs eval slates: group structure, re-show rate, pi match by delay
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import Ridge, LogisticRegression
t0 = time.time(); T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32; K = 20
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
T = np.load('data/train.npz')
r_item = T['r_item'].astype(np.int64); r_ev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64); nE = len(ets)
o2 = np.argsort(r_ev, kind='stable'); cand = r_item[o2].reshape(-1, 10); ycl = T['r_click'][o2].reshape(-1, 10).astype(bool)
assert (r_ev[o2].reshape(-1, 10) == np.arange(nE)[:, None]).all(); del o2
hev = np.repeat(np.arange(nE), np.diff(T['h_off'])); hi_ = T['h_item'].astype(np.int64); hts = T['h_ts']
HKE = np.unique(hev * NI + hi_)                                   # (event, history item)
FR = ~np.isin(np.arange(nE)[:, None] * NI + cand, HKE)              # fresh slot = not in the event's visible history
del HKE
hk_u = eu[hev] * NI + hi_; del hev, hi_
print(f'train events {nE:,}; fresh slot share {FR.mean():.4f}  [{time.time()-t0:.0f}s]', flush=True)

def basis(evsel, extra=None):
    Iu = np.repeat(eu[evsel], 10); Ii = cand[evsel].ravel()
    if extra is not None: Iu = np.r_[Iu, extra[0]]; Ii = np.r_[Ii, extra[1]]
    key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
    rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    _, s, Vt = svds((sp.diags(1 / np.maximum(rr, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64), k=24, random_state=0)
    o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32)
    ni = np.bincount(Ii, minlength=NI)
    km = KMeans(K, n_init=3, random_state=0).fit(G[np.argsort(-ni)[:8000], :19]); Cn = unit(km.cluster_centers_)
    lab = (G[:, :19] @ Cn.T).argmax(1); lab[ni == 0] = -1
    return G, lab, ni, Iu, Ii



pe4 = np.flatnonzero(ets < C4); hk_c = np.unique(hk_u[hts < C4]); cu, ci = hk_c // NI, hk_c % NI; rng = np.random.default_rng(0)
R = np.load('data/pt2tsf20_Rva.npy'); y = np.load('data/pt2tsf20_yva.npy').astype(bool)
p = np.load('data/pt2tsf20_pva_lgb.npy').astype(np.float64); bag = np.load('data/pt2tsx24e_pva_bag.npy').astype(np.float64)
assert (np.load('data/pt2tsx24e_Rva.npy') == R).all()
rv_ev = r_ev[R].reshape(-1, 10)[:, 0]; it = r_item[R].reshape(-1, 10); U = eu[rv_ev]; Y = y.reshape(-1, 10); P = p.reshape(-1, 10)
assert (cand[rv_ev] == it).all()
G4, lab4, ni4, Iu4b, Ii4b = basis(pe4, (np.repeat(U, 10), it.ravel()))
print(f'\nday-4 basis (pre-cutoff + val slates) done; val events {len(U):,}  AUC tsf20 {AUC(y, p):.5f} bag {AUC(y, bag):.5f}  [{time.time()-t0:.0f}s]', flush=True)
Lc = lab4[it]; Lc0 = np.maximum(Lc, 0)
gi = np.bincount(Iu4b * K + np.maximum(lab4[Ii4b], 0), minlength=NU * K).reshape(NU, K).astype(float)
pg = gi.sum(0) / gi.sum(); pi_imp = (gi + 5 * pg) / (gi.sum(1, keepdims=True) + 5)
gc = np.bincount(cu * K + np.maximum(lab4[ci], 0), minlength=NU * K).reshape(NU, K).astype(float)
pi_clk = (gc + 3 * pi_imp) / (gc.sum(1, keepdims=True) + 3)
q = (U[:, None], Lc0)
l_imp = np.log(pi_imp[q] / pg[Lc0]); l_clk = np.log(pi_clk[q] / pg[Lc0]); l_rel = np.log(pi_clk[q] / pi_imp[q])
same = (Lc[:, :, None] == Lc[:, None, :]); same[:, np.arange(10), np.arange(10)] = False
n_same = same.sum(2).astype(float)
probit = lambda r: lg(np.clip(r, 1e-6, 1 - 1e-6))
base = {'tsf20 logit p': lg(P), 'Q11 bag (logit rank)': probit(bag).reshape(-1, 10)}
clk = Y.sum(1) == 1; half = (U * 2654435761 % 1000003) % 2 == 0
win = Y.argmax(1)


print('[G] share-only post-hoc terms on the Q11 bag: z = logit(rank) + sum lam_k (x_k - event mean x_k); lam fit on one user half, global AUC on the other')
Z0 = probit(bag).reshape(-1, 10)
def cen(x): return x - x.mean(1, keepdims=True)
feats = {'l_imp': l_imp, 'l_clk': l_clk, 'n_same': n_same, 'l_imp+n_same': None}
def gl(z, h): return AUC(Y[h].ravel(), z[h].ravel())
for fn in feats:
    X = [cen(l_imp), cen(n_same)] if feats[fn] is None else [cen(feats[fn])]
    X = [x / x.std() for x in X]; g = []; lams = []
    for hA, hB in ((half, ~half), (~half, half)):
        best = (gl(Z0, hA), np.zeros(len(X)))
        for _ in range(2):
            for j in range(len(X)):
                for v in np.linspace(-0.1, 0.4, 26):
                    lam = best[1].copy(); lam[j] = v; a = gl(Z0 + sum(l * x for l, x in zip(lam, X)), hA)
                    if a > best[0]: best = (a, lam)
        lams.append(best[1]); g.append(gl(Z0 + sum(l * x for l, x in zip(best[1], X)), hB) - gl(Z0, hB))
    print(f'  {fn:14s} lam {np.round(lams, 3).tolist()}  held-out global dAUC {np.mean(g):+.5f} ({g[0]:+.5f}/{g[1]:+.5f})', flush=True)
print('done')
