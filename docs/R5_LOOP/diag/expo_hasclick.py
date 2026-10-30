# Discoverer round 2: does slate-level exposure match predict has-click beyond tsf20's implied P(any)?
# Per VAL_DAY=4 event: S = sum of tsf20 p over the 10 rows; exposure stats of the slate (mean / max / top-3 mean of
# cos(e_u, f_i), non-repeat rows). Cross-fitted logistic regression of has-click on [logit S] vs [logit S, expo stats].
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC
T0 = 1737331200; C = T0 + 4 * 86400; NU, NI = 54456, 50000
T = np.load('data/train.npz'); rev = T['r_ev']; y = T['r_click'].astype(bool); ets = T['e_ts']
eu = T['e_user'].astype(np.int64); ri = T['r_item'].astype(np.int64); pre = ets[rev] < C
key = np.unique(eu[rev[pre]] * NI + ri[pre]); iu = key // NI; ii = key % NI
X = sp.csr_matrix((np.ones(len(iu)), (iu, ii)), shape=(NU, NI))
rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.maximum(rn, 1) ** 0.4) @ X
cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.maximum(cn, 1) ** 0.35)
_, s, Gt = svds(X, k=24, random_state=0); G = Gt[np.argsort(-s)].T[:, 1:]
G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
m = pre & ~y; n = np.bincount(eu[rev[m]], minlength=NU)
Eu = np.stack([np.bincount(eu[rev[m]], weights=G[ri[m], k], minlength=NU) for k in range(G.shape[1])], 1) / np.maximum(n, 1)[:, None]
Eu /= np.maximum(np.linalg.norm(Eu, axis=1, keepdims=True), 1e-9)
R = np.load('data/pt2tsf20_Rva.npy'); p = np.load('data/pt2tsf20_pva_lgb.npy'); yv = np.load('data/pt2tsf20_yva.npy')
assert (y[R] == (yv > 0)).all()
o = np.argsort(rev[R], kind='stable'); R, p, yv = R[o], p[o], yv[o]
assert (np.diff(rev[R]).reshape(-1)[9::10] != 0).all() if len(R) > 10 else True
R10 = R.reshape(-1, 10); P10 = p.reshape(-1, 10); Y = yv.reshape(-1, 10).max(1)
assert (rev[R10] == rev[R10][:, :1]).all()
ex = (Eu[eu[rev[R10]]] * G[ri[R10]]).sum(2)
S = P10.sum(1); lS = np.log(S / np.maximum(1 - S, 1e-3))
st = np.c_[ex.mean(1), ex.max(1), np.sort(ex, 1)[:, -3:].mean(1), np.log(np.exp(4 * ex).sum(1))]
okn = n[eu[rev[R10[:, 0]]]] >= 20
fold = (eu[rev[R10[:, 0]]] * 2654435761 % 1000003) % 2
print(f'events {len(Y)}, has-click {Y.mean():.3f}; users with >=20 skipped imps {okn.mean():.3f}')
print(f'event AUC of S (tsf20 implied P(any)) {AUC(Y, S):.4f}; of exposure lse alone {AUC(Y, st[:, 3]):.4f}')
for nm, Z in [('logit S', lS[:, None]), ('logit S + expo stats', np.c_[lS, st])]:
    pr = np.zeros(len(Y))
    for f in (0, 1):
        lr = LogisticRegression(C=1.0, max_iter=500).fit(Z[fold != f], Y[fold != f]); pr[fold == f] = lr.decision_function(Z[fold == f])
    print(f'  {nm:22s} event AUC {AUC(Y, pr):.4f}  (users >=20 skips: {AUC(Y[okn], pr[okn]):.4f})')
