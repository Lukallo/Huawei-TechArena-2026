# Discoverer round 14, idea B: do the RAW exposure coordinates (user profile e_u, item factor f_i; label-free,
# pre-cutoff impressions + own target slate) carry has-click (c_u) or item-appeal signal that the products in the bag
# cannot express? LightGBM residual over the cross-fitted logistic of probit(rank(r6_kl24)), 4 folds by user. VAL_DAY=4.
import numpy as np, time, lightgbm as lgb, sys
sys.path.insert(0, '.')
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY; D = 'data'
T = dict(np.load(f'{D}/train.npz')); NU, NI = 54456, 50000
mR = np.load(f'{D}/ovn_Rva.npy'); sR = np.load(f'{D}/luka_v94/data/s4_Rva.npy'); keep = np.isin(mR, sR)
R = mR[keep]; y = np.load(f'{D}/ovn_yva.npy')[keep].astype(int); p = np.load(f'{D}/r6_kl24_va.npy')
ev = T['r_ev'][R]; u = T['e_user'][ev].astype(np.int64); it = T['r_item'][R].astype(np.int64)
assert (np.diff(ev.reshape(-1, 10), axis=1) == 0).all()
z0 = norm.ppf(rankdata(p) / (len(p) + 1))
rts = T['e_ts'][T['r_ev']]; mb = rts < C
bu = T['r_user'][mb].astype(np.int64); bi = T['r_item'][mb].astype(np.int64)
su = np.r_[bu, u]; si = np.r_[bi, it]   # val targets are first events: one slate per user
key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)
_, s, Vt = svds(Mn.astype(np.float64), k=24, random_state=0); o = np.argsort(-s)
Fi = Vt[o].T * np.sqrt(s[o]); Fi /= np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9
nb = np.bincount(bu, minlength=NU); Pb = np.zeros((NU, 24)); np.add.at(Pb, bu, Fi[bi])
own = np.zeros((NU, 24)); np.add.at(own, u, Fi[it])
Eu = (Pb + own) / (nb + 10)[:, None]
print(f'svd done [{time.time()-t0:.0f}s]', flush=True)
f = (u * 2654435761 % 1000003) % 4
def fit(Xn, rounds=300):
    out = np.zeros(len(y))
    for k in range(4):
        tr, te = f != k, f == k
        a, b = np.polyfit(z0[tr], np.log(np.clip(y[tr].mean(),1e-3,1)) + 0 * z0[tr], 1) if False else (None, None)
        # offset: logistic of z0 fit on train fold
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=100).fit(z0[tr, None], y[tr]); off = lr.decision_function(z0[:, None])
        if Xn is None:
            out[te] = off[te]; continue
        dtr = lgb.Dataset(Xn[tr], y[tr], init_score=off[tr])
        bst = lgb.train(dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000,
                             feature_fraction=0.8, lambda_l2=10, verbose=-1, num_threads=4), dtr, rounds)
        out[te] = bst.predict(Xn[te], raw_score=True) + off[te]
    return out
b = fit(None); a0 = AUC(y, b); print('base (cross-fit logistic of z0)', a0)
rng = np.random.default_rng(0); evu = np.unique(u)
def rep(name, s):
    bs = []
    for _ in range(40):
        w = np.bincount(rng.choice(evu, len(evu)), minlength=NU)[u]
        bs.append(AUC(y, s, sample_weight=w) - AUC(y, b, sample_weight=w))
    print(f'{name:32s} {AUC(y, s) - a0:+.5f} [{np.percentile(bs,2.5):+.5f}, {np.percentile(bs,97.5):+.5f}] [{time.time()-t0:.0f}s]', flush=True)
eu = Eu[u]; fi = Fi[it]
rep('e_u raw (user, cross-event)', fit(np.c_[eu, np.log1p(nb[u])]))
rep('f_i raw (item appeal)', fit(fi))
rep('e_u + f_i + z0', fit(np.c_[eu, fi, z0]))
# null: users permuted
pu = rng.permutation(NU)
rep('null e_u (users permuted)', fit(np.c_[Eu[pu][u], np.log1p(nb[u])]))
