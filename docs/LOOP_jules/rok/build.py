import sys, time, numpy as np, scipy.sparse as sp
t0 = time.time(); say = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; K = 100
Tz = np.load('/home/user/cdev/data/train.npz'); T = {k: Tz[k] for k in ('r_ev', 'r_user', 'r_item', 'r_click', 'e_ts', 'e_user', 'h_off', 'h_item', 'h_ts')}
dm = lambda v: (v.reshape(-1, 10) - v.reshape(-1, 10).mean(1, keepdims=True)).ravel(); std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
lg = lambda p: np.log(p / (1 - p))
side = sys.argv[1]; cut = T0 + {'va': 4, 'd6': 6, 'ev': 7}[side] * DAY
if side == 'va': R = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; su, si = T['r_user'][R].astype(np.int64), T['r_item'][R].astype(np.int64)
elif side == 'd6': R = np.load('/home/user/work/d6/magpie_d6_rows.npy'); su, si = T['r_user'][R].astype(np.int64), T['r_item'][R].astype(np.int64)
else: Ez = np.load('/home/user/cdev/data/eval.npz'); E = {k: Ez[k] for k in Ez.files}; su, si = E['r_user'].astype(np.int64), E['r_item'].astype(np.int64)
pre = T['e_ts'][T['r_ev']] < cut
cu = [T['r_user'][pre & (T['r_click'] == 1)].astype(np.int64)]; ci = [T['r_item'][pre & (T['r_click'] == 1)].astype(np.int64)]
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); hm = T['h_ts'] < cut; cu.append(hu[hm]); ci.append(T['h_item'][hm].astype(np.int64))
if side == 'ev':
    xu = np.repeat(E['e_user'].astype(np.int64), np.diff(E['h_off'])); xm = E['h_ts'] < cut; cu.append(xu[xm]); ci.append(E['h_item'][xm].astype(np.int64))
key = np.unique(np.concatenate(cu) * NI + np.concatenate(ci)); au, ai = key // NI, key % NI
A = sp.csr_matrix((np.ones(len(au), np.float32), (au, ai)), shape=(NU, NI)); pop = np.asarray(A.sum(0)).ravel()
Aw = A @ sp.diags((1 / np.log(2 + pop)).astype(np.float32)); AwT = Aw.T.tocsr()
Simp = sp.csr_matrix((np.ones(int(pre.sum()), np.float32), (T['r_user'][pre].astype(np.int64), T['r_item'][pre].astype(np.int64))), shape=(NU, NI))
Sclk = sp.csr_matrix((T['r_click'][pre].astype(np.float32), (T['r_user'][pre].astype(np.int64), T['r_item'][pre].astype(np.int64))), shape=(NU, NI))
p_i = (np.asarray(Sclk.sum(0)).ravel() + 1) / (np.asarray(Simp.sum(0)).ravel() + 8)
C = (A.T @ A).tocsr(); C.setdiag(0); C.eliminate_zeros(); dinv = 1 / np.sqrt(np.maximum(pop, 1)); Cn = sp.diags(dinv) @ C @ sp.diags(dinv); Cn = Cn.tocsr()
say(side, 'clicks', len(key), 'co-click nnz', C.nnz)
feat = np.zeros(len(su)); ccmax = np.zeros(len(su)); ccsum = np.zeros(len(su)); nnb = np.zeros(len(su))
users = np.unique(su); order = np.argsort(su, kind='stable'); ss = su[order]; off = np.searchsorted(ss, users); off = np.append(off, len(ss))
uloc = {u: k for k, u in enumerate(users)}
for b0 in range(0, len(users), 1000):
    ub = users[b0:b0 + 1000]; W = (A[ub] @ AwT).toarray(); W[np.arange(len(ub)), ub] = 0
    idx = np.argpartition(-W, K, axis=1)[:, :K]; wv = np.take_along_axis(W, idx, 1)
    Wt = sp.csr_matrix((wv.ravel(), (np.repeat(np.arange(len(ub)), K), idx.ravel())), shape=(len(ub), NU))
    Mi = (Wt @ Simp).tocsr(); Mc = (Wt @ Sclk).tocsr()
    for k, u in enumerate(ub):
        rows = order[off[b0 + k]:off[b0 + k + 1]]; it = si[rows]
        n = np.asarray(Mi[k, it].todense()).ravel(); c = np.asarray(Mc[k, it].todense()).ravel()
        r = (c + 5 * p_i[it]) / (n + 5); feat[rows] = (lg(r) - lg(p_i[it])) if A.indptr[u + 1] > A.indptr[u] else 0
        nnb[rows] = (wv[k] > 0).sum()
        js = A.indices[A.indptr[u]:A.indptr[u + 1]]
        if len(js):
            sub = Cn[js][:, it]; ccmax[rows] = np.asarray(sub.max(0).todense()).ravel(); ccsum[rows] = np.log1p(np.asarray((C[js][:, it]).sum(0)).ravel())
    if b0 % 10000 == 0: say('users', b0 + len(ub), '/', len(users))
f, x1, x2 = dm(feat), dm(ccmax), dm(ccsum); X = np.column_stack([x1, x2]); beta, *_ = np.linalg.lstsq(X, f, rcond=None); fr = f - X @ beta
np.save(f'/home/user/work/rok/rok_{side}.npy', std(fr)); np.save(f'/home/user/work/rok/rokraw_{side}.npy', std(f))
say(side, 'saved; beta on CC proxies', np.round(beta, 3), '| corr(raw, ccmax)', np.corrcoef(f, x1)[0, 1].round(3), 'corr(raw, ccsum)', np.corrcoef(f, x2)[0, 1].round(3), '| corr(resid, raw)', np.corrcoef(fr, f)[0, 1].round(3), '| users w/ clicks share', round(float((np.diff(A.indptr)[users] > 0).mean()), 3))
