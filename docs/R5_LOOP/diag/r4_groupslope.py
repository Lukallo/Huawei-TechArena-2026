# Discoverer round 4, part e: per-group choice parameters. Items fall in ~20 discrete exposure groups. Does the choice
# rule differ by the CANDIDATE's group (intercept, taste slope, exposure slope)? That would re-rank items within a slate,
# which per-user slopes cannot. Conditional logit on VAL_DAY=4 clicked events (fresh candidates), fit on one user half,
# within-event AUC on the other; also split-half reliability of the per-group parameters.
import time, numpy as np, scipy.sparse as sp, torch
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32; K = 20
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz')
r_item = T['r_item'].astype(np.int64); r_ev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64)
R = np.load('data/pt2tsf20_Rva.npy'); y = np.load('data/pt2tsf20_yva.npy').astype(bool); p = np.load('data/pt2tsf20_pva_lgb.npy').astype(float)
it = r_item[R].reshape(-1, 10); ev = r_ev[R].reshape(-1, 10)[:, 0]; U = eu[ev]; Y = y.reshape(-1, 10)
cols = open('data/pt2tsf20_cols.txt').read().split(); X = np.load('data/pt2tsf20_Xva.npy', mmap_mode='r')
col = lambda nm: np.asarray(X[:, cols.index(nm)], np.float64).reshape(-1, 10)
taste = col('sph_roc'); rep = col('in_hist_cnt') > 0
o2 = np.argsort(r_ev, kind='stable'); cand = r_item[o2].reshape(-1, 10); ycl = T['r_click'][o2].reshape(-1, 10).astype(bool); del o2
pe = np.flatnonzero(ets < C); Iu = np.repeat(eu[pe], 10); Ii = cand[pe].ravel()
key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
_, s, Vt = svds((sp.diags(1 / np.maximum(rr, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64), k=24, random_state=0)
o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32); del M, key
ni = np.bincount(Ii, minlength=NI)
lab = (G[:, :19] @ unit(KMeans(K, n_init=3, random_state=0).fit(G[np.argsort(-ni)[:8000], :19]).cluster_centers_).T).argmax(1)
E = np.zeros((NU, 23)); np.add.at(E, Iu, G[Ii]); np.add.at(E, U, G[it].sum(1)); Eu = unit(E).astype(F32)
xc = np.einsum('bd,bkd->bk', Eu[U], G[it])
lp = np.log(p.reshape(-1, 10) / (1 - p.reshape(-1, 10)))
ok = (Y & ~rep).sum(1) == 1
z = lambda a: (a - a[~rep].mean()) / a[~rep].std()
tz, xz, lz = z(taste), z(xc), z(lp)
g = lab[it]; half = (U * 2654435761 % 1000003) % 2 == 0
def fit(m, mode, base):
    tt = torch.tensor; Tz, Xz, Lz, Gg = tt(tz[m]), tt(xz[m]), tt(lz[m]), tt(g[m]); Yy = tt(Y[m]); mask = tt(~rep[m])
    th = torch.zeros(4, K, dtype=torch.float64, requires_grad=True)       # intercept, taste slope, expo slope, base slope (per group)
    glob = torch.tensor([1.0, 0.25, 1.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([th, glob], max_iter=200, line_search_fn='strong_wolfe')
    def util():
        if base: u = (glob[2] + th[3][Gg]) * Lz + th[0][Gg]
        else: u = (glob[0] + th[1][Gg]) * Tz + (glob[1] + th[2][Gg]) * Xz + th[0][Gg]
        return u.masked_fill(~mask, -1e9)
    def clo():
        opt.zero_grad()
        u = util(); keep = {'none': 0, 'int': 1, 'full': 1}[mode]
        if mode == 'none': th.data.zero_()
        if mode == 'int': th.data[1:] = 0
        l = -(torch.log_softmax(u, 1)[Yy & mask]).sum() + 50.0 * (th ** 2).sum(); l.backward()
        if mode == 'none': th.grad.zero_()
        if mode == 'int': th.grad[1:] = 0
        return l
    opt.step(clo); return th.detach().numpy(), glob.detach().numpy()
def within(th, gl, m, base):
    u = ((gl[2] + th[3][g]) * lz + th[0][g]) if base else ((gl[0] + th[1][g]) * tz + (gl[1] + th[2][g]) * xz + th[0][g])
    s_, yy, mm = u[m], Y[m], ~rep[m]; sc = s_[yy & mm][:, None]; neg = mm & ~yy
    return ((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean()
print(f'clicked fresh events {ok.sum():,}  [{time.time()-t0:.0f}s]', flush=True)
for base in (False, True):
    print(f'\nutility = {"per-group a*logit(p_tsf20)" if base else "taste + expo cos"} (+ per-group terms)')
    res = {}
    for mode in ('none', 'int', 'full'):
        w = []
        for hA in (half, ~half):
            th, gl = fit(ok & hA, mode, base); w.append(within(th, gl, ok & ~hA, base)); res[(mode, hA is half)] = th
        print(f'  {mode:5s}: held-out within {np.mean(w):.4f} ({w[0]:.4f}/{w[1]:.4f})', flush=True)
    a, b = res[('full', True)], res[('full', False)]
    for j, nm in enumerate(('intercept', 'taste slope', 'expo slope', 'base slope')):
        if a[j].std() > 0: print(f'    split-half corr of per-group {nm}: {np.corrcoef(a[j], b[j])[0,1]:+.3f}  (sd {a[j].std():.3f})')
print(f'done [{time.time()-t0:.0f}s]')
