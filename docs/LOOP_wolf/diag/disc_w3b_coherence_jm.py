#!/usr/bin/env python3
"""W3b / W4 (wolf discoverer), with the joint-MAP b14 vectors (events < C4 + warm-up; /home/user/work/r10/joint_b14.npz, read-only).
W3b per-USER taste concentration: c_u = mean pairwise cos of the val event's own history item vectors (label-free), shrunk
     (M=10 pseudo-pairs) -> event column; and as a gate on the within-slate spread of the base / of the joint-MAP taste score.
W4  per-ITEM exposure targeting: e_i = mean over the item's pre-C4 impressions of u.v_i (how taste-targeted its exposures are;
     a sampler-side item trait), shrunk n/(n+20) -> row column; plus the val slate's own targeting as an event column.
"""
import numpy as np, time
t0 = time.time(); say = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; C4 = T0 + 4 * DAY; OUT = '/home/user/work/disc'
Z = np.load('/home/user/work/r10/joint_b14.npz'); U = Z['U'].astype(np.float64); V = Z['V'].astype(np.float64)
V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9; un = np.linalg.norm(U, axis=1); Un = U / (un[:, None] + 1e-9)
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}
rev = T['r_ev'].astype(np.int64); ets = T['e_ts']; eu = T['e_user'].astype(np.int64); hi = T['h_item'].astype(np.int64)
P = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = P['va_rowidx']; yv = P['y_va']; sev = rev[ri][::10]; E = len(sev)
hs, he = T['h_off'][sev], T['h_off'][sev + 1]; n = he - hs
S = np.zeros((E, 8))
for j in range(E):
    if n[j]: S[j] = V[hi[hs[j]:he[j]]].sum(0)
npair = n * (n - 1) / 2.0; c_raw = np.where(npair > 0, ((S ** 2).sum(1) - n) / np.maximum(2 * npair, 1), np.nan); cbar = np.nanmean(c_raw)
rng = np.random.default_rng(0); a, b = rng.integers(0, NI, 200000), rng.integers(0, NI, 200000)
say(f'coherence mean {cbar:.4f} sd {np.nanstd(c_raw):.4f}; random pair cos {np.mean((V[a]*V[b]).sum(1)):+.4f}')
h1 = np.zeros(E); h2 = np.zeros(E); ok = n >= 6
for j in np.flatnonzero(ok):
    hv = V[hi[hs[j]:he[j]]]; k = len(hv) // 2; A, B = hv[:k], hv[k:]
    h1[j] = ((A.sum(0) ** 2).sum() - len(A)) / (len(A) * (len(A) - 1)); h2[j] = ((B.sum(0) ** 2).sum() - len(B)) / (len(B) * (len(B) - 1))
print(f'W3b split-history reliability of coherence (h_len >= 6, {ok.sum()} events): corr {np.corrcoef(h1[ok], h2[ok])[0,1]:+.4f}')
Y = yv.reshape(E, 10); hc = Y.max(1); m = npair > 0; terc = np.digitize(c_raw[m], np.nanquantile(c_raw, [1/3, 2/3]))
print('has-click by coherence tercile:', [round(float(hc[m][terc == t].mean()), 4) for t in range(3)], 'corr(coh, h_len)', round(np.corrcoef(c_raw[m], n[m])[0, 1], 3))
ct = (np.nan_to_num(c_raw) * npair + 10 * cbar) / (npair + 10); g = np.repeat(ct - ct.mean(), 10)
np.save(f'{OUT}/w3b_coh_va.npy', np.repeat(ct, 10).astype(np.float32))
base = np.load('/home/user/br/box2_PROBE_P2_va.npy').astype(np.float64); bd = base - np.repeat(base.reshape(E, 10).mean(1), 10)
np.save(f'{OUT}/w3b_cohx_va.npy', (g * bd).astype(np.float32))
iv = T['r_item'][ri].astype(np.int64); uv = T['r_user'][ri].astype(np.int64)
ts = 14 * (Un[uv] * V[iv]).sum(1); td = ts - np.repeat(ts.reshape(E, 10).mean(1), 10)
np.save(f'{OUT}/w3b_cohxt_va.npy', (g * td).astype(np.float32))
# within-slate check of the taste score itself (sanity of the vectors)
from sklearn.metrics import roc_auc_score
idx = np.flatnonzero(hc == 1)[:15000]; tsr = ts.reshape(E, 10); print('within-slate AUC joint-MAP taste (sample):', round(float(np.mean([roc_auc_score(Y[j], tsr[j]) for j in idx])), 4))
# per-tercile within-slate AUC of the base: does coherence predict the base's within-slate sharpness?
bb = base.reshape(E, 10)
for t in range(3):
    jj = np.flatnonzero(m)[terc == t]; jj = jj[hc[jj] == 1][:8000]
    print(f'  coherence tercile {t}: base within-slate AUC {np.mean([roc_auc_score(Y[j], bb[j]) for j in jj]):.4f}, taste within {np.mean([roc_auc_score(Y[j], tsr[j]) for j in jj]):.4f}')

# ---- W4 item exposure targeting
pre = ets[rev] < C4; ru = T['r_user'][pre].astype(np.int64); rit = T['r_item'][pre].astype(np.int64)
dot = (Un[ru] * V[rit]).sum(1) * (un[ru] > 1e-6)
ni = np.bincount(rit, minlength=NI); si = np.bincount(rit, weights=dot, minlength=NI); e_i = si / np.maximum(ni, 1)
print(f'W4 item targeting: mean u.v over impressions {dot.mean():+.4f} (random pair {np.mean((Un[rng.integers(0,NU,200000)]*V[b]).sum(1)):+.4f}); sd over items (n>=50) {e_i[ni>=50].std():.4f}')
half = np.repeat(rng.random(len(ets)) < 0.5, 10)[pre]
ea = np.bincount(rit[half], weights=dot[half], minlength=NI) / np.maximum(np.bincount(rit[half], minlength=NI), 1)
eb = np.bincount(rit[~half], weights=dot[~half], minlength=NI) / np.maximum(np.bincount(rit[~half], minlength=NI), 1)
okk = (np.bincount(rit[half], minlength=NI) >= 30) & (np.bincount(rit[~half], minlength=NI) >= 30)
print(f'W4 split-half reliability of item targeting ({okk.sum()} items): {np.corrcoef(ea[okk], eb[okk])[0,1]:+.4f}; corr(targeting, log n) {np.corrcoef(e_i[ni>=50], np.log(ni[ni>=50]))[0,1]:+.3f}')
esh = (e_i - dot.mean()) * ni / (ni + 20.0)
np.save(f'{OUT}/w4_itemtarget_va.npy', esh[iv].astype(np.float32))
# event-level: the val slate's own targeting (label-free, own slate allowed): mean u.v over its 10 rows minus the user's pre-C4 mean
nu_ = np.bincount(ru, minlength=NU); su_ = np.bincount(ru, weights=dot, minlength=NU); e_u = su_ / np.maximum(nu_, 1)
own = (Un[uv] * V[iv]).sum(1).reshape(E, 10).mean(1)
np.save(f'{OUT}/w4_slatetarget_va.npy', np.repeat(own - e_u[uv[::10]] * (nu_[uv[::10]] / (nu_[uv[::10]] + 5.0)), 10).astype(np.float32))
say('done')
