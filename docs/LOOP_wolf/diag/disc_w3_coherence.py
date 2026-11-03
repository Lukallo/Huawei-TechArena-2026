#!/usr/bin/env python3
"""W3 (wolf discoverer): per-USER taste concentration (history coherence) as a label-free trait.
Trait: c_u = mean pairwise cosine of the user's history-click item vectors (own val history, h_ts < e_ts), shrunk to the
population mean with M pseudo-pairs. Item vectors: 8-d spectral embedding (SVD of the sqrt-normalised user x item click matrix
from history clicks < C4 + train clicks < C4, popularity factor dropped), unit-normalised. Label-free wrt the val event.
Columns (pool va order): w3_coh_va (event level), w3_cohx_va = (c~_u - mean) * (base - event mean base) (within-slate sharpening
for coherent users; base = shipped P2 val side), w3_cohxt_va = same gate on a Rocchio taste score u_hist . v_item.
"""
import numpy as np, time, scipy.sparse as sp
from scipy.sparse.linalg import svds
t0 = time.time(); say = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; C4 = T0 + 4 * DAY; OUT = '/home/user/work/disc'
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}
rev = T['r_ev'].astype(np.int64); ets = T['e_ts']; eu = T['e_user'].astype(np.int64); hl = np.diff(T['h_off'])
hu = np.repeat(eu, hl); hi = T['h_item'].astype(np.int64); hts = T['h_ts']
m = hts < C4; key = np.unique((hu[m] * NI + hi[m]) * (1 << 22) + (hts[m] - T0 + 30 * DAY) // 60)
cu, ci = key // (NI * (1 << 22)), (key // (1 << 22)) % NI
ck = (T['r_click'] == 1) & (ets[rev] < C4); cu = np.concatenate([cu, T['r_user'][ck]]); ci = np.concatenate([ci, T['r_item'][ck].astype(np.int64)])
M = sp.csr_matrix((np.ones(len(cu), np.float32), (cu, ci)), shape=(NU, NI)); M.sum_duplicates()
du = np.asarray(M.sum(1)).ravel(); di = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ M @ sp.diags(1 / np.sqrt(np.maximum(di, 1)))
say(f'click matrix nnz {M.nnz:,}; svd')
U_, s, Vt = svds(Mn.astype(np.float64), k=9); o = np.argsort(-s); s, Vt = s[o], Vt[o]
V = (Vt[1:] * np.sqrt(s[1:])[:, None]).T; V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
say(f'singular values {np.round(s, 3)}; items with clicks {(di > 0).sum()}')
# val events
P = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = P['va_rowidx']; sev = rev[ri][::10]; E = len(sev)
hs, he = T['h_off'][sev], T['h_off'][sev + 1]; n = he - hs
S = np.zeros((E, 8)); q = np.zeros(E)
for j in range(E):
    if n[j]:
        hv = V[hi[hs[j]:he[j]]]; S[j] = hv.sum(0); q[j] = (hv ** 2).sum()
npair = n * (n - 1) / 2.0
c_raw = np.where(npair > 0, ((S ** 2).sum(1) - q) / np.maximum(2 * npair, 1), np.nan)
cbar = np.nanmean(c_raw); say(f'history coherence: mean {cbar:.4f}, sd {np.nanstd(c_raw):.4f}, events with >=2 history {np.sum(npair>0)}')
# random-pair baseline for scale
rng = np.random.default_rng(0); a, b = rng.integers(0, NI, 200000), rng.integers(0, NI, 200000); say(f'random item pair cos {np.mean((V[a]*V[b]).sum(1)):+.4f}')
for Mp in (10.0,):
    ct = (np.nan_to_num(c_raw) * npair + Mp * cbar) / (npair + Mp)
    np.save(f'{OUT}/w3_coh_va.npy', np.repeat(ct, 10).astype(np.float32))
    base = np.load('/home/user/br/box2_PROBE_P2_va.npy').astype(np.float64); bd = base - np.repeat(base.reshape(E, 10).mean(1), 10)
    g = np.repeat(ct - ct.mean(), 10)
    np.save(f'{OUT}/w3_cohx_va.npy', (g * bd).astype(np.float32))
    uh = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9); iv = T['r_item'][ri].astype(np.int64)
    ts = (np.repeat(uh, 10, 0) * V[iv]).sum(1); td = ts - np.repeat(ts.reshape(E, 10).mean(1), 10)
    np.save(f'{OUT}/w3_cohxt_va.npy', (g * td).astype(np.float32))
    np.save(f'{OUT}/w3_taste_va.npy', td.astype(np.float32))
# diagnostics: split-half reliability of coherence across users (two halves of the same history), and corr with h_len
h1 = np.zeros(E); h2 = np.zeros(E); ok = n >= 6
for j in np.flatnonzero(ok):
    hv = V[hi[hs[j]:he[j]]]; k = len(hv) // 2; A, B = hv[:k], hv[k:]
    h1[j] = ((A.sum(0) ** 2).sum() - len(A)) / (len(A) * (len(A) - 1)); h2[j] = ((B.sum(0) ** 2).sum() - len(B)) / (len(B) * (len(B) - 1))
print(f'split-history reliability of coherence (h_len >= 6, {ok.sum()} events): corr {np.corrcoef(h1[ok], h2[ok])[0,1]:+.4f}')
yv = P['y_va'].reshape(E, 10).max(1); print(f'corr(coherence, h_len) {np.corrcoef(np.nan_to_num(c_raw)[npair>0], n[npair>0])[0,1]:+.3f}; has-click by coherence tercile:',
      [round(float(yv[(npair > 0)][np.digitize(c_raw[npair > 0], np.nanquantile(c_raw, [1/3, 2/3])) == t].mean()), 4) for t in range(3)])
say('done')
