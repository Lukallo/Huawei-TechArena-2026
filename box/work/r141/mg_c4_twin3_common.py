# Shared helpers for discoverer round 6 (twin v3). Memory guard, data loading, the impression basis.
import ctypes, time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans

T0, DAY = 1737331200, 86400
C4 = T0 + 4 * DAY
NU, NI, K = 54456, 50000, 20
F32 = np.float32
t_start = time.time()


class _MS(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong), ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


class _PMC(ctypes.Structure):
    _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong), ('PeakWorkingSetSize', ctypes.c_size_t),
                ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                ('PeakPagefileUsage', ctypes.c_size_t)]


def mem():
    m = _MS(); m.dwLength = ctypes.sizeof(_MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    p = _PMC(); p.cb = ctypes.sizeof(_PMC)
    k32 = ctypes.windll.kernel32; k32.GetCurrentProcess.restype = ctypes.c_void_p
    gpmi = ctypes.windll.psapi.GetProcessMemoryInfo; gpmi.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
    gpmi(k32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return m.ullAvailPhys / 2**30, p.WorkingSetSize / 2**30, p.PeakWorkingSetSize / 2**30


def guard(tag):
    """Print RAM; wait while free RAM < 3 GB (the Q11 executor owns the machine)."""
    while True:
        free, rss, peak = mem()
        log(f'[mem {tag}] free {free:.2f} GB, rss {rss:.2f} GB, peak {peak:.2f} GB')
        if free >= 3.0:
            return
        time.sleep(30)


def log(*a):
    print(f'[{time.time() - t_start:6.0f}s]', *a, flush=True)


unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


def load_real():
    T = np.load('data/train.npz')
    r_ev = T['r_ev']; o = np.argsort(r_ev, kind='stable')
    cand = T['r_item'][o].reshape(-1, 10).astype(np.int32); Y = T['r_click'][o].reshape(-1, 10).astype(np.int8)
    del o, r_ev
    eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64)
    hoff = T['h_off'].astype(np.int64); hitem = T['h_item'].astype(np.int32); hts = T['h_ts'].astype(np.int64)
    return dict(cand=cand, Y=Y, eu=eu, ets=ets, hoff=hoff, hitem=hitem, hts=hts)


def rep_flags(cand, hoff, hitem):
    """(nE,10) bool: candidate is in the event's visible history; also the recency rank (1 = most recent) or 0."""
    nE = len(cand); hev = np.repeat(np.arange(nE, dtype=np.int64), np.diff(hoff))
    hk = hev * NI + hitem; pos = np.arange(len(hitem)) - hoff[hev]; L = np.diff(hoff)[hev]
    o = np.lexsort((-pos, hk)); hk_s = hk[o]; first = np.r_[True, hk_s[1:] != hk_s[:-1]]
    keys = hk_s[first]; rnk = (L - pos)[o][first]                      # most recent occurrence -> smallest rank
    del hev, hk, pos, L, o, hk_s, first
    ck = np.arange(nE, dtype=np.int64)[:, None] * NI + cand
    j = np.searchsorted(keys, ck); j = np.minimum(j, len(keys) - 1); hit = keys[j] == ck
    return hit, np.where(hit, rnk[j], 0).astype(np.int16)


def basis(users, items, k=24, kmeans_top=8000, seed=0):
    """Impression SVD (binary user x item, sqrt-degree normalised), popularity factor dropped, unit rows (23-d),
    k-means K=20 on the 8000 most-shown items' first 19 dims. users/items: flat impression arrays."""
    key = np.unique(users.astype(np.int64) * NI + items)
    M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI)); del key
    rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    A = (sp.diags(1 / np.maximum(rr, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64)
    _, s, Vt = svds(A, k=k, random_state=seed); del A, M
    o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32)
    ni = np.bincount(items, minlength=NI)
    km = KMeans(K, n_init=3, random_state=seed).fit(G[np.argsort(-ni)[:kmeans_top], :19]); Cn = unit(km.cluster_centers_)
    lab = (G[:, :19] @ Cn.T).argmax(1); lab[ni == 0] = -1
    return G, lab, ni


def user_sum(users, items, F):
    """Sum over (user, item) rows of F[item], as an (NU, d) float64 array, via a sparse product (no big gather)."""
    M = sp.csr_matrix((np.ones(len(users), np.float64), (np.asarray(users, np.int64), np.asarray(items, np.int64))), shape=(NU, NI))
    return np.asarray(M @ F.astype(np.float64))


def group_means(G, lab, w):
    D = G.shape[1]; m = np.zeros((K, D), np.float64)
    for g in range(K):
        s_ = lab == g
        if s_.any() and w[s_].sum() > 0:
            m[g] = (w[s_, None] * G[s_]).sum(0) / w[s_].sum()
    return m.astype(F32)


def within_auc(S, Y, M0):
    """Mean within-event AUC over events with exactly one click among masked rows and >= 1 masked negative."""
    okk = ((Y & M0).sum(1) == 1) & ((M0 & ~Y).sum(1) > 0); s_, y, mm = S[okk], Y[okk], M0[okk]
    sc = s_[y & mm][:, None]; neg = mm & ~y
    return float(((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean())


def first_events(eu, ets, lo, hi):
    v = np.flatnonzero((ets >= lo) & (ets < hi)); v = v[np.argsort(ets[v], kind='stable')]
    _, f = np.unique(eu[v], return_index=True); return np.sort(v[f])
