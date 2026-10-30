# Discoverer round 4, part d: the exposure space is ~20 discrete item groups. Which form of the group signal is best?
#  1 group assignment: centres from the best-measured items (all train impressions, other users only would be the
#    production rule; here the diagnostic uses the day-4 basis), cos to own centre by item impression count
#  2 within-event on VAL_DAY=4 fresh rows: e_u . f_i (production form) vs e_u . centre[g(i)] (denoised item side)
#    vs per-user group distributions (impressions, clicks, own slate), shrunk, plus cross-fitted combinations with
#    taste and with each other
#  3 the same at the day-1 cutoff (weak item factors), where denoising should matter most
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans
t0 = time.time(); T0, DAY = 1737331200, 86400; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz')
r_item = T['r_item'].astype(np.int64); r_ev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64)
o2 = np.argsort(r_ev, kind='stable'); cand = r_item[o2].reshape(-1, 10); ycl = T['r_click'][o2].reshape(-1, 10).astype(bool); del o2
hi_ = T['h_item'].astype(np.int64); hts = T['h_ts']; hev = np.repeat(np.arange(len(ets)), np.diff(T['h_off']))
HK = np.unique(eu[hev] * NI + hi_); HT = None
hk_all = (eu[hev] * NI + hi_, hts); del hi_, hev
def run(day, K=20):
    C = T0 + day * DAY
    pe = np.flatnonzero(ets < C); Iu = np.repeat(eu[pe], 10); Ii = cand[pe].ravel(); Iy = ycl[pe].ravel()
    key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
    rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    _, s, Vt = svds((sp.diags(1 / np.maximum(rr, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64), k=24, random_state=0)
    o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32); del M, key
    ni = np.bincount(Ii, minlength=NI)
    km = KMeans(K, n_init=3, random_state=0).fit(G[np.argsort(-ni)[:8000], :19]); Cn = unit(km.cluster_centers_)
    simc = G[:, :19] @ Cn.T; lab = simc.argmax(1); top2 = -np.sort(-simc, 1)[:, :2]
    print(f'\n=== cutoff day {day}: group sizes min/med/max {np.bincount(lab, minlength=K).min()}/{int(np.median(np.bincount(lab, minlength=K)))}/{np.bincount(lab, minlength=K).max()}', flush=True)
    for lo, hi in ((0, 20), (20, 50), (50, 100), (100, 200), (200, 10**9)):
        m = (ni >= lo) & (ni < hi)
        print(f'  items imp [{lo},{hi}): n {m.sum():6d}  cos to own centre {top2[m, 0].mean():.3f}  margin over 2nd {np.mean(top2[m, 0] - top2[m, 1]):.3f}')
    Gc = np.zeros_like(G); Gc[:, :19] = Cn[lab] * np.linalg.norm(G[:, :19], axis=1, keepdims=True).mean()   # denoised f
    vev = np.flatnonzero((ets >= C) & (ets < C + DAY)); vev = vev[np.unique(eu[vev], return_index=True)[1]]
    U_ = eu[vev]; Cv = cand[vev]; Yv = ycl[vev]
    ck = np.unique(Iu[Iy] * NI + Ii[Iy]); fresh = ~np.isin(U_[:, None] * NI + Cv, ck)
    nimp_u = np.bincount(Iu, minlength=NU); ncl_u = np.bincount(Iu[Iy], minlength=NU)
    M0 = fresh & ((nimp_u[U_] >= 10) & (ncl_u[U_] >= 1))[:, None]
    half = (U_ * 2654435761 % 1000003) % 2 == 0
    def within(Sc, ev=None):
        ok = ((Yv & M0).sum(1) == 1) & ((M0 & ~Yv).sum(1) > 0)
        if ev is not None: ok &= ev
        s_, y, m = Sc[ok], Yv[ok], M0[ok]; sc = s_[y & m][:, None]; neg = m & ~y
        return ((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean()
    def combo(parts):
        Z = [(x - x[M0].mean()) / x[M0].std() for x in parts]; ws = np.linspace(-0.5, 1.5, 21)
        def best(ev):
            w = np.zeros(len(Z)); w[0] = 1
            for _ in range(2):
                for j in range(1, len(Z)):
                    sc_ = []
                    for v in ws:
                        w2 = w.copy(); w2[j] = v; sc_.append(within(sum(a * b for a, b in zip(w2, Z)), ev))
                    w[j] = ws[int(np.argmax(sc_))]
            return w
        wA, wB = best(half), best(~half)
        return 0.5 * (within(sum(a * b for a, b in zip(wB, Z)), half) + within(sum(a * b for a, b in zip(wA, Z)), ~half))
    E = np.zeros((NU, 23)); np.add.at(E, Iu, G[Ii]); np.add.at(E, U_, G[Cv].sum(1)); Eu = unit(E).astype(F32)
    Ec = np.zeros((NU, 23)); np.add.at(Ec, Iu, Gc[Ii]); np.add.at(Ec, U_, Gc[Cv].sum(1)); Ecu = unit(Ec).astype(F32)
    x_prod = np.einsum('bd,bkd->bk', Eu[U_], G[Cv]); x_cen = np.einsum('bd,bkd->bk', Ecu[U_], Gc[Cv])
    # per-user group distributions (impressions incl. own slate; clicks incl. warm-up history clicks before C)
    gi = np.bincount(Iu * K + lab[Ii], minlength=NU * K).reshape(NU, K).astype(float); np.add.at(gi, (U_[:, None], lab[Cv]), 1)
    hk, ht = hk_all; hm = ht < C; hku = np.unique(hk[hm]); cu, ci = hku // NI, hku % NI
    gc = np.bincount(cu * K + lab[ci], minlength=NU * K).reshape(NU, K).astype(float)
    pg = gi.sum(0) / gi.sum()
    pi_imp = (gi + 5 * pg) / (gi.sum(1, keepdims=True) + 5); pi_clk = (gc + 3 * pi_imp) / (gc.sum(1, keepdims=True) + 3)
    q = (U_[:, None], lab[Cv])
    l_imp = np.log(pi_imp[q] / pg[lab[Cv]]); l_clk = np.log(pi_clk[q] / pg[lab[Cv]]); l_rel = np.log(pi_clk[q] / pi_imp[q])
    own = np.zeros((len(U_), K)); np.add.at(own, (np.repeat(np.arange(len(U_)), 10), lab[Cv].ravel()), 1); l_own = own[np.arange(len(U_))[:, None], lab[Cv]]
    # taste: Rocchio-free proxy = mean ft k14 8-sphere of pre-C clicks (history incl. warm-up)
    Vf = np.load(f'data/ft_c{C}_k14_r0.4_c0.35_e8.npz')['V'] if day > 0 else None
    Vc = Vf - Vf.mean(0); V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T)
    Q = np.zeros((NU, 8)); np.add.at(Q, cu, V[ci]); tas = np.einsum('bd,bkd->bk', unit(Q)[U_], V[Cv])
    print(f'  fresh rows {M0.sum():,}. within-event AUC (fresh):')
    for nm, x in (('e_u . f_i (production form)', x_prod), ('e_u . centre[g(i)] (denoised items)', x_cen),
                  ('log pi_imp(g) / p(g)  (user group impression share)', l_imp), ('log pi_clk(g) / p(g)  (user group click share, shrunk to imp)', l_clk),
                  ('log pi_clk / pi_imp  (click-over-exposure)', l_rel), ('own-slate count of the group', l_own), ('taste (mean-click 8-sphere)', tas)):
        print(f'    {nm:62s} {within(x):.4f}', flush=True)
    print(f'    combos: taste + prod {combo([tas, x_prod]):.4f} | taste + centre {combo([tas, x_cen]):.4f} | taste + prod + centre {combo([tas, x_prod, x_cen]):.4f}', flush=True)
    print(f'            taste + prod + l_clk {combo([tas, x_prod, l_clk]):.4f} | taste + prod + l_imp + l_clk {combo([tas, x_prod, l_imp, l_clk]):.4f} | taste + prod + l_rel + own {combo([tas, x_prod, l_rel, l_own]):.4f}', flush=True)
for d in (4, 1):
    run(d)
print(f'done [{time.time()-t0:.0f}s]')
