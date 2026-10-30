# Discoverer round 7, prep: twin v3 visible histories, the production SVD init at C4, and the evaluator's cached
# non-taste features (r6_cmp.py's light estimator, twin world only) plus fixed label draws of the val events.
from r7_common import *

R_DRAWS = 6; rng = np.random.default_rng(77)
ram('start')
W = load_world(); eu, ets, C, Y, rep, rnk = W['eu'], W['ets'], W['C'], W['Y'], W['rep'], W['rnk']
cl_u, cl_i, cl_t = W['cl_u'], W['cl_i'], W['cl_t']; nE = len(eu)

if WORLD == 'real':
    hoff, hitem = W['hoff'], W['hitem']; L = np.minimum(np.diff(hoff), HL); H = np.full((len(eu), HL), -1, np.int32)
    for j in range(HL):
        hs = L > j; H[hs, HL - 1 - j] = hitem[hoff[1:][hs] - 1 - j]
else:
    H, L = event_history(eu, ets, cl_u, cl_i, cl_t)
log(f'history length agreement with the simulator Lev: {(L == W["Lev"]).mean():.4f} (mean L {L.mean():.2f} vs {W["Lev"].mean():.2f})')
pre = cl_t < C4
Vn = svd_init(cl_u[pre], cl_i[pre])
imp = W['imp_all'] if WORLD == 'real' else np.bincount(C.ravel(), minlength=NI).astype(np.float64)
np.savez(PREP, H=H, Vn=Vn, imp=imp)
log('saved histories + SVD init')
ram('after H')

# ---------------------------------------------------------------- evaluator features (r6_cmp.features, twin only)
vev = first_events(eu, ets, C4, T0 + 7 * DAY); U = eu[vev]; nV = len(vev)
half = (U * 2654435761 % 1000003) % 2 == 0
pe = np.flatnonzero(ets < C4)
Iu = np.r_[np.repeat(eu[pe], 10), np.repeat(U, 10)]; Ii = np.r_[C[pe].ravel(), C[vev].ravel()]
G4, lab4, ni4 = basis(Iu, Ii); m4 = group_means(G4, lab4, ni4.astype(float))
Eu = unit(user_sum(Iu, Ii, G4)).astype(F32)
g4 = np.maximum(lab4[Ii], 0); nug = np.bincount(Iu * K + g4, minlength=NU * K).reshape(NU, K).astype(float)
pg = nug.sum(0) / nug.sum(); pih = (nug + 5 * pg) / (nug.sum(1, keepdims=True) + 5)
del Iu, Ii
kk = np.unique(cl_u[pre] * NI + cl_i[pre]); cu, ci = kk // NI, kk % NI
skm = ~Y[pe]; su = np.repeat(eu[pe], 10)[skm.ravel()]; si = C[pe][skm]
nc = np.bincount(cu, minlength=NU).astype(float); ns = np.bincount(su, minlength=NU).astype(float)
nev = np.bincount(eu[pe], minlength=NU).astype(float); nhas = np.bincount(eu[pe], weights=Y[pe].any(1), minlength=NU)
rate = (nhas + 5 * nhas.sum() / nev.sum()) / (nev + 5)
Cv = C[vev]; Lg = np.maximum(lab4[Cv], 0)
grp = np.einsum('bd,bkd->bk', Eu[U], m4[Lg]); win = np.einsum('bd,bkd->bk', Eu[U], G4[Cv]) - grp
Z = np.c_[np.log(rate[U] / (1 - rate[U])), np.log1p(nev[U]), np.log1p(L[vev].clip(0, 20))]
if WORLD == 'twin':
    TW = np.load(f'{TW_DIR}/twin.npz'); Pt = TW['p'][vev].astype(np.float64); del TW
else:
    Pt = np.zeros((nV, 10)); R_DRAWS = 1
def draw(Pt):
    cs = np.cumsum(Pt, 1); r = rng.random(len(Pt))[:, None]; k = (cs < r).sum(1)
    Yd = np.zeros(Pt.shape, bool); hit = k < 10; Yd[np.flatnonzero(hit), k[hit]] = True; return Yd
draws = np.stack([Y[vev]] + [draw(Pt) for _ in range(R_DRAWS - 1)])
nimp_pre = np.bincount(C[pe].ravel(), minlength=NI).astype(float)
nval = np.bincount(Cv.ravel(), minlength=NI).astype(float)
# per-event exposure columns for ALL pre-C4 events (for the exposure-aware fits), on the pre-C4-only basis
np.savez(EVF, vev=vev, U=U, Cv=Cv, half=half, grp=grp, win=win, lpi=np.log(pih[U[:, None], Lg] / pg[Lg]),
         rep=rep[vev].astype(float), reprec=(rep[vev] & (rnk[vev] <= 3) & (rnk[vev] > 0)).astype(float),
         pop=np.log1p(ni4[Cv]).astype(float), Z=Z, draws=draws, Pt=Pt, cu=cu, ci=ci, su=su, si=si, nc=nc, ns=ns,
         nimp_pre=nimp_pre, nval=nval, **({'Vt': W['Vt']} if WORLD == 'twin' else {}),
         E4=Eu, G4=G4, lab4=lab4, m4=m4, lpi_all=np.log(pih / pg).astype(F32))
log(f'saved evaluator features: {nV:,} val events, {R_DRAWS} label draws')
ram('end')
