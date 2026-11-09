# R145 (magpie): within-slate interaction offsets (Marsellus 01:18 priority 1, box4 s2pt family). Each column = a x b on val rows,
# DEMEANED within the event, b's standardised; screened over the stand-in (combo9 + 0.07 f24 + 0.02 R102) + a pop x taste control.
# Leak-free: item / user stats from events < C4 (and the event's own visible history for repeat flags).
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
T0, DAY = 1737331200, 86400; C4, NU, NI = T0 + 4 * DAY, 54456, 50000
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
ev_r = T['r_ev']; e_ts, eu = T['e_ts'], T['e_user'].astype(np.int64)
pre_rows = np.flatnonzero(e_ts[ev_r] < C4); it_pre = T['r_item'][pre_rows].astype(np.int64); cl_pre = T['r_click'][pre_rows].astype(float)
imp = np.bincount(it_pre, minlength=NI).astype(float); clk = np.bincount(it_pre, weights=cl_pre, minlength=NI)
r0 = clk.sum() / imp.sum(); ctr = (clk + 50 * r0) / (imp + 50)
vev = ev_r[ri][::10]; vu = eu[vev]; vi = T['r_item'][ri].astype(np.int64)
pe = np.flatnonzero(e_ts < C4); nev = np.bincount(eu[pe], minlength=NU).astype(float)
o = np.argsort(ev_r, kind='stable'); Yall = T['r_click'][o].reshape(-1, 10); hc = Yall.any(1)
nclk = np.bincount(eu[pe], weights=hc[pe], minlength=NU).astype(float)
last = np.full(NU, -1, np.int64); np.maximum.at(last, eu[pe], e_ts[pe]); dl = np.where(last[vu] >= 0, (e_ts[vev] - last[vu]) / 3600., 500.)
hoff, hitem, hts = T['h_off'], T['h_item'].astype(np.int64), T['h_ts']
rep = np.zeros((len(vev), 10)); hlen = np.diff(hoff)[vev].astype(float); lastclk_age = np.zeros(len(vev))
for k, e in enumerate(vev):
    h = hitem[hoff[e]:hoff[e + 1]]
    if len(h): rep[k] = np.isin(vi.reshape(-1, 10)[k], h); lastclk_age[k] = (e_ts[e] - hts[hoff[e]:hoff[e + 1]].max()) / 3600.
J = np.load('work_c5/r101/joint_b14.npz'); U, V = J['U'], J['V']; Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
taste = np.einsum('nd,nd->n', np.repeat(Un[vu], 10, 0), V[vi]); f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float)
R = lambda a: np.repeat(a, 10); s = lambda v: (v - v.mean()) / (v.std() + 1e-12)
dm = lambda x: (x.reshape(-1, 10) - x.reshape(-1, 10).mean(1, keepdims=True)).ravel()
lpop = s(np.log1p(imp[vi])); lctr = s(np.log(ctr[vi])); tst = s(taste); ff = s(f24); repr_ = rep.ravel()
ua = s(R(np.log1p(nev[vu]))); ur = s(R(np.log((nclk[vu] + 3) / (nev[vu] + 5)))); udl = s(R(np.log1p(dl))); ucl = s(R(np.log1p(lastclk_age))); uh = s(R(hlen))
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
base0 = zb + 0.07 * f24 + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
GS = (-0.04, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.04)
def gate(base, x):
    b = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []; gg = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in GS)[1]; gg.append(g); d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - b[f])
    return np.array(d), gg
cols = {'pop x taste (s2pt-like)': lpop * tst, 'pop x f24': lpop * ff, 'ctr x taste': lctr * tst, 'repeat x taste': repr_ * tst,
        'repeat x user rate': repr_ * ur, 'repeat x delay': repr_ * udl, 'taste x delay': tst * udl, 'taste x last-click age': tst * ucl,
        'taste x user activity': tst * ua, 'taste x hist len': tst * uh, 'pop x user activity': lpop * ua, 'pop x user rate': lpop * ur,
        'ctr x user rate': lctr * ur, 'ctr x user activity': lctr * ua, 'pop x delay': lpop * udl, 'f24 x user rate': ff * ur}
X = {k: s(dm(v)) for k, v in cols.items()}
d, gg = gate(base0, X['pop x taste (s2pt-like)']); print(f'control pop x taste on stand-in: {d.mean():+.7f} {np.round(d * 1e6).astype(int)} g {gg}')
base1 = base0 + float(np.median(gg)) * X['pop x taste (s2pt-like)']
for k, x in X.items():
    d0, _ = gate(base0, x); d1, g1 = gate(base1, x)
    print(f'{k:24s} corr(s2pt) {np.corrcoef(x, X["pop x taste (s2pt-like)"])[0, 1]:+.2f} | on stand-in {d0.mean():+.7f} ({(d0 > 0).sum()}/4) | after s2pt {d1.mean():+.7f} {np.round(d1 * 1e6).astype(int)} ({(d1 > 0).sum()}/4) g {g1}')
