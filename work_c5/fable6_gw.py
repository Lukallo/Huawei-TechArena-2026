# FABLE6: (1) is the BUA gain = "within-slate spread of f24 scaled by user evidence"? arm gw<a>: m_e + exp(a z_u) (c - m_e)
# on the plain f24 and on the ref column; (2) standalone AUC of the ref column by user-evidence bucket (where is the loss?).
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
T = np.load('data/train.npz'); T = {k: T[k] for k in T.files}
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2 ** 32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
b0 = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
GS = (0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12); Sm = np.isin(fold, (0, 1)); Cm = ~Sm
def pick(c): return max((AUC(y[Sm], b0[Sm] + g * c[Sm]), g) for g in GS)
REF = np.load('work_c5/r101/r101_f24_b14_bua0.3_jbua0.15_va.npy').astype(float); rs, gr = pick(REF); rc = AUC(y[Cm], b0[Cm] + gr * REF[Cm])
F1 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float)
pe = np.flatnonzero(T['e_ts'] < C4); eu = T['e_user'][pe].astype(np.int64)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique((hu[m] * NI + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60); wu = k // (NI * (1 << 22))
nev = np.bincount(eu, minlength=NU); nwarm = np.bincount(wu, minlength=NU); z = np.log1p(nev + nwarm); z = (z - z.mean()) / z.std()
tu = T['r_user'][ri].astype(np.int64)[::10]; zr = np.repeat(z[tu], 10)
def report(a, c):
    s_, g = pick(c); cc = AUC(y[Cm], b0[Cm] + g * c[Cm]); fd = [AUC(y[fold == f], b0[fold == f] + g * c[fold == f]) - AUC(y[fold == f], b0[fold == f] + gr * REF[fold == f]) for f in range(4)]
    print(f'ARM {a:14s} standalone {AUC(y, c):.5f} | vs ref: select {s_ - rs:+.7f} confirm {cc - rc:+.7f} | g {g} | folds(e-5) {np.round(np.array(fd) * 1e5).astype(int)}')
def within_scale(c, a):
    me = np.repeat(c.reshape(-1, 10).mean(1), 10); return me + np.exp(a * zr) * (c - me)
def between_scale(c, a):
    me = np.repeat(c.reshape(-1, 10).mean(1), 10); return np.exp(a * zr) * me + (c - me)
for a in (0.15, 0.3, 0.45): report(f'f24 gw{a}', within_scale(F1, a))
for a in (0.15, 0.3): report(f'ref gw{a}', within_scale(REF, a))
for a in (-0.3, 0.3): report(f'ref gb{a}', between_scale(REF, a))
for a in (0.15, 0.3): report(f'f24 all x{a}', F1 * np.exp(a * zr))
# base's own within part scaled by user evidence (heteroskedastic blend reading)
for a in (-0.1, -0.05, 0.05, 0.1):
    me = np.repeat(b0.reshape(-1, 10).mean(1), 10); bb = me + np.exp(a * zr) * (b0 - me); c = bb + gr * REF
    fd = [AUC(y[fold == f], c[fold == f]) - AUC(y[fold == f], b0[fold == f] + gr * REF[fold == f]) for f in range(4)]
    print(f'base within x exp({a:+} z_u) (+ ref at g {gr}): folds(e-5) {np.round(np.array(fd) * 1e5).astype(int)}  mean {np.mean(fd):+.7f}')
# where is the loss: standalone AUC of ref / f24 / base by evidence bucket (row AUC inside the bucket's events)
ne = nev[tu]; nw = nwarm[tu]
for nm, lo, hi in (('nev 0', 0, 1), ('nev 1-2', 1, 3), ('nev 3-5', 3, 6), ('nev 6-11', 6, 12), ('nev 12-24', 12, 25), ('nev 25-59', 25, 60), ('nev 60+', 60, 10 ** 9)):
    s = np.repeat((ne >= lo) & (ne < hi), 10)
    if s.sum() > 2000: print(f'{nm:10s} events {s.sum() // 10:6d}  AUC base {AUC(y[s], b0[s]):.4f}  f24 {AUC(y[s], F1[s]):.4f}  ref {AUC(y[s], REF[s]):.4f}  base+ref {AUC(y[s], b0[s] + gr * REF[s]):.4f}  gain(e-4) {(AUC(y[s], b0[s] + gr * REF[s]) - AUC(y[s], b0[s])) * 1e4:+.1f}')
for nm, lo, hi in (('nwarm 0', 0, 1), ('nwarm 1-4', 1, 5), ('nwarm 5-14', 5, 15), ('nwarm 15+', 15, 10 ** 9)):
    s = np.repeat((nw >= lo) & (nw < hi), 10)
    if s.sum() > 2000: print(f'{nm:10s} events {s.sum() // 10:6d}  AUC base {AUC(y[s], b0[s]):.4f}  f24 {AUC(y[s], F1[s]):.4f}  ref {AUC(y[s], REF[s]):.4f}  base+ref {AUC(y[s], b0[s] + gr * REF[s]):.4f}  gain(e-4) {(AUC(y[s], b0[s] + gr * REF[s]) - AUC(y[s], b0[s])) * 1e4:+.1f}')
