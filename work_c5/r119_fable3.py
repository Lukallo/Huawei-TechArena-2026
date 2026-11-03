# R119 (magpie, Fable CYCLE_OFFSETS_FABLE.md): three event-level offsets, screened over combo9 + 0.07 f24 + 0.02 R102 (stand-in).
#  A  R102-S: user has-click lift in the scored event's stratum (slate contains a repeat item of the event's own visible history or not)
#  B  R102-F: user has-click lift on SESSION-START events (gap > 6 h since the user's previous event); val/eval rows are first-after-cut
#  C  ISH: item's 'slate gets a click on ANOTHER item' rate over its pre-cut showings (MoM beta), averaged over the scored slate
# Lift form = logit(q_stratum) - logit(q_pooled), both beta-binomial (strength 9.3) toward the population; events < C4 only.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
C4, NU, NI = 1737331200 + 4 * 86400, 54456, 50000; lg = lambda p: np.log(p / (1 - p))
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
e_ts, eu = T['e_ts'], T['e_user'].astype(np.int64); o = np.argsort(T['r_ev'], kind='stable')
C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool); hc = Y.any(1).astype(float)
hoff, hitem = T['h_off'], T['h_item'].astype(np.int64)
def has_rep(e):
    h = hitem[hoff[e]:hoff[e + 1]]; return bool(len(h)) and np.isin(C[e], h).any()
pre = np.flatnonzero(e_ts < C4); vev = T['r_ev'][ri][::10]; vu = eu[vev]
rep_pre = np.array([has_rep(e) for e in pre]); rep_v = np.array([has_rep(e) for e in vev])
# session start: gap > 6 h since the user's previous event (any event)
oo = np.lexsort((e_ts, eu)); gap = np.full(len(e_ts), np.inf); same = eu[oo][1:] == eu[oo][:-1]; gap[oo[1:][same]] = (e_ts[oo][1:] - e_ts[oo][:-1])[same] / 3600.
ss_pre = gap[pre] > 6
r0 = hc[pre].mean(); S = 9.3
def rate(mask):
    n = np.bincount(eu[pre][mask], minlength=NU).astype(float); k = np.bincount(eu[pre][mask], weights=hc[pre][mask], minlength=NU); return n, k
n_all, k_all = rate(np.ones(len(pre), bool)); q_all = (k_all + S * r0) / (n_all + S)
def strat_lift(mask_pre, val_in):
    nR, kR = rate(mask_pre); nN, kN = rate(~mask_pre)
    qR = (kR + S * q_all) / (nR + S); qN = (kN + S * q_all) / (nN + S)          # shrink each stratum toward the user's pooled rate
    m = (nR >= 5) & (nN >= 5); d = kR[m] / nR[m] - kN[m] / nN[m]; ev_ = np.mean(kR[m] / nR[m] * (1 - kR[m] / nR[m]) / nR[m] + kN[m] / nN[m] * (1 - kN[m] / nN[m]) / nN[m])
    print(f'   excess variance of the stratum gap across users: {d.var() - ev_:+.5f} (users {m.sum():,})')
    return lg(np.where(val_in, qR[vu], qN[vu])) - lg(q_all[vu])
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
base = zb + 0.07 * f24 + 0.02 * r102; fm, rm = f24.reshape(-1, 10).mean(1), r102[::10]; hcv = y.reshape(-1, 10).max(1)
def gate(x, gs=(-0.03, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in gs)[1]; d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - bf[f])
    return np.array(d)
def report(nm, ev_val):
    c1, c2 = np.corrcoef(ev_val, fm)[0, 1], np.corrcoef(ev_val, rm)[0, 1]
    x = np.repeat((ev_val - ev_val.mean()) / ev_val.std(), 10); d = gate(x)
    print(f'{nm:10s} corr f24-mean {c1:+.3f} R102 {c2:+.3f} | has-click AUC {AUC(hcv, ev_val):.4f} | ADD {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} ({(d > 0).sum()}/4)')
print(f'val: slates with a repeat item {rep_v.mean():.3f}; session-start share of pre events {ss_pre.mean():.3f}')
print('A R102-S (repeat-in-slate stratum)'); report('A', strat_lift(rep_pre, rep_v))
print('B R102-F (session-start stratum; val events scored in the session-start stratum)'); report('B', strat_lift(ss_pre, np.ones(len(vev), bool)))
# C: item's other-click slate rate
it = C[pre].ravel(); oth = (np.repeat(hc[pre], 10) - Y[pre].ravel()).clip(0)      # slate has a click on another item
ni = np.bincount(it, minlength=NI).astype(float); ki = np.bincount(it, weights=oth, minlength=NI); ok = ni >= 20; p_ = ki[ok] / ni[ok]
mu, va = p_.mean(), p_.var() - np.mean(p_ * (1 - p_) / ni[ok]); s_ = mu * (1 - mu) / max(va, 1e-5) - 1
qi = (ki + s_ * mu) / (ni + s_); print(f'C ISH: item prior strength {s_:.1f}, excess var {va:+.5f}; corr(qi, log n_i) {np.corrcoef(lg(qi[ni > 0]), np.log(ni[ni > 0]))[0, 1]:+.3f}')
vi = T['r_item'][ri].astype(np.int64).reshape(-1, 10); report('C', lg(qi[vi]).mean(1))
