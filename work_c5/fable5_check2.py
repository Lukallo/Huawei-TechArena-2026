# CYCLE_FABLE5 pre-checks part 2 (laptop, stand-in combo9 + 0.07 f24 + 0.02 R102; 4 event folds as in r119_fable3.py):
#  H1  offset SHAPE: do event-level offsets belong on a log-p scale (multiplicative) rather than a constant probit shift?
#      (a) interaction arm: base + a * x_e * (zb - mean zb), x_e = the event-level offset sum; (b) log-space arm: logit(Platt(zb)) + g*offsets.
#  H2  contrastive user (skips only from CLICKED events, no-click events dropped) vs standard Rocchio: within-slate AUC + corr (proxy for a BT posterior).
#  H3  within-slate taste AUC by user has-click-propensity tercile, REAL vs TWIN (is sharpness tied to propensity on real only?).
import numpy as np, time, os
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
t0 = time.time(); say = lambda *a: print(f'[{time.time()-t0:4.0f}s]', *a, flush=True)
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); T = {k: T[k] for k in T.files}
fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
e_ts, eu = T['e_ts'], T['e_user'].astype(np.int64); o = np.argsort(T['r_ev'], kind='stable')
C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool); hc = Y.any(1).astype(float)
pre = np.flatnonzero(e_ts < C4); vev = T['r_ev'][ri][::10]; vu = eu[vev]
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
off = 0.07 * f24 + 0.02 * r102; base = zb + off
xe = np.repeat(off.reshape(-1, 10).mean(1), 10)          # event-level part of the offset sum
def cv(colfun, grid, label):
    """colfun(g) -> score column; g picked on 3 folds, scored on the 4th; delta vs base per fold"""
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []; gs = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], colfun(g_)[tr]), g_) for g_ in grid)[1]; gs.append(g)
        d.append(AUC(y[fold == f], colfun(g)[fold == f]) - bf[f])
    d = np.array(d); print(f'{label:52s} {d.mean():+.6f} folds {np.round(d*1e5).astype(int)} ({(d>0).sum()}/4) g {gs}')
pass
# H1 (a): interaction of the event-level offset with the row's own standing
zc = zb - zb.mean()
pass
# same with the within-event standing (row minus its event mean) instead of global standing
zw = zb - np.repeat(zb.reshape(-1, 10).mean(1), 10)
pass
# H1 (b): Platt-calibrate zb to log-odds on the train folds, add the offsets in log-odds space (multiplicative in p), scale by s
from sklearn.linear_model import LogisticRegression
def platt(tr):
    lr = LogisticRegression(C=1e6).fit(zb[tr, None], y[tr]); return lr.coef_[0, 0], lr.intercept_[0]
bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)])
for s in (0.5, 1.0, 1.5):
    d = []
    for f in range(4):
        a, b = platt(fold != f); lo = a * zb + b; col = lo + s * a * off      # offsets scaled to the logit slope a (s = 1: same probit-unit size as now)
        d.append(AUC(y[fold == f], col[fold == f]) - bf[f])
    d = np.array(d); print(f'H1b  logit(Platt(zb)) + {s:.1f}*a*off (slope a~{a:.2f})          {d.mean():+.6f} folds {np.round(d*1e5).astype(int)} ({(d>0).sum()}/4)')
# H1 (c): a log-p (not logit) form: log p = log sigma(lo); event offset multiplies p -> add to log p, then rank. Equivalent order to logit? no: log p vs logit differ at high p only; test anyway.
d = []
for f in range(4):
    a, b = platt(fold != f); lo = a * zb + b; lp = -np.log1p(np.exp(-lo)); col = lp + a * off
    d.append(AUC(y[fold == f], col[fold == f]) - bf[f])
d = np.array(d); print(f'H1c  log sigma(Platt) + a*off                              {d.mean():+.6f} folds {np.round(d*1e5).astype(int)} ({(d>0).sum()}/4)')

# ---- H2 / H3: taste scores from history + pre-C4 events, REAL and TWIN with the same code
def taste_block(T, Vpath, tag, val_ev, val_rows_y, val_users, val_C):
    V = np.load(Vpath); V = V['V'] if hasattr(V, 'files') else V; V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9); V = V.astype(np.float32)
    e_ts, eu = T['e_ts'], T['e_user'].astype(np.int64); o = np.argsort(T['r_ev'], kind='stable')
    C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool); hc = Y.any(1)
    pre = np.flatnonzero(e_ts < C4)
    # clicks: warm-up + in-window from the history fields of ALL events (dedup by user-item-ts) restricted to ts < C4
    hu = np.repeat(eu, np.diff(T['h_off'])); hm = T['h_ts'] < C4
    k = np.unique((hu[hm] * NI + T['h_item'][hm].astype(np.int64)) * (1 << 22) + (T['h_ts'][hm] - T0 + 30 * DAY) // 60)
    cu, ci = k // (NI * (1 << 22)), (k // (1 << 22)) % NI
    D = V.shape[1]; Sc = np.zeros((NU, D), np.float32); np.add.at(Sc, cu, V[ci]); nc = np.bincount(cu, minlength=NU).astype(np.float32)
    # skips: all pre-C4 impressions not clicked, split by event type
    sk = ~Y[pre]; ev_u = np.repeat(eu[pre], 10); it = C[pre].ravel(); skf = sk.ravel(); clk_ev = np.repeat(hc[pre], 10)
    def skipsum(mask):
        S = np.zeros((NU, D), np.float32); np.add.at(S, ev_u[mask], V[it[mask]]); return S, np.bincount(ev_u[mask], minlength=NU).astype(np.float32)
    S_all, n_all = skipsum(skf); S_clk, n_clk = skipsum(skf & clk_ev)
    def rocchio(S_sk, n_sk):
        mc = Sc / np.maximum(nc, 1)[:, None]; ms = S_sk / np.maximum(n_sk, 1)[:, None]
        u = mc - 0.8 * (n_sk / (n_sk + 50))[:, None] * ms; return u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
    u_std, u_con = rocchio(S_all, n_all), rocchio(S_clk, n_clk)
    # within-slate AUC on clicked val events
    yv = val_rows_y.reshape(-1, 10).astype(bool); clicked = yv.any(1); Cv = val_C[clicked]; uv = val_users[clicked]
    def within(u):
        s = np.einsum('ed,ekd->ek', u[uv], V[Cv]); r = (s > s[yv[clicked]][:, None]).sum(1) + 0.5 * (s == s[yv[clicked]][:, None]).sum(1) - 0.5
        return 1 - r.mean() / 9
    s_std = np.einsum('ed,ekd->ek', u_std[uv], V[Cv]); s_con = np.einsum('ed,ekd->ek', u_con[uv], V[Cv])
    print(f'H2 {tag}: within-slate AUC standard Rocchio {within(u_std):.4f} | contrastive (skips from clicked events only) {within(u_con):.4f} | '
          f'row corr of the two scores {np.corrcoef(s_std.ravel(), s_con.ravel())[0,1]:.4f}; users with 0 clicks {(nc[uv]==0).mean():.3f}')
    # H3: within-slate AUC by the user's pre-C4 has-click propensity tercile (users with >= 8 pre-C4 events), standard Rocchio
    n_u = np.bincount(eu[pre], minlength=NU).astype(float); k_u = np.bincount(eu[pre], weights=hc[pre].astype(float), minlength=NU)
    ok = n_u[uv] >= 8; q = k_u[uv[ok]] / n_u[uv[ok]]; ter = np.digitize(q, np.percentile(q, [33.3, 66.7]))
    s = s_std[ok]; yy = yv[clicked][ok]
    out = []
    for t in range(3):
        m = ter == t; r = (s[m] > s[m][yy[m]][:, None]).sum(1); out.append(1 - r.mean() / 9)
    print(f'H3 {tag}: within-slate AUC (standard Rocchio) by user propensity tercile low/mid/high: {np.round(out, 4)} (n {np.bincount(ter)}); '
          f'tercile edges q {np.round(np.percentile(q, [33.3, 66.7]), 3)}')
val_C = T['r_item'][ri].astype(np.int64).reshape(-1, 10)
say('REAL taste block'); taste_block(T, 'data/ft_c1737676800_k24_r0.4_c0.35_e8.npz', 'REAL', vev, y, vu, val_C)
# twin: val proxy = first event at/after C4 per user (same users/slates as real since impressions are shared; labels differ)
W = np.load('work_c4/twin3/train.npz'); W = {k: W[k] for k in W.files}
ew_ts, ew_u = W['e_ts'], W['e_user'].astype(np.int64); ow = np.argsort(W['r_ev'], kind='stable'); Cw = W['r_item'][ow].reshape(-1, 10).astype(np.int64); Yw = W['r_click'][ow].reshape(-1, 10)
post = np.flatnonzero(ew_ts >= C4); o2 = np.lexsort((ew_ts[post], ew_u[post])); ps = post[o2]; first = np.ones(len(ps), bool); first[1:] = ew_u[ps][1:] != ew_u[ps][:-1]; valw = ps[first]
say(f'TWIN taste block (val proxy {len(valw):,} first events; twin has-click {Yw.max(1).mean():.3f})')
taste_block(W, 'work_c4/twin3/ft_c1737676800_k24_r0.4_c0.35_e8.npz', 'TWIN', valw, Yw[valw].ravel().astype(int), ew_u[valw], Cw[valw])
say('done')
