#!/usr/bin/env python3
# osprey copy of box/box4_r53_anatomy.py with DATA=<dir> (R66: run the R53 scalars on a twin vs real with the same estimator)
"""box4 R53 step 1: MISSPECIFICATION ANATOMY of the plain sphere-MNL likelihood on real day-4 val, R25 point.
Model (fitted on TRAINING slates < CUT, scored on val):  z_k = beta * u . v_k + gamma * rep_k   (10 shown items),  z_0 = c0 + c1 * chat_u
  v_k  = R25 vectors as stored (candidate side; row norm = per-item sharpness, as mg_r8_eval),  u = unit mean of the user's
  history click vectors with h_ts < CUT (form (a)),  rep_k = candidate in that history,  chat_u = logit(shrunk user no-click rate < CUT).
Val events = each user's first event in [CUT, CUT + 3 days) (the R6 harness set), history < CUT.
Per event: excess_e = NLL_obs - E_model[NLL] (= -log p_obs - entropy(p)); its mean is 0 if the likelihood were right.
Per row: obs - exp click share. Slices ranked by total excess (event slices) and by |sum(obs - exp)| (row slices).
  CUT=1737676800 VFILE=<R25 file> python box/box4_r53_anatomy.py
"""
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)
CUT = int(os.environ.get('CUT', 1737676800)); DAY = 86400; END = CUT + 3 * DAY; NI = 50000; NU = 54456
V = np.load(os.environ['VFILE']).astype(np.float64); Vu = unit(V)
T = np.load(os.environ.get('DATA', 'data') + '/train.npz')
r_ev, r_item, r_click, eu, ets = T['r_ev'], T['r_item'], T['r_click'], T['e_user'].astype(np.int64), T['e_ts']
o = np.argsort(r_ev, kind='stable'); C = r_item[o].reshape(-1, 10).astype(np.int64); Y = r_click[o].reshape(-1, 10).astype(bool)
ho, hi, hts = T['h_off'], T['h_item'].astype(np.int64), T['h_ts']
def hist_items(e):
    a, b = ho[e], ho[e + 1]; m = hts[a:b] < CUT; return hi[a:b][m], hts[a:b][m]
# user directions from the history of the user's LAST event before... form (a): all click cells < CUT (logged + history), as Rocchio
hu = np.repeat(eu, np.diff(ho)); hev = np.repeat(np.arange(len(ets)), np.diff(ho)); hkey = np.unique(hev.astype(np.int64) * NI + hi)
def build(cut):  # users (form (a)), click cells and shrunk no-click logit from everything strictly before cut
    pr = np.flatnonzero(ets < cut); k = hts < cut
    cl = np.unique(np.r_[hu[k] * NI + hi[k], np.repeat(eu[pr], 10)[Y[pr].ravel()] * NI + C[pr][Y[pr]]])
    Uc = np.zeros((NU, 8)); np.add.at(Uc, cl // NI, Vu[cl % NI]); n_ = np.bincount(cl // NI, minlength=NU)
    nn = np.bincount(eu[pr], minlength=NU).astype(float); kk = np.bincount(eu[pr], weights=~Y[pr].any(1), minlength=NU)
    r0 = kk.sum() / nn.sum(); rt = (kk + 5 * r0) / (nn + 5)
    return unit(Uc), n_, np.log(rt / (1 - rt)), pr, cl, k
def first_events(a, b):
    w = np.flatnonzero((ets >= a) & (ets < b)); w = w[np.argsort(ets[w], kind='stable')]; _, f = np.unique(eu[w], return_index=True); return np.sort(w[f])
def rep_of(evs):  # candidate in the event's own history (history entries are before the event)
    return np.isin(evs[:, None].astype(np.int64) * NI + C[evs], hkey).astype(np.float64)
def feats(evs, Uc, chc):
    return np.einsum('nd,nkd->nk', Uc[eu[evs]], V[C[evs]]), rep_of(evs), chc[eu[evs]]
# HELD-OUT parameter fit (as the harness): day-before frame, users from cells < CUT - 1 day, first events in [CUT - 1 day, CUT)
U3, _, ch3, _, _, _ = build(CUT - DAY); tr = first_events(CUT - DAY, CUT)
F, R, ch = feats(tr, U3, ch3); Yo = np.c_[Y[tr], ~Y[tr].any(1)].astype(float)
def nll(th):
    z = np.c_[th[0] * F + th[1] * R, th[2] + th[3] * ch]; m = z.max(1, keepdims=True)
    return -((z - m - np.log(np.exp(z - m).sum(1, keepdims=True))) * Yo).sum(1).mean()
th = minimize(nll, np.array([3.0, 0.3, 1.0, 1.0]), method='L-BFGS-B').x
log(f'HELD-OUT fit on {len(tr):,} day-before first events: beta {th[0]:.3f} gamma {th[1]:.3f} c0 {th[2]:.3f} c1 {th[3]:.3f}')
U, nU, chat, pre, cells, hk = build(CUT)
# val events: first per user in [CUT, END)
val = first_events(CUT, END)
F, R, ch = feats(val, U, chat); z = np.c_[th[0] * F + th[1] * R, th[2] + th[3] * ch]; z -= z.max(1, keepdims=True)
P = np.exp(z); P /= P.sum(1, keepdims=True); Yo = np.c_[Y[val], ~Y[val].any(1)].astype(float)
nll_e = -(np.log(P + 1e-12) * Yo).sum(1); ent = -(P * np.log(P + 1e-12)).sum(1); exc = nll_e - ent
log(f'val events {len(val):,}: mean NLL {nll_e.mean():.5f}, model entropy {ent.mean():.5f}, mean excess {exc.mean():+.5f} '
    f'(has-click obs {1 - Yo[:, 10].mean():.4f} vs exp {1 - P[:, 10].mean():.4f})')
# ---- slices
imp_pre = np.bincount(C[pre].ravel(), minlength=NI); clk_pre = np.bincount(C[pre][Y[pre]], minlength=NI)
first_click_day = np.full(NI, 99); np.minimum.at(first_click_day, cells % NI, 0)
nev_u = np.bincount(eu[pre], minlength=NU)
# user drift: early vs late half of the user's click cells by time (history entries < CUT have timestamps)
cu_, ci_, ct_ = hu[hk], hi[hk], hts[hk]; od = np.lexsort((ct_, cu_)); cu_, ci_ = cu_[od], ci_[od]
st = np.r_[0, np.flatnonzero(cu_[1:] != cu_[:-1]) + 1]; cnt = np.diff(np.r_[st, len(cu_)])
drift = np.full(NU, np.nan)
for s, c in zip(st, cnt):
    if c >= 6:
        a = unit(Vu[ci_[s:s + c // 2]].sum(0)); b = unit(Vu[ci_[s + c // 2:s + c]].sum(0)); drift[cu_[s]] = float(a @ b)
nrep_ev = R.sum(1); pc = np.einsum('nkd,njd->nkj', Vu[C[val]], Vu[C[val]]); mpc = (pc.sum((1, 2)) - 10) / 90
ev_df = pd.DataFrame({'excess': exc, 'nll': nll_e,
    'user_activity': pd.cut(nev_u[eu[val]], [-1, 0, 2, 5, 10, 20, 50, 1e9]).astype(str),
    'user_drift': pd.cut(drift[eu[val]], [-1.01, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]).astype(str),
    'n_repeats_in_slate': np.minimum(nrep_ev, 3).astype(int).astype(str),
    'slate_mean_pair_cos': pd.qcut(mpc, 5, duplicates='drop').astype(str),
    'time_bucket': T['e_tb'][val].astype(str), 'day': ((ets[val] - CUT) // DAY).astype(str),
    'c_u_decile': pd.qcut(ch, 10, duplicates='drop').astype(str),
    'history_len': pd.cut(nU[eu[val]], [-1, 0, 3, 8, 15, 30, 1e9]).astype(str)})
ev_df['noclick_obs'] = Yo[:, 10]; ev_df['noclick_exp'] = P[:, 10]
print('\n=== EVENT SLICES (excess = obs NLL - model entropy; tot = sum over events; share of all |excess|) ===')
tot_all = np.abs(exc).sum(); rows = []
for col in ['user_activity', 'history_len', 'user_drift', 'n_repeats_in_slate', 'slate_mean_pair_cos', 'time_bucket', 'day', 'c_u_decile']:
    g = ev_df.groupby(col)
    t = pd.DataFrame({'n': g.size(), 'mean_exc': g['excess'].mean(), 'tot_exc': g['excess'].sum(),
                      'noclick_obs': g['noclick_obs'].mean(), 'noclick_exp': g['noclick_exp'].mean()})
    print(f'-- {col}: spread of mean excess {t.mean_exc.max() - t.mean_exc.min():.4f}'); print(t.round(4).to_string())
    rows.append((col, float((t.tot_exc - t.n * exc.mean()).abs().sum())))
print('\nRANK (event slices) by sum |tot_exc - n * overall mean| (excess the slice explains beyond the global offset):')
for col, v in sorted(rows, key=lambda r: -r[1]): print(f'  {col:22s} {v:9.1f}')
# row slices: obs - exp click share
it = C[val].ravel(); y = Y[val].ravel().astype(float); p = P[:, :10].ravel(); rep = R.ravel()
row_df = pd.DataFrame({'resid': y - p, 'y': y, 'p': p, 'pop_decile': pd.qcut(imp_pre[it] + 1e-6 * it, 10, labels=False),
                       'item_clicks': pd.cut(clk_pre[it], [-1, 0, 2, 5, 10, 20, 50, 1e9]).astype(str), 'repeat': rep.astype(int),
                       'item_norm': pd.qcut(np.linalg.norm(V[it], axis=1), 5, duplicates='drop').astype(str),
                       'rank_in_slate': (-z[:, :10]).argsort(1).argsort(1).ravel()})
print('\n=== ROW SLICES (obs - exp click share; ratio = obs / exp) ===')
rrows = []
for col in ['pop_decile', 'item_clicks', 'repeat', 'item_norm', 'rank_in_slate']:
    g = row_df.groupby(col); t = pd.DataFrame({'n': g.size(), 'obs': g['y'].mean(), 'exp': g['p'].mean(), 'resid_sum': g['resid'].sum()})
    t['ratio'] = t.obs / t.exp; print(f'-- {col}'); print(t.round(4).to_string()); rrows.append((col, float(t.resid_sum.abs().sum())))
print('\nRANK (row slices) by sum |obs - exp| clicks:')
for col, v in sorted(rrows, key=lambda r: -r[1]): print(f'  {col:16s} {v:9.1f}')
log('R53 step 1 done')
# ---------------- step 2b: the missing terms as SCALARS on point users (what the nets would use), fitted held-out ----------------
# z_k = beta * exp(t1 * lu + t2 * dd) * u.v_k + gamma * rep_k + b * li_k,  z_0 = c0 + c1 * chat_u
#   lu = log1p(user events < cut) - log1p(5); dd = 1 - drift (0 where unmeasured, plus a flag term t3); li = log1p(item clicks < cut) - 1.5
# Fitted on the day-before frame (cut = CUT - 1 day), scored on day-4 val; arms nested.
def side(cut, evs, Uc, chc):
    pr = np.flatnonzero(ets < cut); k = hts < cut
    nu_ = np.bincount(eu[pr], minlength=NU); ic = np.bincount(C[pr][Y[pr]], minlength=NI)
    cu2, ci2, ct2 = hu[k], hi[k], hts[k]; od2 = np.lexsort((ct2, cu2)); cu2, ci2 = cu2[od2], ci2[od2]
    st2 = np.r_[0, np.flatnonzero(cu2[1:] != cu2[:-1]) + 1]; cn2 = np.diff(np.r_[st2, len(cu2)]); dr2 = np.full(NU, np.nan)
    for s_, c_ in zip(st2, cn2):
        if c_ >= 6: dr2[cu2[s_]] = float(unit(Vu[ci2[s_:s_ + c_ // 2]].sum(0)) @ unit(Vu[ci2[s_ + c_ // 2:s_ + c_]].sum(0)))
    F_, R_, ch_ = feats(evs, Uc, chc); d_ = dr2[eu[evs]]
    return dict(F=F_, R=R_, ch=ch_, lu=np.log1p(nu_[eu[evs]]) - np.log1p(5), dd=np.nan_to_num(1 - d_), nd=np.isnan(d_).astype(float),
                li=np.log1p(ic[C[evs]]) - 1.5, Yo=np.c_[Y[evs], ~Y[evs].any(1)].astype(float))
def nll2(th, d, arm):
    t1, t2, t3, b = (th[4] if 'T' in arm else 0), (th[5] if 'D' in arm else 0), (th[6] if 'D' in arm else 0), (th[7] if 'B' in arm else 0)
    sc = th[0] * np.exp(t1 * d['lu'] + t2 * d['dd'] + t3 * d['nd'])
    z = np.c_[sc[:, None] * d['F'] + th[1] * d['R'] + b * d['li'], th[2] + th[3] * d['ch']]; m = z.max(1, keepdims=True)
    return -((z - m - np.log(np.exp(z - m).sum(1, keepdims=True))) * d['Yo']).sum(1)
dtr = side(CUT - DAY, tr, U3, ch3); dva = side(CUT, val, U, chat); base_va = None
print('\n=== STEP 2b: scalar terms on point users, fitted on the day-before frame, day-4 val NLL (d vs base 4-param) ===')
for arm in ('base', 'T', 'B', 'TB', 'TDB'):
    x0 = np.r_[th, np.zeros(4)]; mask = np.r_[np.ones(4), [('T' in arm), ('D' in arm), ('D' in arm), ('B' in arm)]].astype(bool)
    f = lambda xx: nll2(np.where(mask, np.r_[xx, np.zeros(8)][np.cumsum(mask) - 1], 0), dtr, arm).mean()
    xs = minimize(f, x0[mask], method='L-BFGS-B').x; full = np.zeros(8); full[mask] = xs
    nv = nll2(full, dva, arm); base_va = nv if base_va is None else base_va
    print(f'  {arm:5s} val NLL {nv.mean():.5f} d {(nv - base_va).mean():+.5f} (SE {(nv - base_va).std() / np.sqrt(len(nv)):.5f}) | '
          f'beta {full[0]:.3f} gamma {full[1]:+.3f} c0 {full[2]:.3f} c1 {full[3]:.3f} t1(log1p n_u) {full[4]:+.4f} '
          f't2(1-drift) {full[5]:+.4f} t3(no-drift) {full[6]:+.4f} b(log1p clicks_i) {full[7]:+.4f}')
log('step 2b done')
