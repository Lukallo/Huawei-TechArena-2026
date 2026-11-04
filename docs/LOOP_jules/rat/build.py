import sys, time, numpy as np
from sklearn.cluster import KMeans
t0 = time.time(); say = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
T0, DAY, NU, NI, G = 1737331200, 86400, 54456, 50000, 64
Tz = np.load('/home/user/cdev/data/train.npz'); T = {k: Tz[k] for k in ('r_ev', 'r_user', 'r_item', 'r_click', 'e_ts', 'e_user', 'h_off', 'h_item', 'h_ts')}
dm = lambda v: (v.reshape(-1, 10) - v.reshape(-1, 10).mean(1, keepdims=True)).ravel(); std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32); lg = lambda p: np.log(p / (1 - p))
side = sys.argv[1]; cut = T0 + {'va': 4, 'd6': 6, 'ev': 7}[side] * DAY
V = np.load('/home/user/work/in/wolfin_joint_b14_c4.npz' if side != 'ev' else '/home/user/work/in/wolfin_joint_ev_b14_c7.npz')['V'].astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True).clip(1e-12)
grp = KMeans(G, n_init=3, random_state=0).fit_predict(V)
ho = T['h_off']; L = np.diff(ho); last_ev = np.where(L > 0, T['h_item'][np.maximum(ho[1:] - 1, 0)], -1).astype(np.int64)   # last history click per train event
pre = T['e_ts'][T['r_ev']] < cut; ev = T['r_ev'][pre]; j = last_ev[ev]; ok = j >= 0
ru, ri_, ry, rj = T['r_user'][pre][ok].astype(np.int64), T['r_item'][pre][ok].astype(np.int64), T['r_click'][pre][ok].astype(np.float64), j[ok]
def counts(k):
    u_, inv = np.unique(k, return_inverse=True); return u_, np.bincount(inv), np.bincount(inv, ry)
k1, n1, c1 = counts(rj * NI + ri_); ku1, nu1, cu1 = counts((ru * NI + rj) * NI + ri_)
k2, n2, c2 = counts(grp[rj] * G + grp[ri_]); ku2, nu2, cu2 = counts((ru * G + grp[rj]) * G + grp[ri_])
def look(keys, vals, q):
    p = np.minimum(np.searchsorted(keys, q), len(keys) - 1); return np.where(keys[p] == q, vals[p], 0.0)
imp = np.bincount(T['r_item'][pre], minlength=NI).astype(float); clk = np.bincount(T['r_item'][pre], weights=T['r_click'][pre], minlength=NI)
p_i = (clk + 1) / (imp + 8); p_g = (np.bincount(grp, weights=clk, minlength=G) + 1) / (np.bincount(grp, weights=imp, minlength=G) + 8)
# transitions j -> i in histories < cut (tr_last proxy)
hm = T['h_ts'] < cut; hev = np.repeat(np.arange(len(L)), L); hi = T['h_item'].astype(np.int64)
cons = (hev[1:] == hev[:-1]) & hm[1:] & hm[:-1]; ktr, ntr = np.unique(hi[:-1][cons] * NI + hi[1:][cons], return_counts=True)
if side == 'va': R = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; su, si = T['r_user'][R].astype(np.int64), T['r_item'][R].astype(np.int64); sj = np.repeat(last_ev[T['r_ev'][R][::10]], 10)
elif side == 'd6': R = np.load('/home/user/work/d6/magpie_d6_rows.npy'); su, si = T['r_user'][R].astype(np.int64), T['r_item'][R].astype(np.int64)
else: Ez = np.load('/home/user/cdev/data/eval.npz'); E = {k: Ez[k] for k in Ez.files}; su, si = E['r_user'].astype(np.int64), E['r_item'].astype(np.int64)
if side == 'd6':   # d6 event histories are not cut at C6: last history click strictly before C6
    evs = T['r_ev'][R][::10]; sj0 = np.full(len(evs), -1)
    for k, e in enumerate(evs):
        h = T['h_item'][ho[e]:ho[e + 1]][T['h_ts'][ho[e]:ho[e + 1]] < cut]
        if len(h): sj0[k] = h[-1]
    sj = np.repeat(sj0, 10)
if side == 'ev':
    eo = E['h_off']; Le = np.diff(eo); sj = np.repeat(np.where(Le > 0, E['h_item'][np.maximum(eo[1:] - 1, 0)], -1), 10).astype(np.int64)
has = sj >= 0; sjj = np.where(has, sj, 0)
n = look(k1, n1, sjj * NI + si) - look(ku1, nu1, (su * NI + sjj) * NI + si); c = look(k1, c1, sjj * NI + si) - look(ku1, cu1, (su * NI + sjj) * NI + si)
lift1 = lg((c + 20 * p_i[si]) / (n + 20)) - lg(p_i[si])
gq = grp[sjj] * G + grp[si]; n2_ = look(k2, n2, gq) - look(ku2, nu2, (su * G + grp[sjj]) * G + grp[si]); c2_ = look(k2, c2, gq) - look(ku2, cu2, (su * G + grp[sjj]) * G + grp[si])
lift2 = lg((c2_ + 20 * p_g[grp[si]]) / (n2_ + 20)) - lg(p_g[grp[si]])
col = np.where(has, lift1 + lift2, 0.0); tr = np.where(has, np.log1p(look(ktr, ntr.astype(float), sjj * NI + si)), 0.0)
f, x = dm(col), dm(tr); beta = (f @ x) / max(x @ x, 1e-12); fr = f - beta * x
np.save(f'/home/user/work/rat/rat_{side}.npy', std(fr)); np.save(f'/home/user/work/rat/ratraw_{side}.npy', std(f))
say(side, 'rows', len(su), '| has last click', round(float(has.mean()), 3), '| beta on tr proxy', round(beta, 3), 'corr(raw, tr)', np.corrcoef(f, x)[0, 1].round(3), '| mean n (item-level, nonzero share)', round(float((n > 0).mean()), 3))
