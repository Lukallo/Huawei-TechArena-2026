# R173 (magpie, root-cause): size of the EVAL-ONLY evidence branch in fm_f24_ev / mg_r101_f24pp_ev / jules_cl ev:
# ke = eval-visible history clicks (h_ts < own e_ts) keyed (user, item, minute), minus exact matches with train slate clicks (kl)
# and minus train warm-up keys (k). How many are added, and how many of them are the SAME click as a train slate click whose
# event timestamp differs from the history timestamp (double counting)? Also: is the ts-key mismatch present on the val side?
import numpy as np
T0, DAY, NI = 1737331200, 86400, 50000; C7 = T0 + 7 * DAY
T = np.load('data/train.npz'); E = np.load('data/eval.npz')
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique(key(hu[m], T['h_item'][m], T['h_ts'][m]))
xu = np.repeat(E['e_user'].astype(np.int64), np.diff(E['h_off'])); xts = np.repeat(E['e_ts'], np.diff(E['h_off'])); mm = E['h_ts'] < xts
ke = np.unique(key(xu[mm], E['h_item'][mm], E['h_ts'][mm]))
c1 = T['r_click'] == 1; cu = T['r_user'][c1].astype(np.int64); ci = T['r_item'][c1]; cts = T['e_ts'][T['r_ev'][c1]]
kl = np.unique(key(cu, ci, cts))
add = np.setdiff1d(ke, np.union1d(k, kl)); au = add // (NI * (1 << 22)); ai = (add // (1 << 22)) % NI; at = (add % (1 << 22)) * 60 + T0 - 30 * DAY
print(f'eval-visible history keys {len(ke):,}; in train warm-up set {np.isin(ke, k).sum():,}; exact match to train slate clicks {np.isin(ke, kl).sum():,}; ADDED {len(add):,}')
print(f'added keys by ts: < T0 {(at < T0).sum():,}, [T0, C7) {((at >= T0) & (at < C7)).sum():,}, >= C7 {(at >= C7).sum():,}')
# same (user, item) clicked in a train slate within +-1 day of the added key's ts -> likely the same click with a ts mismatch
ui_train = cu * NI + ci; o = np.argsort(ui_train); s_ui = ui_train[o]; s_ts = cts[o]
ui_add = au * NI + ai; lo = np.searchsorted(s_ui, ui_add, 'left'); hi = np.searchsorted(s_ui, ui_add, 'right')
near = np.zeros(len(add), bool); dmin = np.full(len(add), np.inf)
for j in np.flatnonzero(hi > lo):
    d = np.abs(s_ts[lo[j]:hi[j]] - at[j]).min(); dmin[j] = d; near[j] = d <= DAY
print(f'added keys whose (user, item) has a train slate click within 1 day (likely the same click, ts mismatch): {near.sum():,} ({near.mean():.3f}); median |dt| {np.median(dmin[near]) if near.any() else float("nan"):.0f} s')
pe = T['e_ts'] < C7; nev = np.bincount(T['e_user'][pe], minlength=54456); nk = np.bincount(k // (NI * (1 << 22)), minlength=54456); na = np.bincount(au, minlength=54456)
ue = np.unique(E['e_user']); print(f'eval users: mean evidence events<C7 {nev[ue].mean():.1f}, warm-up keys {nk[ue].mean():.1f}, ADDED eval-branch keys {na[ue].mean():.2f} ({(na[ue] > 0).mean():.3f} of users)')
