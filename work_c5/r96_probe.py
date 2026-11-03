# R96 probe: repeats beyond the visible 20-click history window. For pool val rows (day-4 first events):
#   vis  = candidate in the event's own visible history (last <= 20 clicks)
#   old  = candidate in the user's KNOWN click set < C4 (all histories of earlier events + slate clicks) but NOT visible
# Then CTR by category, and how many users have a truncated (20-long) visible history.
import numpy as np
C4, NI = 1737676800, 50000
T = np.load('data/train.npz'); Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); vri = Z['va_rowidx']; y = Z['y_va'].astype(bool)
r_ev, r_user, r_item, r_click = T['r_ev'], T['r_user'].astype(np.int64), T['r_item'].astype(np.int64), T['r_click']
e_ts, e_user, h_off, h_item, h_ts = T['e_ts'], T['e_user'].astype(np.int64), T['h_off'], T['h_item'].astype(np.int64), T['h_ts']
ev = r_ev[vri]; vu = r_user[vri]; vi = r_item[vri]
hl = np.diff(h_off)
# visible history set per val event
vis_key = np.concatenate([e * 0 + (e_user[e] * NI + h_item[h_off[e]:h_off[e + 1]]) for e in np.unique(ev)])
vis = np.isin(vu * NI + vi, vis_key)
# known clicks < C4: all history entries with h_ts < C4 (any event) + slate clicks of events < C4
hu = np.repeat(e_user, hl); ok = h_ts < C4; pre = (e_ts[r_ev] < C4) & (r_click == 1)
known = np.union1d(np.unique(hu[ok] * NI + h_item[ok]), np.unique(r_user[pre] * NI + r_item[pre]))
kn = np.isin(vu * NI + vi, known)
old = kn & ~vis
trunc = hl[ev] >= 20
for nm, m in (('visible repeat', vis), ('older known click, not visible', old), ('never clicked (known)', ~kn)):
    print(f'{nm:34s} rows {m.sum():8,d} ({m.mean():.4f}) CTR {y[m].mean():.4f}')
print(f'val events with a full 20-click window: {trunc[::10].mean():.4f}; old-but-not-visible rows among them: {(old & trunc).sum():,}')
print(f'old-not-visible rows in events with < 20 visible (impossible unless history cut at C4): {(old & ~trunc).sum():,}')
