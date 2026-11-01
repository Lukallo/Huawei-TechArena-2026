"""Fresh-eyes diag 1 (Fable): data-integrity probes. Read-only on data/*.npz.
1. within-event file-order position vs click (position leak?)
2. duplicate items inside a slate
3. orphan history clicks (history entries in the train window with no matching train click)
4. eval histories reaching past the cutoff
5. same-user same-minute events
"""
import numpy as np

T0 = 1737331200   # 2025-01-20 00:00 UTC
CUT = 1737936000  # 2025-01-27 00:00 UTC
tr = np.load("data/train.npz")
ev = np.load("data/eval.npz")
r_ev = tr["r_ev"]; r_item = tr["r_item"]; y = tr["r_click"].astype(np.int8)
nE = tr["e_user"].shape[0]
print("train events", nE, "rows", r_ev.shape[0])

# 1. contiguity + position
contig = (np.diff(r_ev) != 0).sum() + 1
print("event runs in file order:", contig, "(== nE means contiguous)")
start = np.r_[0, np.flatnonzero(np.diff(r_ev) != 0) + 1]
runlen = np.diff(np.r_[start, r_ev.shape[0]])
print("run lengths:", np.unique(runlen, return_counts=True))
pos = np.arange(r_ev.shape[0]) - np.repeat(start, runlen)
for p in range(10):
    m = pos == p
    print(f"  pos {p}: ctr {y[m].mean():.5f}  n {m.sum()}")
# is event index order (time) related to file order?
print("events sorted in file order by time index:", (np.diff(r_ev[start]) > 0).mean())

# 2. duplicates within slate
key = r_ev.astype(np.int64) * 100000 + r_item
u, c = np.unique(key, return_counts=True)
print("dup (event,item) pairs:", (c > 1).sum())

# 3. orphan history clicks
e_user = tr["e_user"]; e_ts = tr["e_ts"]; h_off = tr["h_off"]; h_item = tr["h_item"]; h_ts = tr["h_ts"]
clicked_rows = np.flatnonzero(y == 1)
ck = set(zip(e_user[r_ev[clicked_rows]].tolist(), e_ts[r_ev[clicked_rows]].tolist(), r_item[clicked_rows].tolist()))
# use last event per user: its history = latest 20 clicks before it
last = {}
for e in range(nE):
    last[e_user[e]] = e
hist_user = np.repeat(e_user, np.diff(h_off))
inwin = h_ts >= T0
print("history entries total", h_ts.size, "in train window", inwin.sum())
# check uniqueness: sample over all entries in window
idx = np.flatnonzero(inwin)
orph = 0
for k in idx[:: max(1, idx.size // 400000)]:
    if (int(hist_user[k]), int(h_ts[k]), int(h_item[k])) not in ck:
        orph += 1
print("orphans in sampled window entries:", orph, "of", idx[:: max(1, idx.size // 400000)].size)
# does each train event's history end strictly before e_ts?
lastts = np.where(np.diff(h_off) > 0, h_ts[np.maximum(h_off[1:] - 1, 0)], -1)
print("events with history ts >= event ts:", (lastts >= e_ts).sum())

# 4. eval histories
eh_off = ev["h_off"]; eh_ts = ev["h_ts"]; ee_ts = ev["e_ts"]
print("eval events", ee_ts.size, "min ts", ee_ts.min() - CUT, "s after cut; hist ts >= CUT:", (eh_ts >= CUT).sum())
eh_user = np.repeat(ev["e_user"], np.diff(eh_off))
ein = eh_ts >= T0
idx = np.flatnonzero(ein)
orph = 0
for k in idx:
    if (int(eh_user[k]), int(eh_ts[k]), int(ev["h_item"][k])) not in ck:
        orph += 1
print("eval-history train-window entries:", idx.size, "orphans:", orph)

# 5. same-user same-minute events
k2 = e_user.astype(np.int64) * 10**10 + e_ts
u2, c2 = np.unique(k2, return_counts=True)
print("same user same ts event groups:", (c2 > 1).sum(), "max", c2.max())
