"""Brute-force check of ItemPlus as-of features on random (item, t) queries (split A training rows)."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import laneA_item as L
rows, *_ = L.R.load(sys.argv[1]); cut, _ = L.cut_of(rows, "A")
tr = rows.subset_events(np.flatnonzero(rows.ev_ts < cut))
m = L.ItemPlus(new_feats=["item_dctr", "item_addx"], lib="lgb", device="cpu"); m._prep(tr, cut)
lab = tr.clicked >= 0; it = tr.item[lab]; ts = tr.ev_ts[tr.event[lab]]; y = tr.clicked[lab].astype(float)
k = np.minimum(L.event_index(tr)[tr.event[lab]], 30); pk = m._P["pk"]
rng = np.random.default_rng(1); q = rng.choice(len(it), 300, replace=False)
qi, qt = it[q], ts[q]
v = m._new_vals(qi, qt); err = 0
for j in range(len(q)):
    b = ts < qt[j]; w = np.exp(-(qt[j] - ts[b]) / L.TAU); gd = (w * y[b]).sum() / w.sum()
    s = b & (it == qi[j]); ws = np.exp(-(qt[j] - ts[s]) / L.TAU)
    d = ((ws * y[s]).sum() + 20 * gd) / (ws.sum() + 20); a = (y[s] - pk[k[s]]).sum() / (s.sum() + 20)
    err = max(err, abs(d - v["item_dctr"][j]), abs(a - v["item_addx"][j]))
print("max abs err", err)
# event index check: brute force for 3 users
for u in rng.choice(np.unique(tr.ev_user), 3):
    e = np.flatnonzero(tr.ev_user == u); o = e[np.lexsort((e, tr.ev_ts[e]))]
    assert (L.event_index(tr)[o] == np.arange(len(o))).all()
print("event index ok")
