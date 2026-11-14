"""Brute-force check of uxi_dclk / uxi_top: (1) GBDT-training path (hb as built in OfferModel.fit, as-of the row's
event) on 400 random training-window rows of split A; (2) serving path (training-period histories -> m._hb) at t = cut.
Brute force works on the raw fit events: user events = the user's fit events (by ts), clicks = clicked rows."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import laneU as U
offer, R = U.offer, U.R
rows, *_ = R.load(sys.argv[1]); cut, _ = U.L.cut_of(rows, "A")
tr = rows.subset_events(np.flatnonzero(rows.ev_ts < cut))
cu, ci, ct = offer.click_log(tr); negs = offer.neg_log(tr)
clk = (cu, ci, ct, np.full(len(cu), offer.PLAY, np.int64))

def brute(u, t, items):
    evt = np.sort(tr.ev_ts[tr.ev_user == u]); evt = evt[evt < t]
    m = (cu == u) & (ct < t); ii, tt = ci[m], ct[m]
    cnt = {i: (ii == i).sum() for i in np.unique(ii)}; mx = max(cnt.values()) if cnt else 0
    d = [sum(0.95 ** ((evt > c) & (evt < t)).sum() for c in tt[ii == i]) for i in items]
    tp = [float(cnt.get(i, 0) > 0 and cnt.get(i, 0) == mx) for i in items]
    return np.array(d), np.array(tp)

rng = np.random.default_rng(1)
t_lo = cut - 3 * 86400                                   # GBDT rows window (standard regime)
evs = rng.choice(np.flatnonzero(tr.ev_ts >= t_lo), 400, replace=False)
hb = offer.HistBatch.from_logs(clk, negs, tr.ev_user[evs], tr.ev_ts[evs])
err = 0; nz = 0; tops = 0; dupmiss = 0
for j, e in enumerate(evs):
    items = tr.item[tr.event == e]
    d, tp = U.uxi_feats(hb.take([j]), items[None, :])
    bd, bt = brute(tr.ev_user[e], tr.ev_ts[e], items)
    err = max(err, np.abs(d[0] - bd).max(), np.abs(tp[0] - bt).max()); nz += (bd > 0).sum(); tops += bt.sum()
print(f"training path: 400 events, max abs err {err:.2e}; cells with dclk>0 {nz}, top=1 {int(tops)}")
# serving path: training-period histories, now = cut
users = rng.choice(np.unique(tr.ev_user), 300, replace=False)
hs = offer.histories_from_logs(clk, negs, users, np.full(len(users), cut))
m = U.UxI(new_feats=["uxi_dclk", "uxi_top"], lib="lgb", device="cpu"); m.n_items = rows.n_items
hb2 = m._hb(hs); err2 = 0
for j, u in enumerate(users):
    items = np.unique(ci[cu == u])[:8]
    if len(items) == 0: continue
    d, tp = U.uxi_feats(hb2.take([j]), items[None, :]); bd, bt = brute(u, cut, items)
    e2 = max(np.abs(d[0] - bd).max(), np.abs(tp[0] - bt).max()); err2 = max(err2, e2)
    ku = tr.ev_user[tr.ev_user == u].astype(np.int64) * 10**10 + tr.ev_ts[tr.ev_user == u]
    if e2 > 1e-5: print(f"  user {u}: err {e2:.3g}, user has duplicated-ts events: {len(ku) != len(np.unique(ku))}")
print(f"serving path: 300 users, max abs err {err2:.2e}")
k = tr.ev_user.astype(np.int64) * 10**10 + tr.ev_ts
print(f"fit events sharing (user, ts) with another event: {len(k) - len(np.unique(k))} (counted as one event by the feature)")
