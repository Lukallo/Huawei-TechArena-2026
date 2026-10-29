#!/usr/bin/env python3
"""Round 4, diagnostic D2: which visible-history items does the generator re-show?

For each labelled event in [day 4, day 7) and each distinct item in its visible history, shown = 1 if that item is
one of the 10 candidates. Under a "uniform over the history list" rule P(shown) depends only on how many times the
item appears in the list. If the generator re-shows by (true) taste, P(shown) rises with the user's leave-one-out
taste cosine to the item, measured with the day-4 sphere vectors (fitted before these events).

  python r4_reshow_select.py
"""
import numpy as np

T0, DAY = 1737331200, 86400
T = np.load("data/train.npz")
V = np.load(f"data/sphfit_c{T0 + 4 * DAY}_k20_prod.npy").astype(np.float64)
e_ts, e_user, off = T["e_ts"], T["e_user"], T["h_off"]
h_item, h_ts = T["h_item"], T["h_ts"]
r_ev, r_item = T["r_ev"], T["r_item"]
ev = np.nonzero((e_ts >= T0 + 4 * DAY) & (e_ts < T0 + 7 * DAY))[0]
rng = np.random.default_rng(0)
ev = np.sort(rng.choice(ev, 120_000, replace=False))
# slate items per event (rows are grouped per event in file order)
st = np.r_[0, np.nonzero(np.diff(r_ev))[0] + 1]
slate_of = np.empty((len(e_ts), 10), np.int64)
slate_of[r_ev[st]] = r_item[st[:, None] + np.arange(10)]

rows = []
for e in ev:
    hi = h_item[off[e]:off[e + 1]]
    if len(hi) < 2:
        continue
    items, cnt = np.unique(hi, return_counts=True)
    # recency: position (0 = newest) of the latest occurrence
    last_pos = np.array([len(hi) - 1 - np.max(np.nonzero(hi == it)[0]) for it in items])
    S = V[hi].sum(0)
    loo = S[None, :] - cnt[:, None] * V[items]
    nrm = np.linalg.norm(loo, axis=1) + 1e-9
    cos = (loo * V[items]).sum(1) / nrm
    shown = np.isin(items, slate_of[e])
    for k in range(len(items)):
        rows.append((cos[k], cnt[k], last_pos[k], len(hi), shown[k]))
A = np.array(rows, dtype=np.float64)
cos, cnt, pos, hl, sh = A.T
print(f"history-item rows {len(A):,}; P(shown) {sh.mean():.5f}")
print("P(shown) by history count:", {int(c): round(sh[cnt == c].mean(), 5) for c in (1, 2, 3)})
m1 = cnt == 1
print("P(shown | count 1) by recency position (0 = newest):")
for lo, hi_ in ((0, 1), (1, 3), (3, 6), (6, 10), (10, 15), (15, 20)):
    m = m1 & (pos >= lo) & (pos < hi_)
    print(f"   pos [{lo},{hi_}): n {m.sum():7,d}  {sh[m].mean():.5f}")
q = np.quantile(cos[m1], np.linspace(0, 1, 6))
print("P(shown | count 1) by LOO taste-cos quintile:")
for k in range(5):
    m = m1 & (cos >= q[k]) & (cos <= q[k + 1])
    print(f"   cos [{q[k]:+.2f},{q[k + 1]:+.2f}]: n {m.sum():7,d}  {sh[m].mean():.5f}")
print("P(shown | count 1) by history length:")
for lo, hi_ in ((2, 6), (6, 11), (11, 16), (16, 20), (20, 21)):
    m = m1 & (hl >= lo) & (hl < hi_)
    print(f"   len [{lo},{hi_}): n {m.sum():7,d}  {sh[m].mean():.5f}  x len {sh[m].mean() * hl[m].mean():.4f}")
