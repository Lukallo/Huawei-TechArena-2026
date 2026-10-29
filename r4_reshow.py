#!/usr/bin/env python3
"""Round 4, diagnostic D1: where do re-shown items come from, and does the repeat bonus follow them?

For every train slate candidate, classify it against the user's click log BEFORE the event:
  vis  : in the event's own visible history (last <= 20 clicks)
  old  : clicked before (in the rebuilt full log) but no longer in the visible last-20 window
  new  : never clicked before (as far as the log shows)
Then per class: share of candidates, re-show rate per distinct clicked item, and click rate.
Also: is the rare-item share of "new" candidates higher for users whose first visible history is capped at 20
(i.e. who have hidden, unobservable warm-up clicks)? Excess rare items = hidden re-shows.

  python r4_reshow.py
"""
import numpy as np

import pipeline as P

T, NI, NU = P.T, P.NI, P.NU
ev_u = T["e_user"].astype(np.int64); ev_ts = T["e_ts"]
r_u = T["r_user"].astype(np.int64); r_i = T["r_item"].astype(np.int64); r_ev = T["r_ev"]; y = T["r_click"]
r_ts = T["r_ts"]

# visible history keys per event
hk = (ev_u[T["h_ev"]] * NI + T["h_item"]) * 1_000_000 + T["h_ev"]   # (pair, event) membership
rk = (r_u * NI + r_i) * 1_000_000 + r_ev
in_vis = np.isin(rk, hk)

# full log: first and all click times per pair; was the pair clicked strictly before the event?
lk = P.L_u.astype(np.int64) * NI + P.L_i
o = np.lexsort((P.L_ts, lk)); lk_s, lts_s = lk[o], P.L_ts[o]
pair = r_u * NI + r_i
pos = np.searchsorted(lk_s, pair, side="left")
pos_end = np.searchsorted(lk_s, pair, side="right")
first_ts = np.where(pos < pos_end, lts_s[np.minimum(pos, len(lk_s) - 1)], np.iinfo(np.int64).max)
clicked_before = first_ts < r_ts
# number of clicks of this pair strictly before the event, and time since the latest one
# vectorised: count log entries for pair with ts < r_ts
key2 = lk_s.astype(np.float64) * 2e9 + lts_s  # pair-major, time-minor (exact enough: pair < 2.8e9, ts < 2e9)
q = pair.astype(np.float64) * 2e9 + r_ts
n_before = np.searchsorted(key2, q, side="left") - pos
lastpos = np.searchsorted(key2, q, side="left") - 1
last_before = np.where(n_before > 0, lts_s[np.maximum(lastpos, 0)], -1)
old = clicked_before & ~in_vis
new = ~clicked_before
print(f"rows {len(y):,}; vis {in_vis.mean():.4f}  old {old.mean():.4f}  new {new.mean():.4f}  "
      f"(vis but not clicked_before: {(in_vis & ~clicked_before).sum()})")
for nm, m in (("vis", in_vis), ("old", old), ("new", new)):
    print(f"  {nm}: rows {m.sum():9,d}  CTR {y[m].mean():.4f}")

# re-show rate per distinct clicked item per slate: candidates in class / distinct items in class
h_n = np.diff(T["h_off"])
vis_distinct = np.zeros(len(ev_ts), np.int64)
# distinct visible items per event
hk_ev = np.unique(hk)
np.add.at(vis_distinct, (hk_ev % 1_000_000), 1)
# distinct clicked-before items per event = distinct pairs in log with first ts < event ts, per user
pk, first_idx = np.unique(lk_s, return_index=True)
pf_ts = lts_s[first_idx]; pu = pk // NI
ou = np.lexsort((pf_ts, pu)); pu_s, pf_s = pu[ou], pf_ts[ou]
u_start = np.searchsorted(pu_s, ev_u, "left")
qq = ev_u.astype(np.float64) * 2e9 + ev_ts
kk = pu_s.astype(np.float64) * 2e9 + pf_s
n_distinct_before = np.searchsorted(kk, qq, "left") - u_start
old_distinct = np.maximum(n_distinct_before - vis_distinct, 0)
ev_vis = np.bincount(r_ev, in_vis, minlength=len(ev_ts)); ev_old = np.bincount(r_ev, old, minlength=len(ev_ts))
mo = old_distinct > 0
print(f"re-show rate per distinct item per slate: vis {ev_vis.sum() / vis_distinct.sum():.5f}  "
      f"old {ev_old[mo].sum() / old_distinct[mo].sum():.5f}  (events with old items {mo.sum():,})")
# by events where the user has many old items vs few
for lo, hi in ((1, 5), (5, 20), (20, 60), (60, 10**6)):
    m = (old_distinct >= lo) & (old_distinct < hi)
    print(f"   old_distinct in [{lo},{hi}): events {m.sum():7,d}  vis rate {ev_vis[m].sum() / max(vis_distinct[m].sum(), 1):.5f}"
          f"  old rate {ev_old[m].sum() / max(old_distinct[m].sum(), 1):.5f}")

# recency of the latest prior click, for vis and old candidates
age_h = np.where(last_before > 0, (r_ts - last_before) / 3600, np.nan)
for nm, m in (("vis", in_vis), ("old", old)):
    a = age_h[m]
    print(f"  {nm}: age of latest prior click (h) p10/50/90 {np.nanpercentile(a, [10, 50, 90]).round(1)}")

# CTR of old vs vis at matched number of prior clicks of the pair
for k in (1, 2, 3):
    for nm, m in (("vis", in_vis), ("old", old)):
        mm = m & (n_before == k)
        print(f"  n_before={k} {nm}: rows {mm.sum():8,d} CTR {y[mm].mean():.4f}")

# hidden re-shows: users whose FIRST visible history is capped at 20 have unobserved older clicks
first_ev = np.full(NU, -1, np.int64)
order = np.argsort(ev_ts, kind="stable")
fu, fi = np.unique(ev_u[order], return_index=True)
first_ev[fu] = order[fi]
capped = np.zeros(NU, bool); capped[fu] = h_n[first_ev[fu]] >= 20
imp = np.bincount(r_i, minlength=NI).astype(np.float64)
lograte = np.log(imp[r_i] + 1)
qs = np.quantile(lograte[new], [0.1, 0.25, 0.5])
print(f"\nimpression-count quantiles of 'new' candidates (log): {qs.round(2)}")
cu = capped[r_u]
for nm, m in (("capped", new & cu), ("uncapped", new & ~cu)):
    rare = lograte[m] < qs[0]
    print(f"  {nm:8s}: new rows {m.sum():9,d}  share in bottom-10% impression {rare.mean():.5f}  "
          f"CTR rare {y[m][rare].mean():.4f}  CTR rest {y[m][~rare].mean():.4f}")
np.savez_compressed("data/round4/reshow_rowflags.npz", in_vis=in_vis, old=old, n_before=n_before.astype(np.int16),
                    capped=capped)
