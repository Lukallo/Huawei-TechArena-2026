#!/usr/bin/env python3
"""History-depth and leakage audit (issue #23 pt2 research plan, step 0).

  python pt2_history_audit.py
"""
import numpy as np

D, T0, DAY = "data", 1737331200, 86400
CUT = T0 + 7 * DAY
T, E = np.load(f"{D}/train.npz"), np.load(f"{D}/eval.npz")
q = lambda x, ps=(0, 10, 25, 50, 75, 90, 100): " ".join(f"p{p}={np.percentile(x, p):.0f}" for p in ps)


def max_hts(Z):
    """Latest history timestamp per event (-1 for an empty history)."""
    off = Z["h_off"]; n = np.diff(off); out = np.full(len(n), -1, np.int64)
    nz = n > 0
    out[nz] = np.maximum.reduceat(Z["h_ts"], off[:-1][nz])
    return out


def hist(Z):
    off = Z["h_off"]; n = np.diff(off)
    return off, n


# ---- reconstructed click log (unique user, item, minute) from every history column + train clicks
us, its, tss = [], [], []
for Z in (T, E):
    off, n = hist(Z)
    us.append(np.repeat(Z["e_user"], n)); its.append(Z["h_item"]); tss.append(Z["h_ts"])
m = T["r_click"] == 1
rts = T["e_ts"][T["r_ev"]]
us.append(T["r_user"][m]); its.append(T["r_item"][m]); tss.append(rts[m])
u = np.concatenate(us).astype(np.int64); i = np.concatenate(its).astype(np.int64); ts = np.concatenate(tss)
NI = int(max(T["r_item"].max(), E["r_item"].max(), i.max())) + 1
m0 = ts.min() // 60
key = np.unique(((u * NI + i) << 17) | (ts // 60 - m0))
Lu, Lts = (key >> 17) // NI, ((key & ((1 << 17) - 1)) + m0) * 60
NU = int(max(T["e_user"].max(), E["e_user"].max())) + 1
print(f"click log: {len(key):,} distinct clicks, {len(np.unique(Lu)):,} users")

print("\n== 1. clicks per user before each cutoff (warm-up + labelled window)")
for d in (1, 4, 7):
    c = T0 + d * DAY
    n = np.bincount(Lu[Lts < c], minlength=NU)
    act = n[n > 0]
    print(f"  cutoff day {d}: users with >=1 click {len(act):,}; clicks/user {q(act)}")
nw = np.bincount(Lu[Lts < T0], minlength=NU)
print(f"  warm-up only (before 20 Jan): users {np.sum(nw > 0):,}; clicks/user {q(nw[nw > 0])}")

print("\n== 2. labelled slates per user")
for d in (4, 7):
    c = T0 + d * DAY
    ne = np.bincount(T["e_user"][T["e_ts"] < c], minlength=NU)
    print(f"  before day {d}: users with >=1 slate {np.sum(ne > 0):,}; slates/user {q(ne[ne > 0])}; "
          f"clicked slates/user {q(np.bincount(T['r_user'][m & (rts < c)], minlength=NU)[ne > 0])}")
eu = E["e_user"]
ne7 = np.bincount(T["e_user"], minlength=NU)
print(f"  eval users: {len(eu):,}; with 0 train slates {np.sum(ne7[eu] == 0):,}; train slates/eval user {q(ne7[eu])}")

print("\n== 3. is the visible warm-up truncated by the 20-click window?")
first = np.full(NU, -1); order = np.argsort(T["e_ts"], kind="stable")
fu, fi = np.unique(T["e_user"][order], return_index=True); first[fu] = order[fi]
off, n = hist(T)
has_first = first >= 0
fl = n[first[has_first]]
print(f"  history length at each user's first train event: {q(fl)}; share at the 20 cap {np.mean(fl == 20):.3f}")
f_ts0 = T["h_ts"][off[first[has_first]]]
capped = fl == 20
span_d = (T["e_ts"][first[has_first]] - f_ts0) / DAY
print(f"  span of that history (days): {q(span_d[fl > 0], (10, 50, 90))}; for capped histories {q(span_d[capped], (10, 50, 90))}")
print(f"  capped first histories whose oldest click is after the warm-up start (T0-14d): "
      f"{np.mean(f_ts0[capped] > T0 - 14 * DAY):.3f}  (=> earlier clicks existed but are hidden)")
fv = np.full(NU, np.iinfo(np.int64).max); np.minimum.at(fv, Lu, Lts); wu = fv[nw > 0]
print(f"  first visible click of warm-up users (days before T0): {q((T0 - wu) / DAY, (10, 50, 90))}")

print("\n== 4. leakage checks")
for d in (4, 7):
    c = T0 + d * DAY
    evs = np.flatnonzero(T["e_ts"] >= c) if d < 7 else None
    if d < 7:
        mm = T["e_ts"] >= c
        _, fi = np.unique(T["e_user"][np.flatnonzero(mm)], return_index=True)
        fe = np.flatnonzero(mm)[fi]
        mh = max_hts(T); late = mh[fe] >= c
        print(f"  day {d}: first events after the cutoff whose history has clicks >= cutoff: {late.sum():,} of {len(fe):,}")
        allv = np.flatnonzero(mm & (T["e_ts"] < c + DAY))
        late_a = mh[allv] >= c
        print(f"         TARGETS=all-style events in [c, c+1d) with post-cutoff clicks in their own history: "
              f"{late_a.mean():.3f} of {len(allv):,} (eval first events never have this)")
eoff, en = hist(E)
print(f"  eval histories with clicks >= the 27 Jan cutoff: {np.sum(E['h_ts'] >= CUT):,}")
