#!/usr/bin/env python3
"""R143 (box5): AR(1) 'satisfaction' test (Lee section 7 / RecSim). Event has-click y_e on each user's time-ordered train events < C4.
Residual r = y - (user mean) [static c_u removed]; lag-k autocorrelation pooled over users (pairs (r_t, r_t+k) within user).
Null = the same statistic after permuting each user's event order (exchangeable = static c_u, same demeaning bias), 20 permutations.
AR(1) satisfaction predicts real - null > 0 decaying ~rho^k; a static c_u predicts real == null.
Also reported by time gap between the pair (<1 h, 1-24 h, >24 h) at lag 1, and with a slate-difficulty control (y minus the
event's expected has-click from its slate's item CTRs < C4, a label-free slate proxy) to separate slate persistence from satisfaction.
  python box/box5_r143_ar1.py
"""
import numpy as np

T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NI = 50000
T = np.load("data/train.npz")
o = np.argsort(T["r_ev"], kind="stable"); Y = T["r_click"][o].reshape(-1, 10); I = T["r_item"][o].reshape(-1, 10).astype(np.int64)
ets, eu = T["e_ts"], T["e_user"].astype(np.int64)
pre = np.flatnonzero(ets < C4)
# label-free slate proxy: expected has-click from item CTRs (impressions/clicks of events < C4, leave-the-event-in is fine: proxy only)
ii = I[pre].ravel(); cc = Y[pre].ravel().astype(float)
ctr = (np.bincount(ii, weights=cc, minlength=NI) + 20 * cc.mean()) / (np.bincount(ii, minlength=NI) + 20)
slate_hc = 1 - np.prod(1 - ctr[I], axis=1)                      # P(any) under independent item CTRs
y = Y.max(1).astype(float)
srt = pre[np.lexsort((ets[pre], eu[pre]))]; u = eu[srt]; t = ets[srt]
starts = np.r_[0, np.flatnonzero(np.diff(u)) + 1]; ends = np.r_[starts[1:], len(u)]; nev = ends - starts
keep = np.repeat(nev >= 6, nev); srt, u, t = srt[keep], u[keep], t[keep]
starts = np.r_[0, np.flatnonzero(np.diff(u)) + 1]; ends = np.r_[starts[1:], len(u)]; grp = np.repeat(np.arange(len(starts)), ends - starts)
print(f"events < C4 {len(pre):,}; users with >= 6 events {len(starts):,} ({len(srt):,} events); has-click rate {y[srt].mean():.3f}; corr(y, slate proxy) {np.corrcoef(y[pre], slate_hc[pre])[0, 1]:.3f}")


def demean(v):
    s = np.bincount(grp, weights=v); n = np.bincount(grp); return v - (s / n)[grp]


def acf(r, k):
    a, b = r[:-k], r[k:]; same = grp[:-k] == grp[k:]; a, b = a[same], b[same]
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))


rng = np.random.default_rng(0)
for name, v in (("raw has-click", y[srt]), ("has-click - slate proxy", y[srt] - slate_hc[srt])):
    r = demean(v); real = [acf(r, k) for k in range(1, 6)]
    nulls = []
    for _ in range(20):
        perm = np.arange(len(r)); key = rng.random(len(r)); perm = np.lexsort((key, grp))       # shuffle within user
        rp = r[perm]; nulls.append([acf(rp, k) for k in range(1, 6)])
    nulls = np.array(nulls); mu, sd = nulls.mean(0), nulls.std(0)
    print(f"{name}: lag 1-5 real " + " ".join(f"{x:+.4f}" for x in real) + " | null " + " ".join(f"{x:+.4f}" for x in mu)
          + " | real-null " + " ".join(f"{a - b:+.4f}" for a, b in zip(real, mu)) + " | null sd " + f"{sd.mean():.4f}", flush=True)
# lag-1 by time gap
r = demean(y[srt] - slate_hc[srt]); gap = (t[1:] - t[:-1]) / 3600; same = grp[:-1] == grp[1:]
for lo, hi in ((0, 1), (1, 24), (24, 1e9)):
    m = same & (gap >= lo) & (gap < hi); a, b = r[:-1][m], r[1:][m]
    print(f"  lag-1 pairs with gap {lo}-{hi if hi < 1e8 else 'inf'} h: n {m.sum():,}, corr {np.corrcoef(a, b)[0, 1]:+.4f}")
