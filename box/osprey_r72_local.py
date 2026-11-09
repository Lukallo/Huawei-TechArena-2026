#!/usr/bin/env python3
"""osprey R72: short-term taste locality (real vs twin control), against pipeline.py's existing recency window (HL = 20: sph_hist =
centroid of the scored event's own last <= 20 history clicks).
Val events = first event per user in [C4, C4 + 3 d), item vectors = R10 w1.5 sphfit at C4 (each side its own), user clicks < C4 deduped.
(i) coherence: mean pairwise cos of the event's LAST k distinct history items (k = 5, 10, 20) vs k random distinct items of the same
    user's clicks < C4 (users with >= 2k distinct clicks), and vs k random items from the user's clicks OUTSIDE the last-20 window;
(ii) within-slate AUC (clicked events, non-repeat clicked item, repeat negatives masked) of cos(candidate, u) for
    u = full centroid (sph_full-like), last-20 window centroid (sph_hist-like), and exponentially recency-weighted centroids over the
    user's distinct clicks: half-life in clicks {2, 5, 10, 20} and in hours {6, 24, 72, 168}.
  DATA=<dir> V4=<sphfit at C4> python box/osprey_r72_local.py
"""
import os

import numpy as np

C4, NU, NI = 1737676800, 54456, 50000
D = os.environ.get("DATA", "data"); T = np.load(f"{D}/train.npz"); E = np.load(f"{D}/eval.npz")
V = np.load(os.environ["V4"]).astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True)
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)
rng = np.random.default_rng(72)
r_ev, r_user, r_item, r_click, e_ts = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"]
hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]]
ck = r_click == 1
u_ = np.r_[hu, r_user[ck]]; i_ = np.r_[hi, r_item[ck]]; t_ = np.r_[ht, e_ts[r_ev[ck]]]
m = t_ < C4; u_, i_, t_ = u_[m], i_[m], t_[m]
o = np.lexsort((t_, i_, u_)); u_, i_, t_ = u_[o], i_[o], t_[o]
f = np.r_[True, (u_[1:] != u_[:-1]) | (i_[1:] != i_[:-1])]; u_, i_, t_ = u_[f], i_[f], t_[f]            # first click time per (u, i)
o = np.lexsort((t_, u_)); u_, i_, t_ = u_[o], i_[o], t_[o]
off = np.r_[0, np.cumsum(np.bincount(u_, minlength=NU))]
evs = np.flatnonzero((e_ts >= C4) & (e_ts < C4 + 3 * 86400)); evs = evs[np.argsort(e_ts[evs], kind="stable")]
_, fi = np.unique(T["e_user"][evs], return_index=True); evs = np.sort(evs[fi])
o2 = np.argsort(r_ev, kind="stable"); Cc = r_item[o2].reshape(-1, 10); Yc = r_click[o2].reshape(-1, 10).astype(bool)
ho = T["h_off"]


def pc(X):
    s = X.sum(0); n = len(X); return ((s @ s) - n) / (n * (n - 1))


# (i) coherence
res = {k: [[], [], []] for k in (5, 10, 20)}
for e in rng.choice(evs, min(8000, len(evs)), replace=False):   # sample for (i)
    u = int(T["e_user"][e]); hist = T["h_item"][ho[e]:ho[e + 1]][::-1]                # newest first
    _, fpos = np.unique(hist, return_index=True); win = hist[np.sort(fpos)]               # distinct, newest first
    all_u = i_[off[u]:off[u + 1]]
    for k in (5, 10, 20):
        if len(win) < k or len(all_u) < 2 * k:
            continue
        w = win[:k]; res[k][0].append(pc(V[w])); res[k][1].append(pc(V[rng.choice(all_u, k, replace=False)]))
        rest = np.setdiff1d(all_u, win[:20])
        if len(rest) >= k:
            res[k][2].append(pc(V[rng.choice(rest, k, replace=False)]))
print(f"{D}: (i) mean pairwise cos, last-k window vs random k of the user's clicks < C4")
for k, (a, b, c) in res.items():
    a, b, c = map(np.array, (a, b, c))
    print(f"  k={k:2d}: window {a.mean():.4f}  random-of-all {b.mean():.4f} (d {a.mean() - b.mean():+.4f}, SE {np.sqrt(a.var() / len(a) + b.var() / len(b)):.4f}, n {len(a):,})"
          f"  random-outside-window {c.mean() if len(c) else float('nan'):.4f} (n {len(c):,})")
# (ii) within-slate AUC of recency-weighted user vectors
Ce, Ye = Cc[evs], Yc[evs]; ue = T["e_user"][evs].astype(np.int64); te = e_ts[evs]
keep = Ye.any(1) & (np.diff(off)[ue] >= 1); kc = Ye.argmax(1)
hk = set((u_ * NI + i_).tolist())
hkk = np.sort(u_ * NI + i_); q = ue[:, None] * NI + Ce; pos = np.clip(np.searchsorted(hkk, q), 0, len(hkk) - 1); rep_ = hkk[pos] == q
keep &= ~rep_[np.arange(len(ue)), kc]


def score(U):
    S = np.einsum("nkd,nd->nk", V[Ce], U); S, Yv, R = S[keep], Ye[keep], rep_[keep]
    ps = (S * Yv).sum(1, keepdims=True); neg = (Yv == 0) & ~R
    return float((((S < ps) & neg).sum(1) + 0.5 * ((S == ps) & neg).sum(1)).astype(float).__truediv__(neg.sum(1)).mean())


cnt_ = np.diff(off)[ue]; REPJ = np.repeat(np.arange(len(ue)), cnt_)
CIDX = np.concatenate([np.arange(off[u], off[u + 1]) for u in ue])            # every (event, user click) pair once
RANK = np.concatenate([np.arange(c)[::-1] for c in cnt_]).astype(float)       # 0 = newest click
DTH = (te[REPJ] - t_[CIDX]) / 3600.0


def ucent(w):
    U = np.zeros((len(ue), 8)); np.add.at(U, REPJ, w[:, None] * V[i_[CIDX]]); return unit(U)


Uh = np.zeros((len(ue), 8))
for j, e in enumerate(evs):
    hist = T["h_item"][ho[e]:ho[e + 1]]
    if len(hist):
        Uh[j] = V[np.unique(hist)].sum(0)
Uh = unit(Uh)
print(f"\n(ii) within-slate AUC ({int(keep.sum()):,} clicked events, non-repeat clicked item)")
base = {"full centroid (sph_full-like)": score(ucent(np.ones(len(CIDX)))), "last-20 window (sph_hist-like)": score(Uh)}
for k, v in base.items():
    print(f"  {k:34s} {v:.4f}")
ref = base["last-20 window (sph_hist-like)"]
for hl in (2, 5, 10, 20):
    a = score(ucent(0.5 ** (RANK / hl))); print(f"  half-life {hl:3d} clicks                 {a:.4f}  (vs window {a - ref:+.4f})")
for hh in (6, 24, 72, 168):
    a = score(ucent(0.5 ** (DTH / hh))); print(f"  half-life {hh:3d} hours                  {a:.4f}  (vs window {a - ref:+.4f})")
print("R72_DONE")
