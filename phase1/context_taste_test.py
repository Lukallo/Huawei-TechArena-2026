#!/usr/bin/env python3
"""Does taste depend on context (time bucket, day type)? (issue #23, PROBE_TRANSFORMER section 24)

Static taste was tested over time order, not over context. For each clicked VAL_DAY=4 event, build the user's taste
from clicks before day 4 in the SAME context as the event and from clicks in OTHER contexts, subsampled to the same
count so both carry equal information, then compare their within-event AUC. Context-dependent taste predicts
same > other. Item vectors are the pipeline's day-4 sphere.

  python context_taste_test.py
"""
import numpy as np

DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY; F32 = np.float32
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
T = np.load("data/train.npz"); NI = int(np.load("data/meta.npz")["n_items"])
Vf = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0)
V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(F32)
eu, ets = T["e_user"], T["e_ts"]
hu = eu[np.repeat(np.arange(len(ets)), np.diff(T["h_off"]))]
key = np.unique((hu.astype(np.int64) * NI + T["h_item"]) * 2**21 + (T["h_ts"] - T["h_ts"].min()) // 60)
lu = (key // 2**21) // NI; li = (key // 2**21) % NI; lt = (key % 2**21) * 60 + T["h_ts"].min()
k = lt < c; lu, li, lt = lu[k], li[k], lt[k]
tb = lambda t: (t % DAY) // 21600
dt = lambda t: ((t // DAY + 3) % 7 >= 5).astype(int)                                 # 1970-01-01 was a Thursday
R = np.load("data/ovn_Rva.npy"); Y = np.load("data/ovn_yva.npy").reshape(-1, 10)
ev = T["r_ev"][R].reshape(-1, 10)[:, 0]; Cv = T["r_item"][R].reshape(-1, 10); has = Y.max(1) == 1
ev, Cv, Y = ev[has], Cv[has], Y[has]; uv = eu[ev]
o = np.argsort(lu, kind="stable"); lu, li, lt = lu[o], li[o], lt[o]; st = np.searchsorted(lu, np.arange(eu.max() + 2))
rng = np.random.default_rng(0)


def run(ctx, name):
    same_w, oth_w, n_used = [], [], 0
    for e_, u, Cs, Ys in zip(ev, uv, Cv, Y):
        a, b = st[u], st[u + 1]
        if b - a < 4:
            continue
        items, times = li[a:b], lt[a:b]
        m = ctx(times) == ctx(np.array([ets[e_]]))[0]
        n = min(m.sum(), (~m).sum())
        if n < 2:
            continue
        s_ = rng.choice(items[m], n, replace=False); o_ = rng.choice(items[~m], n, replace=False)
        for its, acc in ((s_, same_w), (o_, oth_w)):
            q = unit(V[its].mean(0, keepdims=True))[0]; sc = V[Cs] @ q; t = sc[Ys == 1][0]
            acc.append(((t > sc).sum() + 0.5 * (t == sc).sum() - 0.5) / 9)
        n_used += 1
    d = np.array(same_w) - np.array(oth_w)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(500)]
    print(f"{name:10s} {n_used:,} events: same-context taste {np.mean(same_w):.4f}, other-context {np.mean(oth_w):.4f}, "
          f"difference {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")


run(tb, "time bucket")
run(dt, "day type")
