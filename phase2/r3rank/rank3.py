#!/usr/bin/env python3
"""#91 on round 3: selectivity by impression count + rank-weighted item CTR on the day-2 time split (PREREG.md).

  python phase2/r3rank/rank3.py C:/ta/data/r3in

Fit on days 0-1, test on day-2 clicked 3-item slates; within-slate accuracy + log-loss, user-bootstrap SE (1,000),
user halves = md5(user_id) % 2, cold-like = users with 0 clicks in the fit window.
"""
import glob
import hashlib
import sys

import numpy as np
import polars as pl

T0 = 1736121600
CUT = T0 + 2 * 86400                      # fit days 0-1, test day 2
K_PLAIN, K_W = 20.0, 5.0


def load(d):
    fb = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f"{d}/feedback_long.part*of4.parquet"))])
    ev = (fb.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first())
          .sort(["timestamp", "event_id"]).with_columns(pl.int_range(pl.len()).over("user_id").alias("rank"),
                                                         pl.int_range(pl.len()).alias("eidx")))
    fb = fb.join(ev.select("event_id", "rank", "eidx"), on="event_id")
    items = fb["itemID"].unique().sort()
    imap = pl.DataFrame({"itemID": items, "iidx": np.arange(len(items))})
    users = ev["user_id"].unique().sort()
    umap = pl.DataFrame({"user_id": users, "uidx": np.arange(len(users))})
    fb = fb.join(imap, on="itemID").join(umap, on="user_id")
    half = np.array([int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in users.to_list()])
    return fb, len(items), len(users), half


def ctr(it, ck, w, n, k):
    imp = np.bincount(it, weights=w, minlength=n)
    cl = np.bincount(it, weights=w * ck, minlength=n)
    g = cl.sum() / imp.sum()
    return (cl + k * g) / (imp + k)


def main(d):
    fb, NI, NU, half = load(d)
    it = fb["iidx"].to_numpy(); ck = fb["clicked"].to_numpy().astype(float)
    rk = fb["rank"].to_numpy(); ts = fb["timestamp"].to_numpy().astype(float)
    ui = fb["uidx"].to_numpy(); ei = fb["eidx"].to_numpy()
    print(f"rows {len(it):,}, events {ei.max() + 1:,}, items {NI:,}, users {NU:,}")

    # 1) descriptive: P(click per slate) and cross-fit CTR within-slate accuracy by rank bin
    bins = [(0, 0), (1, 1), (2, 3), (4, 9), (10, 19), (20, 49), (50, 99), (100, 10 ** 9)]
    evc = np.bincount(ei, weights=ck) > 0
    evr = np.zeros(ei.max() + 1, np.int64); evr[ei] = rk
    evu = np.zeros(ei.max() + 1, np.int64); evu[ei] = ui
    print("\nP(click per slate) by user rank:")
    for lo, hi in bins:
        m = (evr >= lo) & (evr <= hi)
        print(f"  rank {lo:>3}-{hi if hi < 10**9 else '+':<4} {evc[m].mean():.4f}  (n {m.sum():,})")
    fold = (np.arange(NU) * 2654435761 % 2 ** 32) % 5
    sc_cf = np.zeros(len(it))
    for f in range(5):
        m = fold[ui] != f
        c = ctr(it[m], ck[m], np.ones(m.sum()), NI, K_PLAIN)
        sc_cf[fold[ui] == f] = c[it[fold[ui] == f]]
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(it)), -sc_cf, ei))           # within event: best score first, random ties
    first = np.r_[True, ei[order][1:] != ei[order][:-1]]
    top_click = np.zeros(ei.max() + 1); top_click[ei[order][first]] = ck[order][first]
    print("\ncross-fit item-CTR within-slate accuracy on clicked slates (chance ~0.333 for 3-item slates):")
    for lo, hi in bins:
        m = evc & (evr >= lo) & (evr <= hi)
        a = top_click[m].mean() if m.any() else float("nan")
        print(f"  rank {lo:>3}-{hi if hi < 10**9 else '+':<4} acc {a:.4f}  SE {np.sqrt(a * (1 - a) / max(m.sum(), 1)):.4f}  (n {m.sum():,})")

    # 2) estimator test: fit days 0-1, test day-2 clicked 3-item slates
    fit = ts < CUT
    t_end = ts[fit].max()
    W = {"R": (np.ones(fit.sum()), K_PLAIN),
         "Rd": (np.exp(-(t_end - ts[fit]) / (48 * 3600.0)), K_PLAIN),
         "Rsq": (np.sqrt(rk[fit] + 1.0), K_PLAIN)}
    for R0 in (6, 20, 50):
        W[f"Rw{R0}"] = (np.minimum(1.0, (rk[fit] + 0.5) / R0), K_W)
    S = {k: ctr(it[fit], ck[fit], w, NI, kk) for k, (w, kk) in W.items()}
    perm = {R0: [ctr(it[fit], ck[fit], np.minimum(1.0, (np.random.default_rng(s).permutation(rk[fit]) + 0.5) / R0), NI, K_W)
                 for s in range(1, 6)] for R0 in (6, 20, 50)}

    te = ~fit
    evsize = np.bincount(ei, minlength=ei.max() + 1)
    tev = np.unique(ei[te & evc[ei] & (evsize[ei] == 3)])
    sel = np.isin(ei, tev)
    o = np.lexsort((it[sel], ei[sel]))
    C = it[sel][o].reshape(-1, 3); Y = ck[sel][o].reshape(-1, 3); U = ui[sel][o].reshape(-1, 3)[:, 0]
    pos = Y.argmax(1)
    cold_users = np.bincount(ui[fit], weights=ck[fit], minlength=NU) == 0
    tie = np.random.default_rng(0).random(C.shape) * 1e-12
    print(f"\ntest: {len(C):,} day-2 clicked 3-item slates, {len(np.unique(U)):,} users; "
          f"cold-like (0 fit clicks) slates {cold_users[U].sum():,}")

    def per_slate(c):
        s = c[C]
        acc = ((s + tie).argmax(1) == pos).astype(float)
        ll = -np.log(s[np.arange(len(C)), pos] / s.sum(1))
        return acc, ll
    M = {k: per_slate(v) for k, v in S.items()}
    for R0 in (6, 20, 50):
        ps = [per_slate(c) for c in perm[R0]]
        M[f"Rw{R0}_perm"] = (np.mean([p[0] for p in ps], 0), np.mean([p[1] for p in ps], 0))

    uu, inv = np.unique(U, return_inverse=True)
    Wb = np.random.default_rng(0).multinomial(len(uu), np.ones(len(uu)) / len(uu), size=1000)

    def paired(a, b, mask, j):
        d = M[a][j] - M[b][j]
        x = np.bincount(inv[mask], weights=d[mask], minlength=len(uu)); n = np.bincount(inv[mask], minlength=len(uu))
        bt = (Wb @ x) / np.maximum(Wb @ n, 1)
        return d[mask].mean(), bt.std()

    segs = {"all": np.ones(len(C), bool), "half0": half[U] == 0, "half1": half[U] == 1, "cold": cold_users[U]}
    print("\nlevels (accuracy / log-loss):")
    for k in M:
        print(f"  {k:<10} " + "  ".join(f"{s} {M[k][0][m].mean():.4f}/{M[k][1][m].mean():.4f}" for s, m in segs.items()))

    def show(a, b, tag=""):
        out = []
        for s, m in segs.items():
            e, se = paired(a, b, m, 0)
            out.append(f"{s} {e * 100:+.2f}±{se * 100:.2f} (z {e / se if se else 0:+.1f})")
        print(f"  {a:>10} - {b:<6} acc pts: " + " | ".join(out) + f" {tag}")
    print("\npaired accuracy differences (points of within-slate accuracy x100):")
    for R0 in (6, 20, 50):
        show(f"Rw{R0}", "R")
    best = max((6, 20, 50), key=lambda r: paired(f"Rw{r}", "R", segs["half0"], 0)[0])
    print(f"\nSELECTED on half 0: Rw{best}")
    eh1, sh1 = paired(f"Rw{best}", "R", segs["half1"], 0)
    eh0, sh0 = paired(f"Rw{best}", "R", segs["half0"], 0)
    ec, sc = paired(f"Rw{best}_perm", "R", segs["all"], 0)
    show(f"Rw{best}", "R", "<- decision: half1 >= 2.5 SE, half0 > 0")
    show(f"Rw{best}_perm", "R", "<- control: within 1 SE of 0")
    show(f"Rw{best}", "Rd"); show(f"Rw{best}", "Rsq"); show("Rd", "R"); show("Rsq", "R")
    ok = eh1 >= 2.5 * sh1 and eh0 > 0 and abs(ec) <= sc
    print(f"\nVERDICT: {'PASS' if ok else 'FAIL'} (half1 {eh1 * 100:+.2f}±{sh1 * 100:.2f}, half0 {eh0 * 100:+.2f}, "
          f"control {ec * 100:+.2f}±{sc * 100:.2f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "C:/ta/data/r3in")
