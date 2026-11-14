"""Idea 3: conditional-logit (MNL) choice among the user's valid past clicks. PREREG key (u, last).

u = w . standardised [log1p cnt, dec, log1p days since the last click, logit eb, log1p rej], days measured to the
history cut. Fitted with ridge 1.0 on the clicked pooled events of 10-11 Jan whose winner is among the user's as-of
valid past clicks; training features as-of each event, item CTR from data before 10 Jan (test: before 12 Jan). The MNL
outside option has the same utility for every candidate in a row, so it cannot change the argmax and is not fitted.
(Grant & Leslie, Learning to Rank under Multinomial Logit Choice, JMLR 2023.)
"""
import math

import numpy as np
import polars as pl

NAME = "MNL choice model"
RIDGE = 1.0


def _eb(ctx, limit):
    imp, clk = ctx.item_stats(limit)
    a, b = ctx.beta_mom(imp, clk, 5)
    return {k: (clk[k] + a) / (imp[k] + a + b) for k in imp}, a / (a + b)


def _x(it, f, eb, prior, t_hist, day):
    p = min(max(eb.get(it, prior), 1e-6), 1 - 1e-6)
    return [math.log1p(f["cnt"]), f["dec"], math.log1p(max(t_hist - f["last"], 0) / day), math.log(p / (1 - p)),
            math.log1p(f["rej"])]


def prepare(ctx):
    from scipy.optimize import minimize
    lo = ctx.CUT - 2 * ctx.DAY
    eb_tr, pr_tr = _eb(ctx, lo)
    tr = ctx.fb.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < ctx.CUT))
    sl = tr.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first(),
                                     pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("won"))
    sl = sl.filter(pl.col("won").is_not_null())
    X, y, g = [], [], []
    n_ev = 0
    for u, t, won in zip(sl["user_id"].to_list(), sl["timestamp"].to_list(), sl["won"].to_list()):
        f = ctx.feats(u, t, t)
        if won not in f or len(f) < 2:
            continue
        for it, fi in f.items():
            X.append(_x(it, fi, eb_tr, pr_tr, t, ctx.DAY))
            y.append(1.0 if it == won else 0.0)
            g.append(n_ev)
        n_ev += 1
    X, y, g = np.array(X), np.array(y), np.array(g)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]

    def nll(w):
        z = Z @ w
        mx = np.maximum.reduceat(z, starts)
        e = np.exp(z - np.repeat(mx, np.diff(np.r_[starts, len(z)])))
        s = np.add.reduceat(e, starts)
        p = e / np.repeat(s, np.diff(np.r_[starts, len(z)]))
        loss = -(np.log(p + 1e-300) * y).sum() + 0.5 * RIDGE * (w @ w)
        return loss, Z.T @ (p - y) + RIDGE * w

    r = minimize(nll, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B")
    ctx.mnl_w, ctx.mnl_mu, ctx.mnl_sd = r.x, mu, sd
    ctx.mnl_eb, ctx.mnl_prior = _eb(ctx, ctx.CUT)
    names = ["log1p cnt", "dec", "log1p days since last", "logit eb", "log1p rej"]
    print(f"[mnl] trained on {n_ev:,} events (10-11 Jan, >= 2 candidates), {len(y):,} candidate rows; "
          f"weights (standardised): " + ", ".join(f"{a} {b:+.3f}" for a, b in zip(names, r.x)))


def key(it, f, ctx):
    x = (np.array(_x(it, f, ctx.mnl_eb, ctx.mnl_prior, ctx.CUT, ctx.DAY)) - ctx.mnl_mu) / ctx.mnl_sd
    return (float(x @ ctx.mnl_w), f["last"])
