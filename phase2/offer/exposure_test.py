#!/usr/bin/env python3
"""Issue #71, step 1: does a user's past-impression ("exposure") profile predict within-slate choice beyond taste?

Data: the organisers' feedback in long form (event_id, user_id, timestamp, itemID, clicked), e.g.
    python phase2/offer/exposure_test.py data/round-1/phase-2-round-1-input/feedback_long.csv

Model: conditional logit over each clicked event's slate (= the scoring rule, P(item | a click on the slate)).
Features are built out of fold, never from the target event:
  base   taste dot (lane A item_vectors on the other folds' clicks, user taste = mean clicked vector),
         log item clicks / impressions, smoothed item CTR, user clicked this item before, user was shown this
         item before (count), slate position
  expo   exposure SVD (k=24, ^0.5) of the other folds' impressions (labels unused), unit rows, factor 0 dropped;
         user profile = mean factor over the user's impressions; dot products by factor block + cosine
  shuf   expo with the user profiles permuted across users (noise control)
Modes: "cv" (5 random event folds) and "time" (fit on the first 80 % of time, test on the rest).
Held-out score: the logit's coefficients are fitted on one half of the users and scored on the other (both ways);
SE from a user bootstrap of the paired per-event log-lik difference.
Gate (pre-registered): expo - base > 2 SE on log-lik, and shuf - base within 2 SE of 0.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import svds

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from phase2.offer.offer import item_vectors  # noqa: E402

F32 = np.float32
BLOCKS = ((1, 5), (5, 9), (9, 13), (13, 17), (17, 24), (1, 24))


def unit(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


def load(path):
    f = pd.read_csv(path)
    f["pos"] = f.groupby("event_id").cumcount()
    f["u"] = pd.factorize(f.user_id)[0]
    f["i"] = pd.factorize(f.itemID)[0]
    f["e"] = pd.factorize(f.event_id)[0]
    return f


def exposure(u, i, nu, ni, k=24, pw=0.5):
    key = np.unique(u.astype(np.int64) * ni + i)
    M = sp.csr_matrix((np.ones(len(key), F32), (key // ni, key % ni)), shape=(nu, ni))
    r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(c, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=k, random_state=0)
    o = np.argsort(-s)
    Fi = unit(Vt[o].T * np.sqrt(s[o])).astype(F32)
    Fi[c == 0] = 0
    P = np.zeros((nu, k), F32); np.add.at(P, u, Fi[i])
    P /= np.maximum(np.bincount(u, minlength=nu), 1)[:, None]
    return Fi, P, s[o]


def features(fit, tgt, nu, ni, rng):
    """fit / tgt: DataFrames of long rows. Returns dict name -> (n_tgt,) arrays."""
    clk = fit[fit.clicked == 1]
    V = item_vectors(clk.u.values, clk.i.values, nu, ni, dim=12)
    T = np.zeros((nu, V.shape[1]), F32); np.add.at(T, clk.u.values, V[clk.i.values])
    T = unit(T)
    ic = np.bincount(clk.i, minlength=ni).astype(F32)
    ii = np.bincount(fit.i, minlength=ni).astype(F32)
    ctr0 = ic.sum() / ii.sum()
    u, i = tgt.u.values, tgt.i.values
    ukey = lambda d: d.u.values.astype(np.int64) * ni + d.i.values  # noqa: E731
    seen_c = pd.Series(ukey(clk)).value_counts()
    seen_s = pd.Series(ukey(fit)).value_counts()
    tk = pd.Series(ukey(tgt))
    F = {
        "taste": (T[u] * V[i]).sum(1),
        "lclk": np.log1p(ic[i]), "limp": np.log1p(ii[i]),
        "ctr": (ic[i] + 20 * ctr0) / (ii[i] + 20),
        "rep": tk.map(seen_c).fillna(0).values.astype(F32) > 0,
        "shown": np.log1p(tk.map(seen_s).fillna(0).values.astype(F32)),
        "pos1": tgt.pos.values == 1, "pos2": tgt.pos.values == 2,
    }
    Fi, P, s = exposure(fit.u.values, fit.i.values, nu, ni)
    Ps = P[rng.permutation(nu)]
    for tag, Pu in (("ex", P), ("sx", Ps)):
        eu, fi = Pu[u], Fi[i]
        for a, b in BLOCKS:
            F[f"{tag}{a}_{b}"] = (eu[:, a:b] * fi[:, a:b]).sum(1)
        F[f"{tag}cos"] = (eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)
    return {k: np.asarray(v, F32) for k, v in F.items()}, s


BASE = ["taste", "lclk", "limp", "ctr", "rep", "shown", "pos1", "pos2"]
EXPO = [f"ex{a}_{b}" for a, b in BLOCKS] + ["excos"]
SHUF = [f"sx{a}_{b}" for a, b in BLOCKS] + ["sxcos"]


def slates(df, F, names):
    """(n_ev, 3, d) padded features, (n_ev, 3) mask, (n_ev,) chosen index, event user. Clicked events, size >= 2."""
    X = np.stack([F[n] for n in names], 1)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    e = df.e.values; pos = df.pos.values
    ev = np.unique(e); idx = np.searchsorted(ev, e)
    n = len(ev)
    Xs = np.zeros((n, 3, X.shape[1]), F32); m = np.zeros((n, 3), bool); y = np.full(n, -1)
    Xs[idx, pos] = X; m[idx, pos] = True
    cl = df.clicked.values == 1; y[idx[cl]] = pos[cl]
    uev = np.zeros(n, np.int64); uev[idx] = df.u.values
    keep = (y >= 0) & (m.sum(1) >= 2)
    return Xs[keep], m[keep], y[keep], uev[keep]


def ll_events(w, X, m, y):
    z = np.where(m, X @ w, -np.inf)
    z = z - z.max(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1))
    return z[np.arange(len(y)), y] - lse, z


def fit_logit(X, m, y, l2=1e-3):
    def f(w):
        ll, z = ll_events(w, X, m, y)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = (X * p[..., None]).sum(1)
        g = X[np.arange(len(y)), y] - g
        return -ll.mean() + l2 * w @ w, -g.mean(0) + 2 * l2 * w
    return minimize(f, np.zeros(X.shape[2]), jac=True, method="L-BFGS-B").x


def heldout(X, m, y, uev):
    """Per-event held-out log-lik and top-1 hit: coefficients from the other half of the users."""
    half = (uev * 2654435761 % 2**32) % 2
    ll = np.zeros(len(y)); hit = np.zeros(len(y))
    for h in (0, 1):
        w = fit_logit(X[half != h], m[half != h], y[half != h])
        l, z = ll_events(w, X[half == h], m[half == h], y[half == h])
        ll[half == h] = l; hit[half == h] = z.argmax(1) == y[half == h]
    return ll, hit, fit_logit(X, m, y)


def boot(d, uev, B=500, seed=0):
    us, inv = np.unique(uev, return_inverse=True)
    su = np.bincount(inv, weights=d); cu = np.bincount(inv)
    rng = np.random.default_rng(seed)
    bs = [su[s].sum() / cu[s].sum() for s in (rng.integers(0, len(us), len(us)) for _ in range(B))]
    return d.mean(), np.std(bs)


def run(df, mode, nu, ni, seed=0):
    rng = np.random.default_rng(seed)
    if mode == "cv":
        ev = df.e.unique(); fold = rng.integers(0, 5, df.e.max() + 1)
        parts, spec = [], None
        for k in range(5):
            tgt = df[fold[df.e] == k]
            F, s = features(df[fold[df.e] != k], tgt, nu, ni, rng)
            parts.append((tgt, F)); spec = s if spec is None else spec
        tgt = pd.concat([p[0] for p in parts])
        F = {n: np.concatenate([p[1][n] for p in parts]) for n in parts[0][1]}
    else:
        t_cut = np.quantile(df.drop_duplicates("e").timestamp, 0.8)
        tgt = df[df.timestamp >= t_cut]
        F, spec = features(df[df.timestamp < t_cut], tgt, nu, ni, rng)
    out = {}
    for name, cols in (("base", BASE), ("expo", BASE + EXPO), ("shuf", BASE + SHUF)):
        X, m, y, uev = slates(tgt, F, cols)
        ll, hit, w = heldout(X, m, y, uev)
        out[name] = (ll, hit, uev, dict(zip(cols, np.round(w, 3))))
    n = len(out["base"][0])
    print(f"\n== mode {mode}: {n:,} clicked events with >= 2 items, {len(np.unique(out['base'][2])):,} users")
    print(f"   exposure SVD singular values: {np.round(spec[:12], 3)} ...")
    for name in ("base", "expo", "shuf"):
        ll, hit, uev, w = out[name]
        print(f"   {name:5s} held-out log-lik/event {ll.mean():+.5f}  top-1 {hit.mean():.4f}")
    res = {}
    for name in ("expo", "shuf"):
        d = out[name][0] - out["base"][0]; mu, se = boot(d, out["base"][2])
        dh = out[name][1] - out["base"][1]; muh, seh = boot(dh, out["base"][2])
        res[name] = (mu, se)
        print(f"   {name} - base: log-lik {mu:+.5f} ± {se:.5f} ({mu / se:+.1f} SE)   top-1 {muh:+.4f} ± {seh:.4f}")
    print("   expo coefficients (standardised):", out["expo"][3])
    ok = res["expo"][0] > 2 * res["expo"][1] and abs(res["shuf"][0]) < 2 * res["shuf"][1]
    print(f"   GATE ({mode}): {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feedback_long")
    ap.add_argument("--modes", default="cv,time")
    a = ap.parse_args()
    df = load(a.feedback_long)
    nu, ni = df.u.max() + 1, df.i.max() + 1
    print(f"rows {len(df):,}  events {df.e.nunique():,}  users {nu:,}  items {ni:,}  "
          f"click rate per event {df.groupby('e').clicked.max().mean():.3f}")
    for mode in a.modes.split(","):
        run(df, mode, nu, ni)


if __name__ == "__main__":
    main()
