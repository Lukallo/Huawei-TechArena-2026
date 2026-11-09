#!/usr/bin/env python3
"""Synthetic stand-in for the competition data, drawn from the reverse-engineered generator (phase1/docs/RESEARCH_LOG.md §1).

Writes train.csv, evaluation.csv and example_submission.csv in the official format (same columns, JSON history
fields, opaque ids), plus eval_labels.csv (rowid, clicked, p_true) and truth.npz, so the whole workflow
(convert.py -> pipeline.py -> slatenet.py -> blend.py -> verify_sub.py) can be run and scored without the private
7 GB files. It is a smoke-test fixture, not a model of record: gains measured on it need confirming on real data.

Generator:
  u_user, v_item ~ uniform on the 8-dim unit sphere
  utility(j)     = beta * u.v_j + gamma * 1[j in the user's last 20 clicks]
  no-click       = c_u ~ N(c0, sigma^2) per user
  P(j)           = exp(utility_j) / (exp(c_u) + sum_k exp(utility_k)),  at most one click per event
  events         = per-user Poisson process (log-normal rates) over a 2-week warm-up, the 7 training days and
                   the days after the cutoff; slates = 10 distinct items sampled by (log-normal) popularity

  python make_synth.py --out synth --users 3000 --items 2000
"""
import argparse
import csv
import json
import os
import time

import numpy as np

DAY = 86400
T0 = 1737331200          # 2025-01-20 00:00 UTC, start of training
CUT = T0 + 7 * DAY       # 2025-01-27 00:00 UTC, evaluation cutoff
WARM = 14 * DAY          # warm-up length (clicks only reach the data through histories)
AFTER = 7 * DAY          # simulated time after the cutoff (only each user's first event is kept)
HL = 20
D = 8


def unit(rng, n):
    x = rng.standard_normal((n, D))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def ids(rng, prefix, n):
    """n distinct opaque ids such as itm_3fa9c01d2b7e (hex, so convert.py's itm_[0-9a-f]+ pattern matches)."""
    while True:
        x = rng.integers(0, 2 ** 48, n)
        if len(np.unique(x)) == n:
            return np.array([f"{prefix}_{v:012x}" for v in x])


def slates(rng, logpop, n, chunk=4096):
    """n slates of 10 distinct items, sampled without replacement proportionally to popularity (Gumbel top-k)."""
    out = np.empty((n, 10), np.int64)
    for s in range(0, n, chunk):
        k = min(chunk, n - s)
        g = logpop[None, :] - np.log(-np.log(rng.random((k, len(logpop)))))
        out[s:s + k] = np.argpartition(-g, 10, axis=1)[:, :10]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="synth")
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--items", type=int, default=2000)
    ap.add_argument("--rate", type=float, default=1.2, help="median events per user per day")
    ap.add_argument("--beta", type=float, default=4.7)
    ap.add_argument("--gamma", type=float, default=0.3)
    ap.add_argument("--c0", type=float, default=2.8)
    ap.add_argument("--sigma", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t_start = time.time()
    rng = np.random.default_rng(a.seed)
    NU, NI = a.users, a.items
    os.makedirs(a.out, exist_ok=True)

    U, V = unit(rng, NU), unit(rng, NI)
    cu = a.c0 + a.sigma * rng.standard_normal(NU)
    logpop = 0.8 * rng.standard_normal(NI)

    # per-user Poisson event times over [T0 - WARM, CUT + AFTER), whole minutes, one event per user-minute
    lam = np.exp(np.log(a.rate) + 0.9 * rng.standard_normal(NU)) / DAY
    span = WARM + 7 * DAY + AFTER
    n_ev = rng.poisson(lam * span)
    e_user = np.repeat(np.arange(NU), n_ev)
    e_ts = (T0 - WARM + rng.random(len(e_user)) * span).astype(np.int64) // 60 * 60
    key = np.unique(e_user.astype(np.int64) * (1 << 32) + (e_ts - (T0 - WARM)))
    e_user = (key >> 32).astype(np.int64)
    e_ts = (key & ((1 << 32) - 1)) + (T0 - WARM)
    o = np.argsort(e_ts, kind="stable")
    e_user, e_ts = e_user[o], e_ts[o]
    # keep everything before the cutoff, and only each user's first event at/after it (= the evaluation event)
    post = np.where(e_ts >= CUT)[0]
    _, first = np.unique(e_user[post], return_index=True)
    keep = np.concatenate([np.where(e_ts < CUT)[0], post[first]])
    keep.sort()
    e_user, e_ts = e_user[keep], e_ts[keep]
    n = len(e_ts)
    C = slates(rng, logpop, n)
    z_taste = a.beta * np.einsum("ed,ekd->ek", U[e_user], V[C])
    r_draw = rng.random(n)

    hist = [[] for _ in range(NU)]
    hist_t = [[] for _ in range(NU)]
    h_items, h_times = [None] * n, [None] * n
    click = np.full(n, -1, np.int64)          # position 0..9 of the clicked candidate, -1 = no click
    p_true = np.zeros((n, 10))
    for e in range(n):
        u = e_user[e]
        last, last_t = hist[u][-HL:], hist_t[u][-HL:]
        h_items[e], h_times[e] = last, last_t
        rep = np.fromiter((c in last for c in C[e]), bool, 10) if last else np.zeros(10, bool)
        z = z_taste[e] + a.gamma * rep
        m = max(z.max(), cu[u])
        ez = np.exp(z - m)
        p = ez / (ez.sum() + np.exp(cu[u] - m))
        p_true[e] = p
        cs = np.cumsum(p)
        if r_draw[e] < cs[-1]:
            k = int(np.searchsorted(cs, r_draw[e], side="right"))
            click[e] = k
            hist[u].append(int(C[e, k]))
            hist_t[u].append(int(e_ts[e]))

    uid, iid = ids(rng, "usr", NU), ids(rng, "itm", NI)
    evid = ids(rng, "evt", n)
    is_tr = (e_ts >= T0) & (e_ts < CUT)
    is_ev = e_ts >= CUT
    rowid = ids(rng, "row", 10 * n).reshape(n, 10)
    tb = (e_ts % DAY) // (6 * 3600)
    dt = ((((e_ts // DAY) + 3) % 7) >= 5).astype(int)   # 1970-01-01 was a Thursday; Monday = 0

    def write(path, evs, label):
        with open(os.path.join(a.out, path), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["rowid", "event_id", "user_id", "item_id", "timestamp", "time_bucket", "day_type",
                        "history_item_ids", "history_timestamps"] + (["clicked"] if label else []))
            for e in evs:
                hi = json.dumps([str(iid[x]) for x in h_items[e]])
                ht = json.dumps(h_times[e])
                for k in range(10):
                    row = [rowid[e, k], evid[e], uid[e_user[e]], iid[C[e, k]], int(e_ts[e]), int(tb[e]), int(dt[e]), hi, ht]
                    w.writerow(row + ([int(click[e] == k)] if label else []))

    tr, ev = np.where(is_tr)[0], np.where(is_ev)[0]
    write("train.csv", tr, True)
    write("evaluation.csv", ev, False)
    with open(os.path.join(a.out, "example_submission.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rowid", "predicted_probability"])
        w.writerows([r, 0.1] for r in rowid[ev].ravel())
    with open(os.path.join(a.out, "eval_labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rowid", "clicked", "p_true"])
        for e in ev:
            w.writerows([rowid[e, k], int(click[e] == k), f"{p_true[e, k]:.6g}"] for k in range(10))
    np.savez(os.path.join(a.out, "truth.npz"), U=U, V=V, cu=cu, user_id=uid, item_id=iid,
             params=np.array([a.beta, a.gamma, a.c0, a.sigma]))

    y_ev = (click[ev][:, None] == np.arange(10)).ravel()
    p_ev = p_true[ev].ravel()
    rk = np.argsort(np.argsort(p_ev)) + 1.0
    bayes = (rk[y_ev].sum() - y_ev.sum() * (y_ev.sum() + 1) / 2) / (y_ev.sum() * (~y_ev).sum())
    warm_users = np.unique(e_user[e_ts < T0])
    print(f"wrote {a.out}/: {NU:,} users, {NI:,} items | train {len(tr):,} events ({10 * len(tr):,} rows), "
          f"no-click share {(click[tr] < 0).mean():.3f} | eval {len(ev):,} events, "
          f"{np.mean(~np.isin(e_user[ev], e_user[tr])):.1%} users without train rows, "
          f"{np.mean([len(h_items[e]) == 0 for e in ev]):.1%} empty histories, "
          f"{len(warm_users):,} users active in warm-up | Bayes-optimal eval AUC {bayes:.4f} "
          f"({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
