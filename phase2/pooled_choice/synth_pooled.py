#!/usr/bin/env python3
"""#95 L1 stage 2: synthetic pooled rounds with a PLANTED choice signal (or none: --null), in the real formats.

  python phase2/pooled_choice/synth_pooled.py OUT_DIR [--null] [--seed 0] [--users 4000] [--items 800]
         [--hist-days 2] [--pool-days 5] [--events-per-day 8000] [--gamma 0.8] [--teams 4,12] [--dup]

World: item quality q_i ~ N(0,1); item hype b_i ~ N(0,1) (independent of q: what rival teams like to offer);
user activity a_u ~ lognormal(0,1), events per user proportional to a_u; z_u = standardised log a_u (user rank).
Each pooled event: K ~ U{teams} teams each offer one item. Team 0 = "us" (lane A-like: argmax of q + noise over 60
random candidates); rivals sample from softmax(0.8 q + 1.2 b). The slate is the DISTINCT items (cross-team duplicates
collapse unless --dup). Pick: MNL over slate items + no-click,
  PLANTED: u_i = q_i - gamma * z_u * b_i   (active users avoid items rivals over-offer),  u_0 = c0
  NULL:    u_i = 0 for all slate items, u_0 = log(3 * slate size) (picks uniform within the slate)
History days: 3-item slates from an old popularity recommender, same pick rule.
Writes OUT_DIR/ history.jsonl (events JSONL), labels.csv (long, with rowid: the pooled days), x_pred.csv (rowid,
user_id, timestamp), ours.csv (rowid, itemID = team 0's offer), truth.json.
"""
import argparse
import json
import os

import numpy as np

D0 = 1736121600  # 6 Jan 2025 00:00 UTC
DAY = 86400


def make(out, null=False, seed=0, users=4000, items=800, hist_days=2, pool_days=5, epd=8000, gamma=0.8,
         teams=(4, 12), dup=False, c0=3.4):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    q = rng.normal(0, 1, items)
    b = rng.normal(0, 1, items)
    la = rng.normal(0, 1, users)
    z = (la - la.mean()) / la.std()
    pu = np.exp(la) / np.exp(la).sum()
    riv = np.exp(0.8 * q + 1.2 * b)
    riv /= riv.sum()
    pop = np.exp(0.5 * q + 0.5 * rng.normal(0, 1, items))
    pop /= pop.sum()
    iid = np.array([f"itm_{i:04d}" for i in range(items)])
    uid = np.array([f"usr_{u:05d}" for u in range(users)])

    def pick(u, sl):
        if null:
            ut = np.zeros(len(sl))
            u0 = np.log(3.0 * len(sl))
        else:
            ut = q[sl] - gamma * z[u] * b[sl]
            u0 = c0
        w = np.exp(np.r_[ut, u0] - max(ut.max(), u0))
        k = rng.choice(len(w), p=w / w.sum())
        return None if k == len(sl) else int(sl[k])

    n_ev = 0
    with open(os.path.join(out, "history.jsonl"), "w") as fh:
        for d in range(hist_days):
            ts = np.sort(rng.integers(D0 + d * DAY, D0 + (d + 1) * DAY, epd))
            us = rng.choice(users, epd, p=pu)
            for t, u in zip(ts, us):
                sl = rng.choice(items, 3, replace=False, p=pop)
                c = pick(u, sl)
                fh.write(json.dumps({"event_id": f"hev_{n_ev:07d}", "user_id": uid[u], "timestamp": int(t),
                                     "displayed_items": iid[sl].tolist(),
                                     "clicked_item": None if c is None else iid[c]}) + "\n")
                n_ev += 1
    lab = open(os.path.join(out, "labels.csv"), "w")
    xp = open(os.path.join(out, "x_pred.csv"), "w")
    ours = open(os.path.join(out, "ours.csv"), "w")
    lab.write("rowid,event_id,user_id,timestamp,itemID,clicked\n")
    xp.write("rowid,user_id,timestamp\n")
    ours.write("rowid,itemID\n")
    n_row = 0
    t0 = D0 + hist_days * DAY
    for d in range(pool_days):
        ts = np.sort(rng.integers(t0 + d * DAY, t0 + (d + 1) * DAY, epd))
        us = rng.choice(users, epd, p=pu)
        for t, u in zip(ts, us):
            K = int(rng.integers(teams[0], teams[1] + 1))
            cand = rng.choice(items, 60, replace=False)
            mine = int(cand[np.argmax(q[cand] + 0.7 * rng.normal(0, 1, 60))])
            entries = [mine] + rng.choice(items, K - 1, p=riv).tolist()
            sl = np.array(list(dict.fromkeys(entries)))
            c = pick(u, sl)
            rid = f"r_{n_row:07d}"
            eid = f"pev_{n_row:07d}"
            for it in (entries if dup else sl.tolist()):
                lab.write(f"{rid},{eid},{uid[u]},{int(t)},{iid[it]},{int(c is not None and it == c)}\n")
            xp.write(f"{rid},{uid[u]},{int(t)}\n")
            ours.write(f"{rid},{iid[mine]}\n")
            n_row += 1
    for f in (lab, xp, ours):
        f.close()
    json.dump({"null": null, "seed": seed, "gamma": gamma, "c0": c0, "teams": list(teams), "dup": dup,
               "hist_days": hist_days, "pool_days": pool_days, "events_per_day": epd, "t_pool": t0},
              open(os.path.join(out, "truth.json"), "w"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--users", type=int, default=4000)
    ap.add_argument("--items", type=int, default=800)
    ap.add_argument("--hist-days", type=int, default=2)
    ap.add_argument("--pool-days", type=int, default=5)
    ap.add_argument("--events-per-day", type=int, default=8000)
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--teams", default="4,12")
    ap.add_argument("--dup", action="store_true")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.teams.split(","))
    make(a.out, a.null, a.seed, a.users, a.items, a.hist_days, a.pool_days, a.events_per_day, a.gamma, (lo, hi), a.dup)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
